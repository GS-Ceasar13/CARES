#!/usr/bin/env python3
"""Single-route frozen-Qwen worker with safe V3 cache reuse for XAlign-v5."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Mapping

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from clean_protocol import (
    read_jsonl,
    validate_evidence_row,
    validate_inference_row,
    validate_prediction_row,
)
from xalign_v5_prompt import build_v5_prompt, should_use_span


DEFAULT_MODEL = "/home/ubuntu/remedi_vqa/models/qwen25vl3b"


def _index(rows, *, value_key=None):
    result = {}
    for row in rows:
        qid = str(row["qid"])
        if qid in result:
            raise ValueError(f"duplicate qid: {qid}")
        result[qid] = row[value_key] if value_key else row
    return result


def load_evidence(path: str) -> dict:
    rows = read_jsonl(path)
    for row in rows:
        validate_evidence_row(row)
    return _index(rows)


def load_v3_cache(path: str) -> dict[str, str]:
    rows = read_jsonl(path)
    for row in rows:
        validate_prediction_row(row)
    return _index(rows, value_key="pred")


def choose_cached_prediction(span_mode: bool, qid: str, cache: Mapping[str, str]):
    return None if span_mode else cache[qid]


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _resume_state(prediction_path: Path, route_path: Path):
    predictions = read_jsonl(prediction_path) if prediction_path.exists() else []
    routes = read_jsonl(route_path) if route_path.exists() else []
    for row in predictions:
        validate_prediction_row(row)
    prediction_qids = [str(row["qid"]) for row in predictions]
    route_qids = [str(row["qid"]) for row in routes]
    if prediction_qids != route_qids:
        raise ValueError("prediction and route resume prefixes differ")
    if len(prediction_qids) != len(set(prediction_qids)):
        raise ValueError("duplicate resume qid")
    return set(prediction_qids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--v3-cache", required=True)
    parser.add_argument("--router", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--route-out", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    rows = read_jsonl(args.inputs)
    for row in rows:
        validate_inference_row(row)
    inputs = _index(rows)
    evidence = load_evidence(args.evidence)
    v3_cache = load_v3_cache(args.v3_cache)
    expected = set(inputs)
    if set(evidence) != expected or set(v3_cache) != expected:
        raise ValueError("input/evidence/V3-cache qid mismatch")
    manifest = json.loads(Path(args.router).read_text(encoding="utf-8"))
    if manifest.get("test_labels_used_for_fit") is not False:
        raise ValueError("router manifest is not train-only")

    output = Path(args.out)
    route_output = Path(args.route_out)
    output.parent.mkdir(parents=True, exist_ok=True)
    route_output.parent.mkdir(parents=True, exist_ok=True)
    done = _resume_state(output, route_output)

    plans = []
    for row in rows:
        qid = str(row["qid"])
        if qid in done:
            continue
        item = evidence[qid]
        span_mode = should_use_span(args.dataset, str(row["question"]), item, manifest)
        references = item["expert_top"] if item["expert_applicable"] else None
        prompt = build_v5_prompt(str(row["question"]), references, span_mode)
        plans.append((row, span_mode, prompt))

    generated_needed = any(span_mode for _, span_mode, _ in plans)
    model = processor = None
    if generated_needed:
        import numpy as np
        import torch
        from PIL import Image
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
        ).eval()
        model.generation_config.temperature = None
        processor = AutoProcessor.from_pretrained(
            args.model, min_pixels=4 * 28 * 28, max_pixels=512 * 28 * 28
        )
        del np  # blind mode is not part of V5; keep imports local to the generation branch

    processed = generated_count = cached_count = 0
    with output.open("a", encoding="utf-8", newline="\n") as pred_handle, route_output.open(
        "a", encoding="utf-8", newline="\n"
    ) as route_handle:
        for row, span_mode, prompt in plans:
            qid = str(row["qid"])
            pred = choose_cached_prediction(span_mode, qid, v3_cache)
            route = "v3_cache"
            if span_mode:
                import torch
                from PIL import Image

                image = Image.open(row["image"]).convert("RGB")
                messages = [
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
                ]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                model_inputs = processor(text=[text], images=[image], return_tensors="pt").to("cuda")
                with torch.no_grad():
                    generated = model.generate(
                        **model_inputs,
                        max_new_tokens=24,
                        do_sample=False,
                    )
                pred = processor.tokenizer.decode(
                    generated[0][model_inputs["input_ids"].shape[1] :], skip_special_tokens=True
                ).strip()
                route = "v5_generated"
                generated_count += 1
            else:
                cached_count += 1
            prediction_row = {"qid": qid, "pred": pred}
            validate_prediction_row(prediction_row)
            route_row = {"qid": qid, "route": route, "prompt_sha256": prompt_sha256(prompt)}
            pred_handle.write(json.dumps(prediction_row, ensure_ascii=False, sort_keys=True) + "\n")
            route_handle.write(json.dumps(route_row, ensure_ascii=False, sort_keys=True) + "\n")
            processed += 1
            if processed % 200 == 0:
                pred_handle.flush()
                route_handle.flush()
                print(
                    f"processed={processed} generated={generated_count} cached={cached_count} total_inputs={len(rows)}",
                    flush=True,
                )
    print(
        f"V5_PREDICTION_COMPLETE processed={processed} generated={generated_count} cached={cached_count} total_inputs={len(rows)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
