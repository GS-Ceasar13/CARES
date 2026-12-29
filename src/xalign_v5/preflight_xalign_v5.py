#!/usr/bin/env python3
"""Read-only source and label-leakage preflight for XAlign-v5."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, Sequence

from clean_protocol import read_jsonl


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_inference_sources(paths: Iterable[Path]) -> None:
    forbidden = (
        "scoring_private",
        "test_gold",
        "v4_posthoc_metrics",
        "xalign_v4_20260719_answer_span/test_predictions",
    )
    for path in paths:
        normalized = str(path).replace("\\", "/").lower()
        if any(token in normalized for token in forbidden):
            raise ValueError(f"forbidden inference source: {path}")


def _qids(path: Path) -> list[str]:
    rows = read_jsonl(path)
    qids = [str(row["qid"]) for row in rows]
    if len(qids) != len(set(qids)):
        raise ValueError(f"duplicate qids: {path}")
    return qids


def write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def build_source_lock(
    clean_root: Path,
    v3_root: Path,
    out_root: Path,
    router_path: Path,
    datasets: Sequence[str],
) -> dict:
    sources = [router_path]
    router = json.loads(router_path.read_text(encoding="utf-8"))
    if router.get("protocol_class") != "post_hoc_exploratory":
        raise ValueError("invalid router protocol class")
    if router.get("test_labels_used_for_fit") is not False:
        raise ValueError("router does not attest train-only fitting")
    result = {
        "protocol_class": "post_hoc_exploratory",
        "source_mutable": False,
        "router_sha256": sha256_file(router_path),
        "datasets": {},
    }
    for dataset in datasets:
        inputs = clean_root / "data" / dataset / "test_inputs.jsonl"
        sources.append(inputs)
        input_qids = _qids(inputs)
        folds = []
        for fold in range(3):
            evidence = v3_root / "test_evidence" / dataset / f"fold{fold}.jsonl"
            evidence_manifest = evidence.with_suffix(".manifest.json")
            cache = v3_root / "test_predictions" / dataset / f"fold{fold}.jsonl"
            sources.extend((evidence, evidence_manifest, cache))
            if _qids(evidence) != input_qids or _qids(cache) != input_qids:
                raise ValueError(f"V3 source qid/order mismatch: {dataset}/fold{fold}")
            manifest = json.loads(evidence_manifest.read_text(encoding="utf-8"))
            evidence_hash = sha256_file(evidence)
            if evidence_hash != str(manifest["evidence_sha256"]):
                raise ValueError(f"V3 evidence hash mismatch: {dataset}/fold{fold}")
            folds.append(
                {
                    "fold": fold,
                    "rows": len(input_qids),
                    "evidence_sha256": evidence_hash,
                    "v3_cache_sha256": sha256_file(cache),
                }
            )
        result["datasets"][dataset] = {
            "test_inputs_sha256": sha256_file(inputs),
            "span_dataset_enabled": bool(router["datasets"][dataset]["span_dataset_enabled"]),
            "folds": folds,
        }
    validate_inference_sources(sources)
    write_json_atomic(out_root / "locks" / "v5_readonly_sources.lock.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-root", type=Path, required=True)
    parser.add_argument("--v3-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--router", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    args = parser.parse_args()
    lock = build_source_lock(
        args.clean_root, args.v3_root, args.out_root, args.router, args.datasets
    )
    print(json.dumps(lock, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
