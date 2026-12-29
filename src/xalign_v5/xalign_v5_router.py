#!/usr/bin/env python3
"""Train-only, label-blind-at-inference router for XAlign-v5."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence


MIN_CONTAINED_NON_EM = 25
MIN_MEAN_SURPLUS_TOKENS = 3.0
MIN_PREFIX_SUPPORT = 20
MIN_PREFIX_OPEN_PURITY = 0.95


def normalize_text(value: object) -> str:
    text = str(value).strip().lower().replace("_", " ")
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def question_prefix(question: str) -> str:
    text = normalize_text(question)
    return text.split()[0] if text else ""


def _index(rows: Iterable[Mapping[str, object]]) -> dict[str, Mapping[str, object]]:
    result = {}
    for row in rows:
        qid = str(row["qid"])
        if qid in result:
            raise ValueError(f"duplicate qid: {qid}")
        result[qid] = row
    return result


def compute_verbosity_stats(rows: Sequence[Mapping[str, object]]) -> dict[str, float | int]:
    open_rows = 0
    wrong_open_em = 0
    contained_non_em = 0
    surplus_tokens = 0
    for row in rows:
        if str(row["atype"]).upper() != "OPEN":
            continue
        open_rows += 1
        answer = normalize_text(row["answer"])
        injected = normalize_text(row["injected"])
        if injected == answer:
            continue
        wrong_open_em += 1
        if answer and answer in injected:
            contained_non_em += 1
            surplus_tokens += len(injected.split()) - len(answer.split())
    return {
        "open_rows": open_rows,
        "wrong_open_em": wrong_open_em,
        "contained_non_em": contained_non_em,
        "mean_surplus_tokens": (
            surplus_tokens / contained_non_em if contained_non_em else 0.0
        ),
    }


def dataset_span_enabled(
    stats: Mapping[str, float | int],
    min_count: int = MIN_CONTAINED_NON_EM,
    min_surplus: float = MIN_MEAN_SURPLUS_TOKENS,
) -> bool:
    return (
        int(stats["contained_non_em"]) >= min_count
        and float(stats["mean_surplus_tokens"]) >= min_surplus
    )


def fit_open_prefixes(
    input_rows: Sequence[Mapping[str, object]],
    oof_rows: Sequence[Mapping[str, object]],
    min_support: int = MIN_PREFIX_SUPPORT,
    min_purity: float = MIN_PREFIX_OPEN_PURITY,
) -> dict[str, dict[str, float | int]]:
    del min_support, min_purity  # thresholds are applied by route_prefix and recorded in the manifest
    inputs = _index(input_rows)
    oof = _index(oof_rows)
    if set(inputs) != set(oof):
        missing_inputs = sorted(set(oof) - set(inputs))[:3]
        missing_oof = sorted(set(inputs) - set(oof))[:3]
        raise ValueError(
            f"train input/OOF qid mismatch: missing_inputs={missing_inputs} missing_oof={missing_oof}"
        )
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"support": 0, "open": 0})
    for qid, input_row in inputs.items():
        prefix = question_prefix(str(input_row["question"]))
        counts[prefix]["support"] += 1
        counts[prefix]["open"] += int(str(oof[qid]["atype"]).upper() == "OPEN")
    return {
        prefix: {
            "support": values["support"],
            "open": values["open"],
            "open_purity": values["open"] / values["support"],
        }
        for prefix, values in sorted(counts.items())
    }


def route_prefix(
    prefix: str,
    fitted: Mapping[str, Mapping[str, float | int]],
    min_support: int = MIN_PREFIX_SUPPORT,
    min_purity: float = MIN_PREFIX_OPEN_PURITY,
) -> bool:
    row = fitted.get(prefix)
    return bool(
        row
        and int(row["support"]) >= min_support
        and float(row["open_purity"]) >= min_purity
    )


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fit_router_manifest(
    clean_root: Path | str,
    v3_root: Path | str,
    datasets: Sequence[str],
) -> dict:
    clean_root = Path(clean_root)
    v3_root = Path(v3_root)
    dataset_results = {}
    for dataset in datasets:
        train_path = clean_root / "data" / dataset / "train_inputs.jsonl"
        oof_path = v3_root / "oof_records" / f"{dataset}.jsonl"
        train_rows = _read_jsonl(train_path)
        oof_rows = _read_jsonl(oof_path)
        stats = compute_verbosity_stats(oof_rows)
        prefixes = fit_open_prefixes(train_rows, oof_rows)
        dataset_results[dataset] = {
            "source_sha256": {
                "train_inputs": _sha256(train_path),
                "oof_records": _sha256(oof_path),
            },
            "rows": len(train_rows),
            "verbosity": stats,
            "span_dataset_enabled": dataset_span_enabled(stats),
            "prefixes": prefixes,
            "open_prefixes": [
                prefix for prefix in prefixes if route_prefix(prefix, prefixes)
            ],
        }
    return {
        "protocol_class": "post_hoc_exploratory",
        "reason": (
            "V4 official-test feedback motivated the mechanism; all router parameters "
            "are fitted only from official-train inputs and immutable V3 train OOF records."
        ),
        "test_labels_used_for_fit": False,
        "thresholds": {
            "min_contained_non_em": MIN_CONTAINED_NON_EM,
            "min_mean_surplus_tokens": MIN_MEAN_SURPLUS_TOKENS,
            "min_prefix_support": MIN_PREFIX_SUPPORT,
            "min_prefix_open_purity": MIN_PREFIX_OPEN_PURITY,
        },
        "datasets": {name: dataset_results[name] for name in sorted(dataset_results)},
    }
