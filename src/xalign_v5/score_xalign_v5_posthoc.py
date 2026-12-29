#!/usr/bin/env python3
"""Score a complete XAlign-v5 train-routed matrix as post-hoc exploratory."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
from pathlib import Path
from typing import Mapping, Sequence

from clean_protocol import read_jsonl


STOP = {"the", "a", "an", "of", "is", "are", "in", "on", "at", "to", "and", "or", "this", "that", "it"}


def write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def norm(value: object) -> str:
    text = str(value).strip().lower().replace("_", " ")
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def tokens(value: object) -> list[str]:
    return [token for token in norm(value).split() if token not in STOP]


def open_recall(prediction: object, answer: object) -> float:
    target = tokens(answer)
    predicted = set(tokens(prediction))
    return sum(token in predicted for token in target) / len(target) if target else 0.0


def _prediction_map(path: Path) -> dict[str, str]:
    rows = read_jsonl(path)
    result = {str(row["qid"]): str(row["pred"]) for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate prediction qids: {path}")
    return result


def score_predictions(
    predictions: Mapping[str, str],
    gold: Mapping[str, Mapping[str, object]],
    *,
    base: Mapping[str, str],
) -> dict[str, float]:
    if set(predictions) != set(gold) or set(base) != set(gold):
        raise ValueError("prediction/base/gold qids do not match")
    closed = [qid for qid, row in gold.items() if str(row["atype"]) == "CLOSED"]
    opened = [qid for qid, row in gold.items() if str(row["atype"]) == "OPEN"]
    if not closed or not opened:
        raise ValueError("scoring requires CLOSED and OPEN test rows")

    def fully_correct(prediction: str, row: Mapping[str, object]) -> bool:
        if str(row["atype"]) == "CLOSED":
            return norm(prediction) == norm(row["answer"])
        return open_recall(prediction, row["answer"]) >= 0.999

    return {
        "closed_acc": sum(norm(predictions[qid]) == norm(gold[qid]["answer"]) for qid in closed) / len(closed),
        "open_recall": sum(open_recall(predictions[qid], gold[qid]["answer"]) for qid in opened) / len(opened),
        "open_em": sum(norm(predictions[qid]) == norm(gold[qid]["answer"]) for qid in opened) / len(opened),
        "harm": sum(
            fully_correct(base[qid], gold[qid]) and not fully_correct(predictions[qid], gold[qid])
            for qid in gold
        ) / len(gold),
        "n_closed": float(len(closed)),
        "n_open": float(len(opened)),
    }


def run_score_stage(clean_root: Path, out_root: Path, *, datasets: Sequence[str]) -> dict:
    marker = Path(out_root) / "runtime" / "V5_TEST_GENERATION_COMPLETE"
    if not marker.is_file():
        raise PermissionError("refusing private scoring before the generation-complete marker")
    report = {
        "method": "XAlign-v5-train-routed-span",
        "protocol_class": "post_hoc_exploratory",
        "reason": (
            "Official-test feedback from XAlign-v4 motivated train-routed span formatting. "
            "All router parameters use official-train/OOF data, but XAlign-v5 remains post-hoc "
            "exploratory and must not be represented as blind or confirmatory."
        ),
        "datasets": {},
    }
    metric_keys = ("closed_acc", "open_recall", "open_em", "harm")
    for dataset in datasets:
        gold_rows = read_jsonl(Path(clean_root) / "scoring_private" / f"{dataset}_test_gold.jsonl")
        gold = {str(row["qid"]): row for row in gold_rows}
        if len(gold) != len(gold_rows):
            raise ValueError(f"duplicate gold qids: {dataset}")
        base = _prediction_map(Path(clean_root) / "predictions" / dataset / "base.jsonl")
        folds = []
        for fold in range(3):
            path = Path(out_root) / "test_predictions" / dataset / f"fold{fold}.jsonl"
            predictions = _prediction_map(path)
            metrics = score_predictions(predictions, gold, base=base)
            folds.append({"fold": fold, **metrics})
        mean = {key: statistics.fmean(row[key] for row in folds) for key in metric_keys}
        std = {
            key: statistics.stdev(row[key] for row in folds) if len(folds) > 1 else 0.0
            for key in metric_keys
        }
        if not all(math.isfinite(value) for value in (*mean.values(), *std.values())):
            raise ValueError(f"non-finite score: {dataset}")
        report["datasets"][dataset] = {"folds": folds, "mean": mean, "std": std}
    write_json_atomic(Path(out_root) / "results" / "v5_posthoc_metrics.json", report)
    write_json_atomic(
        Path(out_root) / "results" / "test_feedback_registry.json",
        {
            "official_test_feedback_opened": True,
            "versions_using_feedback": ["v4-answer-span", "v5-train-routed-span"],
            "allowed_claim_class": "post_hoc_exploratory",
            "forbidden_claims": ["blind test", "untouched test", "confirmatory model selection"],
        },
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    args = parser.parse_args()
    result = run_score_stage(args.clean_root, args.out_root, datasets=args.datasets)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
