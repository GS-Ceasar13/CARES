#!/usr/bin/env python3
"""Post-hoc-only diagnostics for frozen XAlign-v3 test predictions.

The simulator can only *remove* an already selected V3 injection. Removed
items fall back to the deterministic frozen Base prediction. It therefore
does not invent counterfactual predictions for evidence that V3 never used.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Callable, Iterable, Mapping


STOP = {"the", "a", "an", "of", "is", "are", "in", "on", "at", "to", "and", "or", "this", "that", "it"}


def norm(value):
    value = str(value).strip().lower().replace("_", " ")
    return " ".join(re.sub(r"[^\w\s]", " ", value).split())


def tokens(value):
    return [token for token in norm(value).split() if token not in STOP]


def open_recall(prediction, answer):
    target = tokens(answer)
    predicted = set(tokens(prediction))
    return sum(token in predicted for token in target) / len(target) if target else 0.0


def item_ok(prediction, row):
    if row["atype"] == "CLOSED":
        return norm(prediction) == norm(row["answer"])
    return open_recall(prediction, row["answer"]) >= 0.999


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def index_rows(rows: Iterable[Mapping], value_key: str | None = None):
    indexed = {}
    for row in rows:
        qid = str(row["qid"])
        if qid in indexed:
            raise ValueError(f"duplicate qid: {qid}")
        indexed[qid] = row[value_key] if value_key else row
    return indexed


def score_predictions(gold, base_predictions, predictions):
    qids = set(gold)
    if set(base_predictions) != qids or set(predictions) != qids:
        raise ValueError("prediction/gold qid mismatch")
    closed = [qid for qid in qids if gold[qid]["atype"] == "CLOSED"]
    opened = [qid for qid in qids if gold[qid]["atype"] == "OPEN"]
    return {
        "closed_acc": sum(item_ok(predictions[qid], gold[qid]) for qid in closed) / len(closed),
        "open_recall": sum(open_recall(predictions[qid], gold[qid]["answer"]) for qid in opened) / len(opened),
        "open_em": sum(norm(predictions[qid]) == norm(gold[qid]["answer"]) for qid in opened) / len(opened),
        "harm": sum(
            item_ok(base_predictions[qid], gold[qid]) and not item_ok(predictions[qid], gold[qid])
            for qid in qids
        ) / len(qids),
        "n_closed": len(closed),
        "n_open": len(opened),
    }


def simulate_subset(gold_rows, base_rows, injected_rows, evidence_rows, predicate: Callable[[Mapping], bool]):
    gold = index_rows(gold_rows)
    base = index_rows(base_rows, "pred")
    injected = index_rows(injected_rows, "pred")
    evidence = index_rows(evidence_rows)
    qids = set(gold)
    if set(base) != qids or set(injected) != qids or set(evidence) != qids:
        raise ValueError("prediction/evidence/gold qid mismatch")

    predictions = {}
    selected_qids = set()
    for qid in qids:
        row = evidence[qid]
        applicable = bool(row.get("expert_applicable"))
        if not applicable and norm(injected[qid]) != norm(base[qid]):
            raise ValueError(f"nonselected prediction differs from base: {qid}")
        retained = applicable and bool(predicate(row))
        predictions[qid] = injected[qid] if retained else base[qid]
        if retained:
            selected_qids.add(qid)

    help_count = sum(
        not item_ok(base[qid], gold[qid]) and item_ok(predictions[qid], gold[qid]) for qid in qids
    )
    harm_count = sum(
        item_ok(base[qid], gold[qid]) and not item_ok(predictions[qid], gold[qid]) for qid in qids
    )
    by_type = {}
    for atype in ("CLOSED", "OPEN"):
        typed = [qid for qid in qids if gold[qid]["atype"] == atype]
        by_type[atype.lower()] = {
            "rows": len(typed),
            "selected": sum(qid in selected_qids for qid in typed),
            "changed": sum(qid in selected_qids and norm(predictions[qid]) != norm(base[qid]) for qid in typed),
            "help": sum(
                qid in selected_qids and not item_ok(base[qid], gold[qid]) and item_ok(predictions[qid], gold[qid])
                for qid in typed
            ),
            "harm": sum(
                qid in selected_qids and item_ok(base[qid], gold[qid]) and not item_ok(predictions[qid], gold[qid])
                for qid in typed
            ),
        }
    return {
        "selected": len(selected_qids),
        "changed": sum(norm(predictions[qid]) != norm(base[qid]) for qid in qids),
        "help": help_count,
        "harm_count": harm_count,
        "by_type": by_type,
        "metrics": score_predictions(gold, base, predictions),
    }


def nested_feature(row, name):
    if name == "risk_score":
        return float(row["provenance"]["risk_gate"]["score"])
    if name in {"p_gain", "p_harm"}:
        return float(row["provenance"]["risk_gate"][name])
    return float(row["provenance"]["risk_features"][name])


def quantile_grid(values, count=24):
    values = sorted(set(float(value) for value in values if math.isfinite(float(value))))
    if not values:
        return []
    if len(values) <= count:
        return values
    return sorted({values[round(index * (len(values) - 1) / (count - 1))] for index in range(count)})


def candidate_sweep(gold, base, injected, evidence):
    applicable = [row for row in evidence if row.get("expert_applicable")]
    specifications = [
        ("risk_score", ">="),
        ("p_gain", ">="),
        ("p_harm", "<="),
        ("top_support", ">="),
        ("support_std", "<="),
        ("answer_pair_min", ">="),
        ("cluster_share", ">="),
        ("contradiction", "<="),
        ("unique_answer_ratio", "<="),
        ("unique_answer_ratio", ">="),
    ]
    candidates = []
    for feature, direction in specifications:
        thresholds = quantile_grid([nested_feature(row, feature) for row in applicable])
        for threshold in thresholds:
            if direction == ">=":
                predicate = lambda row, f=feature, t=threshold: nested_feature(row, f) >= t
            else:
                predicate = lambda row, f=feature, t=threshold: nested_feature(row, f) <= t
            summary = simulate_subset(gold, base, injected, evidence, predicate)
            candidates.append({
                "feature": feature,
                "direction": direction,
                "threshold": threshold,
                **summary,
            })
    zero_harm = [item for item in candidates if item["harm_count"] == 0 and item["selected"] > 0]
    zero_harm.sort(
        key=lambda item: (
            item["metrics"]["closed_acc"] + item["metrics"]["open_recall"] + item["metrics"]["open_em"],
            item["selected"],
        ),
        reverse=True,
    )
    candidates.sort(
        key=lambda item: (
            -item["harm_count"],
            item["metrics"]["closed_acc"] + item["metrics"]["open_recall"] + item["metrics"]["open_em"],
        ),
        reverse=True,
    )
    return {"zero_harm_top": zero_harm[:20], "best_tradeoff_top": candidates[:20]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    root = Path(args.result_root)
    v3_metrics = json.loads((root / "v3_posthoc_metrics.json").read_text(encoding="utf-8"))
    result = {
        "protocol_class": "post_hoc_exploratory",
        "counterfactual_scope": "tighten_existing_v3_injections_only",
        "datasets": {},
    }
    for dataset in ("vqarad", "slake", "pathvqa"):
        gold = read_jsonl(root / "scoring_private" / f"{dataset}_test_gold.jsonl")
        base = read_jsonl(root / "predictions" / dataset / "base.jsonl")
        dataset_result = {"folds": []}
        for fold in range(3):
            injected = read_jsonl(root / "test_predictions" / dataset / f"fold{fold}.jsonl")
            evidence = read_jsonl(root / "test_evidence" / dataset / f"fold{fold}.jsonl")
            observed = simulate_subset(gold, base, injected, evidence, lambda row: True)
            expected = v3_metrics["datasets"][dataset]["folds"][fold]
            for metric in ("closed_acc", "open_recall", "open_em", "harm"):
                if abs(observed["metrics"][metric] - float(expected[metric])) > 1e-12:
                    raise AssertionError(f"{dataset}/fold{fold}/{metric} does not reproduce frozen scorer")
            dataset_result["folds"].append({
                "fold": fold,
                "observed": observed,
                "single_feature_sweep": candidate_sweep(gold, base, injected, evidence),
            })
        result["datasets"][dataset] = dataset_result
    output = Path(args.out)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"V3_POSTHOC_DIAGNOSTIC_COMPLETE out={output}")


if __name__ == "__main__":
    main()
