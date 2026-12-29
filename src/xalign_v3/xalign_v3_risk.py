#!/usr/bin/env python3
"""Train-only counterfactual injection risk calibration for XAlign-v3."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Mapping, Sequence

import torch
from torch import nn

from xalign_v3_core import RISK_FEATURE_KEYS, normalize_answer


STOP = {"the", "a", "an", "of", "is", "are", "in", "on", "at", "to", "and", "or", "this", "that", "it"}


def _tokens(value: object) -> list[str]:
    return [token for token in normalize_answer(value).split() if token not in STOP]


def token_recall(prediction: object, answer: object) -> float:
    target = _tokens(answer)
    predicted = set(_tokens(prediction))
    return sum(token in predicted for token in target) / len(target) if target else 0.0


def _quality(prediction: object, answer: object) -> tuple[float, bool, float, bool]:
    exact = normalize_answer(prediction) == normalize_answer(answer)
    recall = token_recall(prediction, answer)
    score = 0.5 * float(exact) + 0.5 * recall
    fully_correct = bool(exact or recall >= 0.999)
    return score, exact, recall, fully_correct


def outcome_labels(answer: str, plain: str, injected: str) -> dict[str, float]:
    plain_quality, plain_exact, plain_recall, plain_full = _quality(plain, answer)
    injected_quality, injected_exact, injected_recall, injected_full = _quality(injected, answer)
    return {
        "gain": float(injected_quality > plain_quality + 1e-12),
        "harm": float(plain_full and not injected_full),
        "plain_quality": plain_quality,
        "injected_quality": injected_quality,
        "plain_exact": float(plain_exact),
        "injected_exact": float(injected_exact),
        "plain_recall": plain_recall,
        "injected_recall": injected_recall,
    }


class RiskController(nn.Module):
    def __init__(self, feature_dim: int):
        super().__init__()
        self.linear = nn.Linear(int(feature_dim), 2)
        self.register_buffer("feature_mean", torch.zeros(int(feature_dim)))
        self.register_buffer("feature_std", torch.ones(int(feature_dim)))

    def set_standardization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        if mean.shape != self.feature_mean.shape or std.shape != self.feature_std.shape:
            raise ValueError("standardization shape mismatch")
        self.feature_mean.copy_(mean)
        self.feature_std.copy_(std)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear((features - self.feature_mean) / self.feature_std)


def _feature_tensor(records: Sequence[Mapping[str, object]]) -> torch.Tensor:
    rows = []
    for record in records:
        features = record.get("features")
        if not isinstance(features, Mapping) or set(features) != set(RISK_FEATURE_KEYS):
            raise ValueError("risk features must use the registered ordered schema")
        values = [float(features[key]) for key in RISK_FEATURE_KEYS]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("risk features must be finite")
        rows.append(values)
    return torch.tensor(rows, dtype=torch.float32)


def fit_controller(
    records: Sequence[Mapping[str, object]],
    *,
    train_folds: set[int],
    held_fold: int,
    seed: int,
    steps: int = 200,
) -> tuple[RiskController, dict]:
    if int(held_fold) in {int(fold) for fold in train_folds}:
        raise ValueError("held fold cannot be used for controller fitting")
    selected = [record for record in records if int(record["fold"]) in train_folds]
    if not selected:
        raise ValueError("no training records for requested folds")
    qids = [str(record["qid"]) for record in selected]
    if len(qids) != len(set(qids)):
        raise ValueError("duplicate training qids")
    features = _feature_tensor(selected)
    labels = torch.tensor(
        [[float(record["gain"]), float(record["harm"])] for record in selected],
        dtype=torch.float32,
    )
    if not bool(torch.isfinite(labels).all()) or bool(((labels < 0) | (labels > 1)).any()):
        raise ValueError("gain/harm labels must be finite in [0, 1]")
    mean = features.mean(dim=0)
    std = features.std(dim=0, unbiased=False)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    torch.manual_seed(int(seed))
    model = RiskController(features.shape[1])
    model.set_standardization(mean, std)
    positives = labels.sum(dim=0)
    negatives = len(labels) - positives
    pos_weight = torch.where(positives > 0, negatives / positives.clamp_min(1.0), torch.ones_like(positives))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
    losses = []
    model.train()
    for _ in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(features), labels)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    qid_hash = hashlib.sha256("\n".join(sorted(qids)).encode("utf-8")).hexdigest()
    manifest = {
        "training_folds": sorted(int(fold) for fold in train_folds),
        "held_fold": int(held_fold),
        "held_qids_used_for_fit": sum(int(record["fold"]) == int(held_fold) for record in selected),
        "training_rows": len(selected),
        "training_qid_sha256": qid_hash,
        "feature_keys": list(RISK_FEATURE_KEYS),
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "positive_weight": pos_weight.tolist(),
        "seed": int(seed),
        "steps": int(steps),
        "losses": losses,
    }
    return model, manifest


def predict_probabilities(
    model: RiskController, records: Sequence[Mapping[str, object]]
) -> list[dict[str, float]]:
    if not records:
        return []
    features = _feature_tensor(records)
    with torch.no_grad():
        probabilities = torch.sigmoid(model(features)).tolist()
    return [
        {"p_gain": float(row[0]), "p_harm": float(row[1])}
        for row in probabilities
    ]


def _metrics(records: Sequence[Mapping[str, object]], predictions: Mapping[str, str]) -> dict[str, float]:
    closed = [record for record in records if str(record["atype"]) == "CLOSED"]
    opened = [record for record in records if str(record["atype"]) == "OPEN"]
    if not closed or not opened:
        raise ValueError("development policy selection requires CLOSED and OPEN rows")
    closed_acc = sum(
        normalize_answer(predictions[str(record["qid"])]) == normalize_answer(record["answer"])
        for record in closed
    ) / len(closed)
    open_recall = sum(
        token_recall(predictions[str(record["qid"])], record["answer"]) for record in opened
    ) / len(opened)
    open_em = sum(
        normalize_answer(predictions[str(record["qid"])]) == normalize_answer(record["answer"])
        for record in opened
    ) / len(opened)
    return {"closed_acc": closed_acc, "open_recall": open_recall, "open_em": open_em}


def select_policy(
    dev_records: Sequence[Mapping[str, object]], *, lambdas: Sequence[float] = (1.0, 2.0, 3.0, 4.0)
) -> dict:
    if not dev_records:
        raise ValueError("development records are required")
    qids = [str(record["qid"]) for record in dev_records]
    if len(qids) != len(set(qids)):
        raise ValueError("duplicate development qids")
    plain = {str(record["qid"]): str(record["plain"]) for record in dev_records}
    base = _metrics(dev_records, plain)
    closed_count = sum(str(record["atype"]) == "CLOSED" for record in dev_records)
    open_count = sum(str(record["atype"]) == "OPEN" for record in dev_records)
    contributions = {}
    for record in dev_records:
        qid = str(record["qid"])
        _, plain_exact, plain_recall, plain_full = _quality(record["plain"], record["answer"])
        _, injected_exact, injected_recall, injected_full = _quality(
            record["injected"], record["answer"]
        )
        atype = str(record["atype"])
        contributions[qid] = {
            "closed": int(injected_exact) - int(plain_exact) if atype == "CLOSED" else 0,
            "open_recall": injected_recall - plain_recall if atype == "OPEN" else 0.0,
            "open_em": int(injected_exact) - int(plain_exact) if atype == "OPEN" else 0,
            "harm": int(plain_full and not injected_full),
        }
    candidates = []
    for lambda_harm in lambdas:
        value = float(lambda_harm)
        if value < 0 or not math.isfinite(value):
            raise ValueError("lambdas must be finite and non-negative")
        scores = {
            str(record["qid"]): float(record["p_gain"]) - value * float(record["p_harm"])
            for record in dev_records
        }
        thresholds = sorted(set(scores.values()), reverse=True)
        closed_delta = 0
        open_recall_delta = 0.0
        open_em_delta = 0
        harm_count = 0
        selected_count = 0
        for threshold in thresholds:
            added_qids = [qid for qid, score in scores.items() if score == threshold]
            for qid in added_qids:
                contribution = contributions[qid]
                closed_delta += int(contribution["closed"])
                open_recall_delta += float(contribution["open_recall"])
                open_em_delta += int(contribution["open_em"])
                harm_count += int(contribution["harm"])
            selected_count += len(added_qids)
            metrics = {
                "closed_acc": base["closed_acc"] + closed_delta / closed_count,
                "open_recall": base["open_recall"] + open_recall_delta / open_count,
                "open_em": base["open_em"] + open_em_delta / open_count,
            }
            gains = {key: metrics[key] - base[key] for key in metrics}
            candidates.append(
                {
                    "lambda_harm": value,
                    "threshold": float(threshold),
                    **metrics,
                    "closed_acc_gain": gains["closed_acc"],
                    "open_recall_gain": gains["open_recall"],
                    "open_em_gain": gains["open_em"],
                    "minimum_metric_gain": min(gains.values()),
                    "mean_metric_gain": sum(gains.values()) / len(gains),
                    "harm": harm_count / len(dev_records),
                    "coverage": selected_count / len(dev_records),
                }
            )
        candidates.append(
            {
                "lambda_harm": value,
                "threshold": math.nextafter(max(thresholds), math.inf),
                **base,
                "closed_acc_gain": 0.0,
                "open_recall_gain": 0.0,
                "open_em_gain": 0.0,
                "minimum_metric_gain": 0.0,
                "mean_metric_gain": 0.0,
                "harm": 0.0,
                "coverage": 0.0,
            }
        )
    selected = max(
        candidates,
        key=lambda row: (
            row["minimum_metric_gain"],
            row["mean_metric_gain"],
            -row["harm"],
            row["threshold"],
            row["lambda_harm"],
        ),
    )
    selected = dict(selected)
    selected_scores = {
        str(record["qid"]): float(record["p_gain"])
        - float(selected["lambda_harm"]) * float(record["p_harm"])
        for record in dev_records
    }
    selected["injected_qids"] = sorted(
        qid for qid, score in selected_scores.items() if score >= float(selected["threshold"])
    )
    return {"base": base, "selected": selected, "candidates": candidates}
