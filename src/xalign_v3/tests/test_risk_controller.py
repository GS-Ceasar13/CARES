import inspect
import json
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xalign_v3_core import RISK_FEATURE_KEYS  # noqa: E402
import xalign_v3_risk as risk_module  # noqa: E402
from xalign_v3_risk import (  # noqa: E402
    fit_controller,
    outcome_labels,
    predict_probabilities,
    select_policy,
)


def feature_row(seed):
    return {key: float(seed + index) / 20.0 for index, key in enumerate(RISK_FEATURE_KEYS)}


def synthetic_training_records():
    rows = []
    for index in range(12):
        fold = index % 3
        gain = float(index % 4 in {0, 1})
        harm = float(index % 4 == 3)
        rows.append(
            {
                "qid": f"q{index}",
                "fold": fold,
                "features": feature_row(index % 5),
                "gain": gain,
                "harm": harm,
            }
        )
    return rows


def test_outcome_labels_detect_gain_and_harm_without_atype():
    assert outcome_labels("no", "yes", "no")["gain"] == 1.0
    assert outcome_labels("no", "yes", "no")["harm"] == 0.0
    assert outcome_labels("no", "no", "yes")["harm"] == 1.0
    assert outcome_labels("left lower lobe", "left", "left lower lobe")["gain"] == 1.0
    assert "atype" not in inspect.signature(outcome_labels).parameters


def test_controller_training_excludes_held_fold_and_is_deterministic():
    records = synthetic_training_records()

    first, first_manifest = fit_controller(records, train_folds={0, 1}, held_fold=2, seed=7)
    second, second_manifest = fit_controller(records, train_folds={0, 1}, held_fold=2, seed=7)

    assert first_manifest["training_folds"] == [0, 1]
    assert first_manifest["held_fold"] == 2
    assert first_manifest["held_qids_used_for_fit"] == 0
    assert first_manifest["feature_keys"] == list(RISK_FEATURE_KEYS)
    assert first_manifest["losses"] == second_manifest["losses"]
    assert all(torch.equal(first.state_dict()[key], second.state_dict()[key]) for key in first.state_dict())


def test_controller_probabilities_are_finite_and_bounded():
    records = synthetic_training_records()
    model, _ = fit_controller(records, train_folds={0, 1}, held_fold=2, seed=11)

    probabilities = predict_probabilities(model, [records[2], records[5]])

    assert len(probabilities) == 2
    assert all(0.0 <= row["p_gain"] <= 1.0 for row in probabilities)
    assert all(0.0 <= row["p_harm"] <= 1.0 for row in probabilities)


def test_select_policy_improves_all_metrics_and_avoids_low_score_harm():
    dev = [
        {
            "qid": "closed_gain",
            "atype": "CLOSED",
            "answer": "no",
            "plain": "yes",
            "injected": "no",
            "p_gain": 0.95,
            "p_harm": 0.05,
        },
        {
            "qid": "open_gain",
            "atype": "OPEN",
            "answer": "left lower lobe",
            "plain": "left",
            "injected": "left lower lobe",
            "p_gain": 0.90,
            "p_harm": 0.05,
        },
        {
            "qid": "closed_harm",
            "atype": "CLOSED",
            "answer": "yes",
            "plain": "yes",
            "injected": "no",
            "p_gain": 0.05,
            "p_harm": 0.95,
        },
        {
            "qid": "open_stable",
            "atype": "OPEN",
            "answer": "heart",
            "plain": "heart",
            "injected": "heart",
            "p_gain": 0.20,
            "p_harm": 0.05,
        },
    ]

    policy = select_policy(dev, lambdas=(1.0, 2.0))

    assert policy["selected"]["closed_acc_gain"] > 0
    assert policy["selected"]["open_recall_gain"] > 0
    assert policy["selected"]["open_em_gain"] > 0
    assert policy["selected"]["harm"] == 0.0
    assert set(policy["selected"]["injected_qids"]) == {"closed_gain", "open_gain"}


def test_policy_sweep_scores_base_once_and_keeps_qids_only_for_selected_policy(monkeypatch):
    dev = []
    for index in range(40):
        closed = index % 2 == 0
        dev.append(
            {
                "qid": f"q{index}",
                "atype": "CLOSED" if closed else "OPEN",
                "answer": "yes" if closed else "left lower lobe",
                "plain": "no" if closed else "left",
                "injected": "yes" if closed else "left lower lobe",
                "p_gain": 1.0 - index / 100.0,
                "p_harm": index / 200.0,
            }
        )
    original_metrics = risk_module._metrics
    metric_calls = 0

    def counting_metrics(records, predictions):
        nonlocal metric_calls
        metric_calls += 1
        return original_metrics(records, predictions)

    monkeypatch.setattr(risk_module, "_metrics", counting_metrics)
    policy = select_policy(dev, lambdas=(1.0, 2.0))

    assert metric_calls == 1
    assert policy["selected"]["injected_qids"]
    assert all("injected_qids" not in row for row in policy["candidates"])
    assert len(json.dumps(policy)) < 50_000


def test_invalid_training_fold_request_fails_closed():
    records = synthetic_training_records()
    with pytest.raises(ValueError, match="held fold"):
        fit_controller(records, train_folds={0, 2}, held_fold=2, seed=1)
    with pytest.raises(ValueError, match="training records"):
        fit_controller(records, train_folds={9}, held_fold=2, seed=1)
