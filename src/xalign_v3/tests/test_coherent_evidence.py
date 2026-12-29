import math
import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xalign_v3_core import RISK_FEATURE_KEYS, select_coherent_evidence  # noqa: E402


def make_candidates(answers, supports):
    return [
        {
            "qid": str(index),
            "question": f"question {index}",
            "answer": answer,
            "support": float(support),
            "question_similarity": 0.9 - index * 0.05,
            "image_similarity": 0.8 - index * 0.04,
            "source_group": f"g{index}",
        }
        for index, (answer, support) in enumerate(zip(answers, supports))
    ]


def normalized_tensor(values):
    return F.normalize(torch.tensor(values, dtype=torch.float32), dim=-1)


def test_yes_and_no_are_never_injected_together():
    candidates = make_candidates(["yes", "no", "yes"], [0.9, 0.89, 0.8])
    embeddings = normalized_tensor([[1, 0], [0, 1], [1, 0]])

    selected, features = select_coherent_evidence(candidates, embeddings, max_items=3)

    answers = {row["answer"] for row in selected}
    assert answers == {"yes"}
    assert not ({"yes", "no"} <= answers)
    assert features["contradiction"] == 1.0
    assert features["cluster_share"] == pytest.approx(1.7 / (0.9 + 0.89 + 0.8))


def test_open_answers_use_semantic_cluster_and_stable_ties():
    candidates = make_candidates(
        ["left lung", "left pulmonary field", "right kidney"], [0.8, 0.8, 0.79]
    )
    embeddings = normalized_tensor([[1, 0], [0.98, 0.02], [0, 1]])

    selected, features = select_coherent_evidence(
        candidates, embeddings, semantic_threshold=0.75
    )

    assert [row["answer"] for row in selected] == ["left lung", "left pulmonary field"]
    assert features["contradiction"] == 0.0


def test_risk_features_have_fixed_finite_schema():
    candidates = make_candidates(["mass", "tumor", "normal"], [0.9, 0.7, 0.2])
    embeddings = normalized_tensor([[1, 0], [0.9, 0.1], [0, 1]])

    selected, features = select_coherent_evidence(candidates, embeddings)

    assert selected
    assert tuple(features) == RISK_FEATURE_KEYS
    assert len(features) == 14
    assert all(math.isfinite(value) for value in features.values())
    assert 0.0 <= features["cluster_share"] <= 1.0
    assert 0.0 < features["unique_answer_ratio"] <= 1.0


def test_singleton_uses_neutral_pairwise_statistics():
    candidates = make_candidates(["yes"], [0.9])
    selected, features = select_coherent_evidence(candidates, normalized_tensor([[1, 0]]))

    assert len(selected) == 1
    assert features["answer_pair_mean"] == 1.0
    assert features["answer_pair_min"] == 1.0
    assert features["score_margin"] == 0.9


def test_invalid_candidate_inputs_fail_closed():
    with pytest.raises(ValueError, match="candidate"):
        select_coherent_evidence([], torch.empty(0, 2))
    with pytest.raises(ValueError, match="embedding rows"):
        select_coherent_evidence(make_candidates(["yes"], [0.9]), torch.empty(2, 2))
    bad = make_candidates(["yes"], [float("nan")])
    with pytest.raises(ValueError, match="finite"):
        select_coherent_evidence(bad, normalized_tensor([[1, 0]]))
