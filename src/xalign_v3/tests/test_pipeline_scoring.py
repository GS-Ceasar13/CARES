import json
import sys
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xalign_v3_run import (  # noqa: E402
    apply_risk_gate,
    read_jsonl,
    score_coherent_candidates,
    validate_test_evidence_row,
    write_jsonl_atomic,
)


class IdentityHead(nn.Module):
    def forward(self, image, question):
        return F.normalize(image + question, dim=-1)


def candidate(qid, answer):
    return {"qid": qid, "question": f"question {qid}", "answer": answer, "image": f"{qid}.png"}


def test_scoring_excludes_same_content_and_builds_coherent_evidence():
    query_image = F.normalize(torch.tensor([[1.0, 0.0]]), dim=-1)
    query_question = F.normalize(torch.tensor([[1.0, 0.0]]), dim=-1)
    candidate_image = F.normalize(torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]), dim=-1)
    candidate_question = F.normalize(torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]), dim=-1)
    candidate_answer = F.normalize(torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), dim=-1)
    rows = [candidate("same", "yes"), candidate("other", "yes"), candidate("third", "no")]

    evidence = score_coherent_candidates(
        IdentityHead(),
        query_qids=["query"],
        query_image=query_image,
        query_question=query_question,
        query_hashes=["same-hash"],
        candidate_rows=rows,
        candidate_image=candidate_image,
        candidate_question=candidate_question,
        candidate_answer=candidate_answer,
        candidate_hashes=["same-hash", "other-hash", "third-hash"],
        fold=0,
        device=torch.device("cpu"),
        batch_size=2,
    )

    assert len(evidence) == 1
    assert evidence[0]["expert_applicable"] is True
    assert all(source["source_qid"] != "same" for source in evidence[0]["provenance"]["sources"])
    assert "-> yes" in evidence[0]["expert_top"][0]


def test_scoring_fails_when_every_candidate_has_same_content():
    vector = F.normalize(torch.tensor([[1.0, 0.0]]), dim=-1)
    with pytest.raises(ValueError, match="finite candidate"):
        score_coherent_candidates(
            IdentityHead(),
            query_qids=["q"],
            query_image=vector,
            query_question=vector,
            query_hashes=["same"],
            candidate_rows=[candidate("c", "yes")],
            candidate_image=vector,
            candidate_question=vector,
            candidate_answer=vector,
            candidate_hashes=["same"],
            fold=0,
            device=torch.device("cpu"),
            batch_size=1,
        )


def test_risk_gate_clears_rejected_evidence_before_generation():
    rows = [
        {
            "qid": "keep",
            "expert_applicable": True,
            "expert_top": ["reference keep"],
            "provenance": {"risk_features": _features(), "sources": [], "fold": 0},
        },
        {
            "qid": "drop",
            "expert_applicable": True,
            "expert_top": ["reference drop"],
            "provenance": {"risk_features": _features(), "sources": [], "fold": 0},
        },
    ]
    probabilities = [{"p_gain": 0.9, "p_harm": 0.1}, {"p_gain": 0.1, "p_harm": 0.9}]
    policy = {"lambda_harm": 1.0, "threshold": 0.5}

    gated = apply_risk_gate(rows, probabilities, policy)

    assert gated[0]["expert_applicable"] is True
    assert gated[1]["expert_applicable"] is False
    assert gated[1]["expert_top"] == []
    assert all(validate_test_evidence_row(row) for row in gated)
    assert gated[0]["provenance"]["risk_gate"]["selected"] is True


def _features():
    from xalign_v3_core import RISK_FEATURE_KEYS

    return {key: float(index) for index, key in enumerate(RISK_FEATURE_KEYS)}


def test_atomic_jsonl_round_trip_and_duplicate_guard(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_jsonl_atomic(path, [{"qid": "1", "value": 2}, {"qid": "2", "value": 3}])
    assert read_jsonl(path) == [{"qid": "1", "value": 2}, {"qid": "2", "value": 3}]
    assert not path.with_suffix(".jsonl.tmp").exists()
    with pytest.raises(ValueError, match="duplicate qid"):
        write_jsonl_atomic(path, [{"qid": "1"}, {"qid": "1"}])
