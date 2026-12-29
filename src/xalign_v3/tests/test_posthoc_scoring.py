import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from score_xalign_v3_posthoc import run_score_stage  # noqa: E402
from xalign_v3_run import write_jsonl_atomic  # noqa: E402


def test_posthoc_score_requires_complete_generation_and_scores_three_folds(tmp_path):
    clean = tmp_path / "clean"
    out = tmp_path / "out"
    gold = [
        {"qid": "c", "answer": "yes", "atype": "CLOSED"},
        {"qid": "o", "answer": "left lung", "atype": "OPEN"},
    ]
    write_jsonl_atomic(clean / "scoring_private" / "fixture_test_gold.jsonl", gold)
    write_jsonl_atomic(
        clean / "predictions" / "fixture" / "base.jsonl",
        [{"qid": "c", "pred": "no"}, {"qid": "o", "pred": "left"}],
    )
    for fold in range(3):
        write_jsonl_atomic(
            out / "test_predictions" / "fixture" / f"fold{fold}.jsonl",
            [{"qid": "c", "pred": "yes"}, {"qid": "o", "pred": "left lung"}],
        )

    with pytest.raises(PermissionError, match="generation-complete"):
        run_score_stage(clean, out, datasets=("fixture",))

    marker = out / "runtime" / "V3_TEST_GENERATION_COMPLETE"
    marker.parent.mkdir(parents=True)
    marker.write_text("complete\n", encoding="utf-8")
    result = run_score_stage(clean, out, datasets=("fixture",))

    assert result["protocol_class"] == "post_hoc_exploratory"
    assert result["datasets"]["fixture"]["mean"]["closed_acc"] == 1.0
    assert result["datasets"]["fixture"]["mean"]["open_em"] == 1.0
    assert len(result["datasets"]["fixture"]["folds"]) == 3

