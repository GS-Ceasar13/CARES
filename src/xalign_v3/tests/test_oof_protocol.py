import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xalign_v3_core import RISK_FEATURE_KEYS, assign_group_folds, image_sha256  # noqa: E402
from xalign_v3_run import (  # noqa: E402
    build_evidence_row,
    build_fold_manifest,
    merge_oof_records,
    validate_oof_isolation,
    validate_test_evidence_row,
)


def make_rows(tmp_path):
    rows = []
    for image_index in range(6):
        image = tmp_path / f"image_{image_index}.png"
        image.write_bytes(f"pixels-{image_index}".encode())
        for question_index in range(2):
            rows.append(
                {
                    "qid": f"{image_index}-{question_index}",
                    "image": str(image),
                    "question": f"question {question_index}",
                    "answer": "yes" if image_index % 2 else "no",
                    "atype": "CLOSED",
                }
            )
    return rows


def risk_features(seed=0.1):
    return {key: float(seed + index / 100.0) for index, key in enumerate(RISK_FEATURE_KEYS)}


def test_fold_manifest_proves_zero_image_content_overlap(tmp_path):
    rows = make_rows(tmp_path)
    folds = assign_group_folds(rows, folds=3, seed=7)

    manifest = build_fold_manifest(rows, folds, dataset="fixture", seed=7)

    assert manifest["rows"] == len(rows)
    assert manifest["unique_image_contents"] == 6
    assert all(item["fit_dev_shared_image_hashes"] == 0 for item in manifest["folds"].values())
    assert sum(item["dev_rows"] for item in manifest["folds"].values()) == len(rows)


def test_test_evidence_row_is_label_blind_and_contains_risk_features():
    selected = [
        {
            "qid": "train-1",
            "question": "is there a mass?",
            "answer": "yes",
            "support": 0.9,
            "source_group": "abc",
        }
    ]
    row = build_evidence_row("test-1", selected, risk_features(), fold=0)

    assert validate_test_evidence_row(row)
    assert set(row) == {"qid", "expert_applicable", "expert_top", "provenance"}
    assert row["expert_top"] == ["a similar case: is there a mass? -> yes"]
    assert row["provenance"]["risk_features"] == risk_features()


def test_test_evidence_guard_rejects_labels_and_outcome_fields():
    row = {
        "qid": "1",
        "expert_applicable": True,
        "expert_top": ["reference"],
        "provenance": {"gain": 1.0},
    }
    with pytest.raises(ValueError, match="forbidden"):
        validate_test_evidence_row(row)


def test_oof_isolation_rejects_query_content_in_fit():
    with pytest.raises(ValueError, match="image-content leakage"):
        validate_oof_isolation("same", ["other", "same"])
    assert validate_oof_isolation("query", ["other", "third"])


def test_merge_oof_records_joins_real_train_answer_and_computes_labels(tmp_path):
    rows = make_rows(tmp_path)[:2]
    fold = 1
    evidence = {
        row["qid"]: build_evidence_row(
            row["qid"],
            [{"qid": "source", "question": "similar", "answer": row["answer"], "support": 0.9}],
            risk_features(),
            fold=fold,
        )
        for row in rows
    }
    plain = {rows[0]["qid"]: "yes", rows[1]["qid"]: rows[1]["answer"]}
    injected = {row["qid"]: row["answer"] for row in rows}

    merged = merge_oof_records(rows, evidence, plain, injected, fold=fold)

    assert [row["qid"] for row in merged] == [row["qid"] for row in rows]
    assert merged[0]["gain"] == 1.0
    assert merged[1]["harm"] == 0.0
    assert all(row["fold"] == fold for row in merged)


def test_merge_oof_records_rejects_qid_mismatch(tmp_path):
    rows = make_rows(tmp_path)[:1]
    with pytest.raises(ValueError, match="qid mismatch"):
        merge_oof_records(rows, {}, {rows[0]["qid"]: "yes"}, {rows[0]["qid"]: "no"}, fold=0)
