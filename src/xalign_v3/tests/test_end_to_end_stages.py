import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
LOCAL_LEGACY = ROOT.parents[0] / "claude_xalign_20260718"
LEGACY = LOCAL_LEGACY if LOCAL_LEGACY.is_dir() else Path("/home/ubuntu/remedi_vqa")
sys.path.insert(0, str(ROOT))

from test_cli_stages import _make_dataset  # noqa: E402
from xalign_v3_run import (  # noqa: E402
    fit_risk_policies,
    prepare_group_folds,
    read_jsonl,
    run_audit_stage,
    run_dev_evidence_stage,
    run_dev_head_stage,
    run_oof_merge_stage,
    run_test_evidence_stage,
    validate_test_evidence_row,
    write_jsonl_atomic,
)


def test_cpu_stages_build_oof_risk_and_label_blind_test_evidence(tmp_path):
    clean, out, feature_root, train, test = _make_dataset(tmp_path)
    prepare_group_folds(clean, out, datasets=("fixture",), seed=7)
    plain = []
    for row in train:
        plain.append({"qid": row["qid"], "pred": "no"})
    plain_path = clean / "predictions" / "development" / "fixture" / "base_train.jsonl"
    write_jsonl_atomic(plain_path, plain)

    for fold in range(3):
        head_manifest = run_dev_head_stage(
            clean,
            feature_root,
            out,
            "fixture",
            fold,
            legacy_code_root=LEGACY,
            device=torch.device("cpu"),
            seed=7,
            hidden_dim=8,
            epochs=1,
            train_batch_size=8,
            learning_rate=1e-3,
        )
        assert head_manifest["partition"]["fit_dev_shared_image_hashes"] == 0
        evidence_manifest = run_dev_evidence_stage(
            clean,
            feature_root,
            out,
            "fixture",
            fold,
            legacy_code_root=LEGACY,
            device=torch.device("cpu"),
            score_batch_size=4,
        )
        evidence = read_jsonl(out / "oof_evidence" / "fixture" / f"fold{fold}.jsonl")
        assert evidence_manifest["rows"] == len(evidence)
        assert all(validate_test_evidence_row(row) for row in evidence)
        injected = [{"qid": row["qid"], "pred": "yes"} for row in evidence]
        write_jsonl_atomic(out / "oof_predictions" / "fixture" / f"fold{fold}.jsonl", injected)

    records = run_oof_merge_stage(clean, out, "fixture")
    assert len(records) == len(train)
    fit_risk_policies(records, out / "risk" / "fixture", seed=7, steps=5)

    for fold in range(3):
        manifest = run_test_evidence_stage(
            clean,
            feature_root,
            out,
            "fixture",
            fold,
            legacy_code_root=LEGACY,
            device=torch.device("cpu"),
            score_batch_size=4,
        )
        rows = read_jsonl(out / "test_evidence" / "fixture" / f"fold{fold}.jsonl")
        assert manifest["rows"] == len(test)
        assert all(validate_test_evidence_row(row) for row in rows)
        assert "scoring_private" not in json.dumps(rows)

    audit = run_audit_stage(clean, out, datasets=("fixture",))
    assert audit["status"] == "PASS"
    assert audit["datasets"]["fixture"]["test_evidence_folds"] == 3
