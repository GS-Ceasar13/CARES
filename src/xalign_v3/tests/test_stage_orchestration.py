import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xalign_v3_core import RISK_FEATURE_KEYS  # noqa: E402
from xalign_v3_run import fit_risk_policies, prepare_group_folds, read_jsonl, write_jsonl_atomic  # noqa: E402


def test_prepare_group_folds_writes_zero_overlap_artifacts(tmp_path):
    clean = tmp_path / "clean"
    data = clean / "data" / "fixture"
    data.mkdir(parents=True)
    rows = []
    for image_index in range(6):
        image = tmp_path / f"image-{image_index}.png"
        image.write_bytes(f"pixels-{image_index}".encode())
        for question in range(2):
            rows.append(
                {
                    "qid": f"{image_index}-{question}",
                    "image": str(image),
                    "question": "question",
                    "answer": "yes",
                    "atype": "CLOSED",
                }
            )
    write_jsonl_atomic(data / "train_full.jsonl", rows)

    prepare_group_folds(clean, tmp_path / "out", datasets=("fixture",), seed=7)

    fold_rows = read_jsonl(tmp_path / "out" / "folds" / "fixture.jsonl")
    manifest = json.loads((tmp_path / "out" / "folds" / "fixture.manifest.json").read_text())
    assert len(fold_rows) == len(rows)
    assert set(row["fold"] for row in fold_rows) == {0, 1, 2}
    assert all(item["fit_dev_shared_image_hashes"] == 0 for item in manifest["folds"].values())


def _features(offset):
    return {key: float(offset + index / 20) for index, key in enumerate(RISK_FEATURE_KEYS)}


def test_fit_risk_policies_writes_three_fold_isolated_policies(tmp_path):
    records = []
    for fold in range(3):
        records.extend(
            [
                {
                    "qid": f"c-gain-{fold}", "fold": fold, "features": _features(fold),
                    "gain": 1.0, "harm": 0.0, "atype": "CLOSED", "answer": "no",
                    "plain": "yes", "injected": "no",
                },
                {
                    "qid": f"c-harm-{fold}", "fold": fold, "features": _features(fold + 3),
                    "gain": 0.0, "harm": 1.0, "atype": "CLOSED", "answer": "yes",
                    "plain": "yes", "injected": "no",
                },
                {
                    "qid": f"o-gain-{fold}", "fold": fold, "features": _features(fold + 6),
                    "gain": 1.0, "harm": 0.0, "atype": "OPEN", "answer": "left lung",
                    "plain": "left", "injected": "left lung",
                },
                {
                    "qid": f"o-stable-{fold}", "fold": fold, "features": _features(fold + 9),
                    "gain": 0.0, "harm": 0.0, "atype": "OPEN", "answer": "heart",
                    "plain": "heart", "injected": "heart",
                },
            ]
        )

    summary = fit_risk_policies(records, tmp_path / "risk", seed=11, steps=10)

    assert set(summary["folds"]) == {"0", "1", "2"}
    for fold in range(3):
        manifest = json.loads((tmp_path / "risk" / f"fold{fold}.manifest.json").read_text())
        policy = json.loads((tmp_path / "risk" / f"fold{fold}.policy.json").read_text())
        assert manifest["held_fold"] == fold
        assert manifest["held_qids_used_for_fit"] == 0
        assert policy["selected"]["lambda_harm"] in {1.0, 2.0, 3.0, 4.0}
        assert (tmp_path / "risk" / f"fold{fold}.pt").is_file()
