import json
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xalign_v3_run import (  # noqa: E402
    load_feature_bundle,
    parse_args,
    partition_fold_indices,
    read_jsonl,
    write_jsonl_atomic,
)


def _make_dataset(tmp_path):
    clean = tmp_path / "clean"
    data = clean / "data" / "fixture"
    data.mkdir(parents=True)
    train = []
    fold_rows = []
    for image_index in range(6):
        image = tmp_path / f"train-{image_index}.png"
        image.write_bytes(f"pixels-{image_index}".encode())
        for question_index in range(2):
            qid = f"train-{image_index}-{question_index}"
            train.append(
                {
                    "qid": qid,
                    "image": str(image),
                    "question": "question",
                    "answer": "yes",
                    "atype": "CLOSED" if question_index == 0 else "OPEN",
                }
            )
            fold_rows.append(
                {
                    "qid": qid,
                    "fold": image_index % 3,
                    "image_sha256": f"hash-{image_index}",
                }
            )
    test_image = tmp_path / "test.png"
    test_image.write_bytes(b"test pixels")
    test = [{"qid": "test-0", "image": str(test_image), "question": "test question"}]
    write_jsonl_atomic(data / "train_full.jsonl", train)
    write_jsonl_atomic(data / "test_inputs.jsonl", test)
    out = tmp_path / "out"
    write_jsonl_atomic(out / "folds" / "fixture.jsonl", fold_rows)
    features = {
        "train_qids": [row["qid"] for row in train],
        "test_qids": [row["qid"] for row in test],
        "train_image": torch.randn(len(train), 4),
        "train_question": torch.randn(len(train), 4),
        "train_answer": torch.randn(len(train), 4),
        "test_image": torch.randn(len(test), 4),
        "test_question": torch.randn(len(test), 4),
    }
    feature_root = tmp_path / "features"
    feature_root.mkdir()
    torch.save(features, feature_root / "fixture.pt")
    return clean, out, feature_root, train, test


def test_partition_fold_indices_is_group_isolated(tmp_path):
    clean, out, _, train, _ = _make_dataset(tmp_path)
    fold_rows = read_jsonl(out / "folds" / "fixture.jsonl")

    fit, held, manifest = partition_fold_indices(train, fold_rows, held_fold=1)

    assert len(fit) + len(held) == len(train)
    assert set(fit).isdisjoint(held)
    assert manifest["fit_dev_shared_image_hashes"] == 0
    assert all(fold_rows[index]["fold"] != 1 for index in fit)
    assert all(fold_rows[index]["fold"] == 1 for index in held)


def test_load_feature_bundle_requires_exact_clean_qids(tmp_path):
    clean, _, feature_root, train, test = _make_dataset(tmp_path)

    loaded_train, loaded_test, features = load_feature_bundle(clean, feature_root, "fixture")

    assert loaded_train == train
    assert loaded_test == test
    assert features["train_image"].shape[0] == len(train)

    features["test_qids"] = ["wrong"]
    torch.save(features, feature_root / "fixture.pt")
    with pytest.raises(ValueError, match="test qids"):
        load_feature_bundle(clean, feature_root, "fixture")


def test_cli_requires_dataset_and_fold_for_fold_stages(tmp_path):
    common = [
        "--stage", "dev-head", "--clean-root", str(tmp_path),
        "--feature-root", str(tmp_path), "--out-root", str(tmp_path / "out"),
    ]
    with pytest.raises(SystemExit):
        parse_args(common)
    args = parse_args(common + ["--ds", "slake", "--fold", "2", "--device", "cpu"])
    assert args.ds == "slake"
    assert args.fold == 2
    assert str(args.device) == "cpu"


def test_cli_never_accepts_private_scoring_path_argument():
    with pytest.raises(SystemExit):
        parse_args(["--stage", "audit", "--scoring-private", "forbidden"])

