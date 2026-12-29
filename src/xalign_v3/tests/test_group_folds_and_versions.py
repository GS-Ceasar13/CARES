import hashlib
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xalign_v3_core import assign_group_folds, image_sha256  # noqa: E402
from xalign_v3_version import create_version, discover_source_files, transition_status  # noqa: E402


def test_same_image_bytes_never_cross_folds(tmp_path):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    c = tmp_path / "c.png"
    a.write_bytes(b"same-image")
    b.write_bytes(b"same-image")
    c.write_bytes(b"other-image")
    rows = [
        {"qid": "1", "image": str(a)},
        {"qid": "2", "image": str(b)},
        {"qid": "3", "image": str(c)},
    ]

    folds = assign_group_folds(rows, folds=3, seed=20260718)

    assert folds["1"] == folds["2"]
    assert image_sha256(a) == image_sha256(b)
    assert image_sha256(a) != image_sha256(c)


def test_group_folds_are_deterministic_balanced_and_qid_complete(tmp_path):
    rows = []
    for index, count in enumerate((4, 3, 2, 1, 1, 1)):
        image = tmp_path / f"group_{index}.png"
        image.write_bytes(f"image-{index}".encode())
        for question in range(count):
            rows.append({"qid": f"{index}-{question}", "image": str(image)})

    first = assign_group_folds(rows, folds=3, seed=7)
    second = assign_group_folds(list(reversed(rows)), folds=3, seed=7)
    counts = [sum(fold == index for fold in first.values()) for index in range(3)]

    assert first == second
    assert set(first) == {row["qid"] for row in rows}
    assert max(counts) - min(counts) <= 2


def test_duplicate_qid_and_missing_image_fail_closed(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(b"image")
    with pytest.raises(ValueError, match="duplicate qid"):
        assign_group_folds(
            [{"qid": "1", "image": str(image)}, {"qid": "1", "image": str(image)}]
        )
    with pytest.raises(FileNotFoundError):
        assign_group_folds([{"qid": "1", "image": str(tmp_path / "missing.png")}])


def test_version_creation_is_immutable_and_hashed(tmp_path):
    code = tmp_path / "core.py"
    code.write_text("x = 1\n", encoding="utf-8")

    path = create_version(tmp_path / "versions", "v3a", {"seed": 20260718}, [code])
    manifest = json.loads((path / "code_manifest.json").read_text(encoding="utf-8"))
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))

    assert config == {"seed": 20260718}
    assert manifest["files"][str(code.resolve())]["sha256"] == hashlib.sha256(
        code.read_bytes()
    ).hexdigest()
    with pytest.raises(FileExistsError):
        create_version(tmp_path / "versions", "v3a", {"seed": 20260718}, [code])


def test_status_transitions_preserve_history_and_reject_invalid_state(tmp_path):
    code = tmp_path / "core.py"
    code.write_text("x = 1\n", encoding="utf-8")
    version = create_version(tmp_path / "versions", "v3a", {}, [code])

    transition_status(version, "running", "local tests")
    transition_status(version, "retained", "dev metric improved")
    status = json.loads((version / "STATUS.json").read_text(encoding="utf-8"))

    assert [item["status"] for item in status["history"]] == ["created", "running", "retained"]
    with pytest.raises(ValueError, match="invalid status"):
        transition_status(version, "best", "not a registered state")


def test_source_discovery_excludes_interpreter_caches(tmp_path):
    (tmp_path / "core.py").write_text("x = 1\n", encoding="utf-8")
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "core.pyc").write_bytes(b"unstable-cache")
    (tmp_path / "run.sh").write_text("#!/bin/sh\n", encoding="utf-8")

    discovered = discover_source_files(tmp_path)

    assert [path.name for path in discovered] == ["core.py", "run.sh"]
