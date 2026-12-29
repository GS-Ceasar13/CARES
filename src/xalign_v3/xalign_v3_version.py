#!/usr/bin/env python3
"""Immutable version directories and audit manifests for XAlign-v3."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence


VALID_STATUSES = frozenset(
    {"created", "running", "retained", "rejected", "failed", "frozen_test_candidate"}
)
SOURCE_SUFFIXES = frozenset({".py", ".sh", ".json", ".yaml", ".yml", ".md"})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def create_version(
    root: Path, version_id: str, config: Mapping[str, object], code_paths: Sequence[Path]
) -> Path:
    version_id = str(version_id).strip()
    if not version_id or version_id in {".", ".."} or any(c in version_id for c in "/\\"):
        raise ValueError("version_id must be a simple non-empty directory name")
    target = Path(root) / version_id
    target.mkdir(parents=True, exist_ok=False)
    files = {}
    for value in code_paths:
        path = Path(value).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        files[str(path)] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
    _write_json_atomic(target / "config.json", dict(config))
    _write_json_atomic(
        target / "code_manifest.json",
        {"version_id": version_id, "created_at": _now(), "files": files},
    )
    _write_json_atomic(
        target / "STATUS.json",
        {
            "version_id": version_id,
            "status": "created",
            "history": [{"status": "created", "reason": "version created", "at": _now()}],
        },
    )
    return target


def transition_status(version_dir: Path, status: str, reason: str) -> None:
    if status not in VALID_STATUSES:
        raise ValueError(f"invalid status: {status}")
    path = Path(version_dir) / "STATUS.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["status"] = status
    value.setdefault("history", []).append({"status": status, "reason": str(reason), "at": _now()})
    _write_json_atomic(path, value)


def discover_source_files(source_root: Path) -> list[Path]:
    root = Path(source_root)
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SOURCE_SUFFIXES
        and "__pycache__" not in path.parts
        and ".pytest_cache" not in path.parts
    )


def _main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    snapshot = subparsers.add_parser("snapshot")
    snapshot.add_argument("--root", type=Path, required=True)
    snapshot.add_argument("--version-id", required=True)
    snapshot.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    sources = discover_source_files(args.source_root)
    target = create_version(args.root, args.version_id, {"source_root": str(args.source_root)}, sources)
    print(target)


if __name__ == "__main__":
    _main()
