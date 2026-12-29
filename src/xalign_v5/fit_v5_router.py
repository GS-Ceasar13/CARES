#!/usr/bin/env python3
"""Fit and atomically freeze the XAlign-v5 train-only router."""

import argparse
import json
import os
from pathlib import Path

from xalign_v5_router import fit_router_manifest


def write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-root", required=True)
    parser.add_argument("--v3-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--datasets", nargs="+", default=["vqarad", "slake", "pathvqa"])
    args = parser.parse_args()
    manifest = fit_router_manifest(args.clean_root, args.v3_root, args.datasets)
    output = Path(args.out)
    write_json_atomic(output, manifest)
    enabled = [
        name for name, row in manifest["datasets"].items() if row["span_dataset_enabled"]
    ]
    print(f"V5_ROUTER_COMPLETE out={output} enabled={','.join(enabled)}", flush=True)


if __name__ == "__main__":
    main()
