#!/usr/bin/env python3
"""Verify SHA-256 checksums, GitHub size compliance, and zero raw medical images."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

FORBIDDEN_IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff",
    ".gif", ".webp", ".dcm", ".nii",
}
MAX_GITHUB_BYTES = 50 * 1024 * 1024  # conservative 50 MB guard (GitHub hard limit is 100 MB)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    errors: list[str] = []

    # 1. Scan for forbidden raw medical images and oversized files
    file_count = 0
    for p in root.rglob("*"):
        if ".git" in p.parts or not p.is_file():
            continue
        file_count += 1
        if p.suffix.lower() in FORBIDDEN_IMAGE_EXTS or p.name.lower().endswith(".nii.gz"):
            errors.append(f"FORBIDDEN_IMAGE: {p.relative_to(root)}")
        if p.stat().st_size > MAX_GITHUB_BYTES:
            errors.append(f"OVERSIZED_FILE ({p.stat().st_size} B): {p.relative_to(root)}")

    # 2. Verify SHA256SUMS.txt
    sums_path = root / "manifests" / "SHA256SUMS.txt"
    if not sums_path.exists():
        errors.append("MISSING: manifests/SHA256SUMS.txt")
    else:
        checked = 0
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            expected, rel = line.split("  ", 1)
            target = root / rel
            if not target.exists():
                errors.append(f"MISSING_FILE: {rel}")
                continue
            actual = sha256_file(target)
            if actual != expected.lower():
                errors.append(f"HASH_MISMATCH: {rel} (expected {expected[:12]}, got {actual[:12]})")
            checked += 1
        print(f"Verified {checked} entries in manifests/SHA256SUMS.txt")

    # 3. Verify V5 9-fold policy SHA-256 prefixes against Table S18
    pol_path = root / "manifests" / "v5_9fold_policies.json"
    pol = json.loads(pol_path.read_text(encoding="utf-8"))
    router_actual = sha256_file(root / pol["pathvqa_span_router"]["path"])
    if not router_actual.startswith(pol["pathvqa_span_router"]["sha256_prefix"]):
        errors.append("ROUTER_HASH_MISMATCH")
    for row in pol["policies"]:
        for key_path, key_pfx in [("risk_ckpt", "risk_sha256_prefix"), ("align_ckpt", "align_sha256_prefix")]:
            actual = sha256_file(root / row[key_path])
            if not actual.startswith(row[key_pfx]):
                errors.append(f"POLICY_HASH_MISMATCH: {row[key_path]}")

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    print(f"[PASS] Scanned {file_count} files: 0 raw medical images, 0 oversized files, all SHA-256 checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
