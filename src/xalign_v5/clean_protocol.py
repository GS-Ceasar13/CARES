#!/usr/bin/env python3
"""Shared, dependency-light integrity primitives for the clean REMEDI run."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, Mapping, Sequence


INFERENCE_KEYS = frozenset({"qid", "image", "question"})
PREDICTION_KEYS = frozenset({"qid", "pred"})
CONFIDENCE_KEYS = frozenset({"qid", "confidence"})
EVIDENCE_KEYS = frozenset({"qid", "expert_applicable", "expert_top", "provenance"})
FORBIDDEN_KEYS = frozenset(
    {"answer", "answers", "label", "labels", "atype", "answer_type", "content_type", "correct"}
)

PLAIN_TEMPLATE = (
    "Answer the medical visual question concisely. Respond with only the answer. Question: {question}"
)
EVIDENCE_TEMPLATE = (
    "You are given a medical image, a question, and reference cases from the training set. "
    "References may be imperfect; use the image as primary evidence and the references only for "
    "comparison. Answer concisely with only the answer. References: {references} Question: {question}"
)


def _require_text(value: object, field: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field} must be non-empty")
    return text


def sanitize_test_row(raw: Mapping[str, object]) -> dict[str, str]:
    """Create a new generation record by positive field selection."""
    row = {key: _require_text(raw.get(key, ""), key) for key in INFERENCE_KEYS}
    validate_inference_row(row)
    return row


def validate_inference_row(row: Mapping[str, object]) -> bool:
    keys = set(row)
    forbidden = sorted(keys & FORBIDDEN_KEYS)
    if forbidden:
        raise ValueError(f"forbidden generation fields: {forbidden}")
    if keys != INFERENCE_KEYS:
        raise ValueError(f"generation schema must be exactly {sorted(INFERENCE_KEYS)}, got {sorted(keys)}")
    for key in INFERENCE_KEYS:
        _require_text(row[key], key)
    return True


def validate_prediction_row(row: Mapping[str, object]) -> bool:
    keys = set(row)
    forbidden = sorted(keys & FORBIDDEN_KEYS)
    if forbidden:
        raise ValueError(f"forbidden prediction fields: {forbidden}")
    if keys != PREDICTION_KEYS:
        raise ValueError(f"prediction schema must be exactly {sorted(PREDICTION_KEYS)}, got {sorted(keys)}")
    _require_text(row["qid"], "qid")
    if not isinstance(row["pred"], str):
        raise ValueError("pred must be a string")
    return True


def validate_confidence_row(row: Mapping[str, object]) -> bool:
    keys = set(row)
    forbidden = sorted(keys & FORBIDDEN_KEYS)
    if forbidden:
        raise ValueError(f"forbidden confidence fields: {forbidden}")
    if keys != CONFIDENCE_KEYS:
        raise ValueError(f"confidence schema must be exactly {sorted(CONFIDENCE_KEYS)}, got {sorted(keys)}")
    _require_text(row["qid"], "qid")
    value = row["confidence"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
        raise ValueError("confidence must be a number in [0, 1]")
    return True


def validate_evidence_row(row: Mapping[str, object]) -> bool:
    keys = set(row)
    forbidden = sorted(keys & FORBIDDEN_KEYS)
    if forbidden:
        raise ValueError(f"forbidden evidence fields: {forbidden}")
    required = {"qid", "expert_applicable", "expert_top"}
    if not required <= keys or not keys <= EVIDENCE_KEYS:
        raise ValueError(f"invalid evidence schema: {sorted(keys)}")
    _require_text(row["qid"], "qid")
    if not isinstance(row["expert_applicable"], bool):
        raise ValueError("expert_applicable must be bool")
    if not isinstance(row["expert_top"], list) or not all(isinstance(x, str) for x in row["expert_top"]):
        raise ValueError("expert_top must be a list of strings")
    return True


def build_prompt(question: str, evidence: Sequence[str] | None = None) -> str:
    question = _require_text(question, "question")
    refs = []
    seen = set()
    for item in evidence or []:
        text = str(item).strip()
        if text and text not in seen:
            refs.append(text)
            seen.add(text)
    if not refs:
        return PLAIN_TEMPLATE.format(question=question)
    numbered = " ".join(f"{index}. {item}" for index, item in enumerate(refs, 1))
    return EVIDENCE_TEMPLATE.format(references=numbered, question=question)


def read_jsonl(path: str | os.PathLike[str]) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{lineno}") from exc
    return rows


def _unique_qids(rows: Iterable[Mapping[str, object]]) -> None:
    seen = set()
    for row in rows:
        qid = str(row["qid"])
        if qid in seen:
            raise ValueError(f"duplicate qid: {qid}")
        seen.add(qid)


def write_inference_jsonl(path: str | os.PathLike[str], rows: Sequence[Mapping[str, object]]) -> None:
    materialized = [dict(row) for row in rows]
    for row in materialized:
        validate_inference_row(row)
    _unique_qids(materialized)
    _write_jsonl_atomic(path, materialized)


def write_jsonl_atomic(path: str | os.PathLike[str], rows: Sequence[Mapping[str, object]]) -> None:
    _unique_qids(rows)
    _write_jsonl_atomic(path, rows)


def _write_jsonl_atomic(path: str | os.PathLike[str], rows: Sequence[Mapping[str, object]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    with open(temp, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, target)


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
