#!/usr/bin/env python3
"""Pre-generation prompt routing for XAlign-v5."""

from __future__ import annotations

from typing import Mapping, Sequence

from clean_protocol import build_prompt as build_v3_prompt
from xalign_v4_prompt import build_v4_prompt
from xalign_v5_router import question_prefix, route_prefix


def should_use_span(
    dataset: str,
    question: str,
    evidence_row: Mapping[str, object],
    manifest: Mapping[str, object],
) -> bool:
    dataset_row = manifest.get("datasets", {}).get(dataset)
    if not dataset_row or not dataset_row.get("span_dataset_enabled"):
        return False
    if not evidence_row.get("expert_applicable"):
        return False
    thresholds = manifest["thresholds"]
    return route_prefix(
        question_prefix(question),
        dataset_row["prefixes"],
        min_support=int(thresholds["min_prefix_support"]),
        min_purity=float(thresholds["min_prefix_open_purity"]),
    )


def build_v5_prompt(
    question: str,
    references: Sequence[str] | None,
    span_mode: bool,
) -> str:
    if span_mode:
        return build_v4_prompt(question, references)
    return build_v3_prompt(question, references)
