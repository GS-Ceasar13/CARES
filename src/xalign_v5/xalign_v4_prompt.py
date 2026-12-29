#!/usr/bin/env python3
"""Label-blind answer-span presentation for XAlign-v4 evidence."""

from __future__ import annotations

from typing import Sequence

from clean_protocol import build_prompt as build_clean_prompt


V4_EVIDENCE_TEMPLATE = (
    "You are given a medical image, a question, and retrieved reference cases from the training set. "
    "The image is the primary evidence; references and candidate spans may be imperfect and must be "
    "ignored when the image does not support them. Return the shortest answer span that directly "
    "answers the question. Respond with only the answer: do not explain, restate the question, or "
    "add surrounding words. References: {references}{candidates} Question: {question}"
)


def extract_candidate_answers(references: Sequence[str] | None, limit: int = 3) -> list[str]:
    if limit < 0:
        raise ValueError("limit must be non-negative")
    candidates = []
    seen = set()
    for index, reference in enumerate(references or []):
        _, separator, tail = str(reference).rpartition("->")
        candidate = tail.strip() if separator else ""
        key = candidate.casefold()
        if candidate and key not in seen:
            seen.add(key)
            candidates.append((candidate, index))
    candidates.sort(key=lambda item: (len(item[0].split()), len(item[0]), item[1]))
    return [candidate for candidate, _ in candidates[:limit]]


def build_v4_prompt(question: str, references: Sequence[str] | None = None) -> str:
    refs = []
    seen = set()
    for reference in references or []:
        text = str(reference).strip()
        if text and text not in seen:
            seen.add(text)
            refs.append(text)
    if not refs:
        return build_clean_prompt(question, None)

    numbered_refs = " ".join(f"{index}. {item}" for index, item in enumerate(refs, 1))
    candidate_answers = extract_candidate_answers(refs)
    candidates = ""
    if candidate_answers:
        numbered_candidates = " ".join(
            f"{index}. {item}" for index, item in enumerate(candidate_answers, 1)
        )
        candidates = f" Candidate answer spans (shortest first): {numbered_candidates}."
    return V4_EVIDENCE_TEMPLATE.format(
        references=numbered_refs,
        candidates=candidates,
        question=str(question).strip(),
    )
