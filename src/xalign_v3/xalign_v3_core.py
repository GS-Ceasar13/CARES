#!/usr/bin/env python3
"""Dependency-light primitives for XAlign-v3."""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch.nn import functional as F


RISK_FEATURE_KEYS = (
    "top_support",
    "score_margin",
    "support_mean",
    "support_std",
    "question_top",
    "question_mean",
    "image_top",
    "image_mean",
    "answer_pair_mean",
    "answer_pair_min",
    "cluster_share",
    "contradiction",
    "unique_answer_ratio",
    "evidence_count",
)


def image_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assign_group_folds(
    rows: Sequence[Mapping[str, object]], *, folds: int = 3, seed: int = 20260718
) -> dict[str, int]:
    """Assign image-content groups to deterministic approximately balanced folds."""
    if folds < 2:
        raise ValueError("folds must be at least two")
    groups: dict[str, list[str]] = defaultdict(list)
    seen = set()
    path_hashes: dict[str, str] = {}
    for row in rows:
        qid = str(row.get("qid", "")).strip()
        if not qid:
            raise ValueError("qid must be non-empty")
        if qid in seen:
            raise ValueError(f"duplicate qid: {qid}")
        seen.add(qid)
        path = str(row.get("image", "")).strip()
        if not path:
            raise ValueError(f"image must be non-empty for qid={qid}")
        if path not in path_hashes:
            path_hashes[path] = image_sha256(path)
        groups[path_hashes[path]].append(qid)

    def group_key(item: tuple[str, list[str]]) -> tuple[int, str]:
        group_hash, qids = item
        tie = hashlib.sha256(f"{seed}:{group_hash}".encode("utf-8")).hexdigest()
        return -len(qids), tie

    loads = [0] * folds
    assignment: dict[str, int] = {}
    for _, qids in sorted(groups.items(), key=group_key):
        fold = min(range(folds), key=lambda index: (loads[index], index))
        for qid in qids:
            assignment[qid] = fold
        loads[fold] += len(qids)
    return assignment


def normalize_answer(value: object) -> str:
    text = str(value).strip().lower().replace("_", " ")
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def _validate_candidate(candidate: Mapping[str, object], index: int) -> None:
    required = {"qid", "question", "answer", "support", "question_similarity", "image_similarity"}
    missing = required - set(candidate)
    if missing:
        raise ValueError(f"candidate {index} missing fields: {sorted(missing)}")
    for key in ("support", "question_similarity", "image_similarity"):
        value = float(candidate[key])
        if not math.isfinite(value):
            raise ValueError(f"candidate {index} {key} must be finite")
    if float(candidate["support"]) < 0.0:
        raise ValueError(f"candidate {index} support must be non-negative")


def select_coherent_evidence(
    candidates: Sequence[Mapping[str, object]],
    answer_embeddings: torch.Tensor,
    *,
    max_items: int = 3,
    semantic_threshold: float = 0.75,
) -> tuple[list[dict], dict[str, float]]:
    """Choose one answer-coherent candidate cluster and return fixed risk features."""
    if not candidates:
        raise ValueError("at least one candidate is required")
    if max_items < 1:
        raise ValueError("max_items must be positive")
    if not -1.0 <= float(semantic_threshold) <= 1.0:
        raise ValueError("semantic_threshold must be in [-1, 1]")
    if answer_embeddings.ndim != 2 or answer_embeddings.shape[0] != len(candidates):
        raise ValueError("answer embedding rows must match candidates")
    if not bool(torch.isfinite(answer_embeddings).all()):
        raise ValueError("answer embeddings must be finite")
    for index, candidate in enumerate(candidates):
        _validate_candidate(candidate, index)

    embeddings = F.normalize(answer_embeddings.float(), dim=-1)
    answers = [normalize_answer(candidate["answer"]) for candidate in candidates]
    binary = {answer for answer in answers if answer in {"yes", "no"}}
    contradiction = float(binary == {"yes", "no"})
    assigned = set()
    clusters: list[list[int]] = []
    for seed in range(len(candidates)):
        if seed in assigned:
            continue
        seed_answer = answers[seed]
        cluster = [seed]
        assigned.add(seed)
        for index in range(seed + 1, len(candidates)):
            if index in assigned:
                continue
            answer = answers[index]
            if seed_answer in {"yes", "no"} or answer in {"yes", "no"}:
                compatible = answer == seed_answer
            else:
                compatible = float(embeddings[seed] @ embeddings[index]) >= float(semantic_threshold)
            if compatible:
                cluster.append(index)
                assigned.add(index)
        clusters.append(cluster)

    def cluster_key(cluster: list[int]) -> tuple[float, int]:
        return sum(float(candidates[index]["support"]) for index in cluster), -cluster[0]

    chosen_cluster = max(clusters, key=cluster_key)
    selected_indices = chosen_cluster[: int(max_items)]
    selected = [dict(candidates[index]) for index in selected_indices]
    supports = [float(candidates[index]["support"]) for index in selected_indices]
    all_supports = sorted((float(candidate["support"]) for candidate in candidates), reverse=True)
    questions = [float(candidates[index]["question_similarity"]) for index in selected_indices]
    images = [float(candidates[index]["image_similarity"]) for index in selected_indices]
    selected_embeddings = embeddings.index_select(0, torch.tensor(selected_indices, dtype=torch.long))
    pairwise = selected_embeddings @ selected_embeddings.T
    pair_values = [
        float(pairwise[i, j])
        for i in range(len(selected_indices))
        for j in range(i + 1, len(selected_indices))
    ]
    pair_mean = sum(pair_values) / len(pair_values) if pair_values else 1.0
    pair_min = min(pair_values) if pair_values else 1.0
    cluster_support = sum(float(candidates[index]["support"]) for index in chosen_cluster)
    total_support = sum(float(candidate["support"]) for candidate in candidates)
    cluster_share = cluster_support / total_support if total_support > 0 else 0.0
    support_mean = sum(supports) / len(supports)
    support_var = sum((value - support_mean) ** 2 for value in supports) / len(supports)
    features = {
        "top_support": max(supports),
        "score_margin": all_supports[0] - all_supports[1] if len(all_supports) > 1 else all_supports[0],
        "support_mean": support_mean,
        "support_std": math.sqrt(support_var),
        "question_top": max(questions),
        "question_mean": sum(questions) / len(questions),
        "image_top": max(images),
        "image_mean": sum(images) / len(images),
        "answer_pair_mean": pair_mean,
        "answer_pair_min": pair_min,
        "cluster_share": cluster_share,
        "contradiction": contradiction,
        "unique_answer_ratio": len(set(answers)) / len(answers),
        "evidence_count": float(len(selected)),
    }
    if tuple(features) != RISK_FEATURE_KEYS or not all(math.isfinite(value) for value in features.values()):
        raise ValueError("risk feature schema must be fixed and finite")
    return selected, features
