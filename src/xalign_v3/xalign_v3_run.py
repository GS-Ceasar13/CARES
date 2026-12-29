#!/usr/bin/env python3
"""Auditable OOF and inference pipeline for XAlign-v3."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch.nn import functional as F

from xalign_v3_core import (
    RISK_FEATURE_KEYS,
    assign_group_folds,
    image_sha256,
    select_coherent_evidence,
)
from xalign_v3_risk import (
    RiskController,
    fit_controller,
    outcome_labels,
    predict_probabilities,
    select_policy,
)


FORBIDDEN_TEST_KEYS = frozenset(
    {
        "answer",
        "answers",
        "label",
        "labels",
        "atype",
        "answer_type",
        "content_type",
        "plain",
        "injected",
        "gain",
        "harm",
        "correct",
    }
)

DATASETS = ("vqarad", "slake", "pathvqa")
FOLD_STAGES = frozenset({"dev-head", "dev-evidence", "test-evidence"})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_strings(values: Sequence[object]) -> str:
    payload = "\n".join(str(value) for value in values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def torch_load_compatible(path: Path, *, map_location: str | torch.device = "cpu") -> object:
    try:
        return torch.load(Path(path), map_location=map_location, weights_only=False)
    except TypeError as error:
        if "weights_only" not in str(error):
            raise
        return torch.load(Path(path), map_location=map_location)


def load_feature_bundle(
    clean_root: Path, feature_root: Path, dataset: str
) -> tuple[list[dict], list[dict], Mapping[str, object]]:
    data = Path(clean_root) / "data" / str(dataset)
    train_rows = read_jsonl(data / "train_full.jsonl")
    test_rows = read_jsonl(data / "test_inputs.jsonl")
    features = torch_load_compatible(Path(feature_root) / f"{dataset}.pt", map_location="cpu")
    train_qids = [str(row["qid"]) for row in train_rows]
    test_qids = [str(row["qid"]) for row in test_rows]
    if list(features.get("train_qids", [])) != train_qids:
        raise ValueError(f"feature cache train qids do not match clean data: {dataset}")
    if list(features.get("test_qids", [])) != test_qids:
        raise ValueError(f"feature cache test qids do not match clean data: {dataset}")
    required = {
        "train_image": len(train_rows),
        "train_question": len(train_rows),
        "train_answer": len(train_rows),
        "test_image": len(test_rows),
        "test_question": len(test_rows),
    }
    for key, rows in required.items():
        tensor = features.get(key)
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or tensor.shape[0] != rows:
            raise ValueError(f"invalid feature tensor {key} for dataset={dataset}")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"non-finite feature tensor {key} for dataset={dataset}")
    return train_rows, test_rows, features


def partition_fold_indices(
    train_rows: Sequence[Mapping[str, object]],
    fold_rows: Sequence[Mapping[str, object]],
    *,
    held_fold: int,
) -> tuple[list[int], list[int], dict]:
    fold_by_qid = {str(row["qid"]): row for row in fold_rows}
    qids = [str(row["qid"]) for row in train_rows]
    if len(fold_by_qid) != len(fold_rows) or set(fold_by_qid) != set(qids):
        raise ValueError("fold rows do not match training qids")
    fit = [index for index, qid in enumerate(qids) if int(fold_by_qid[qid]["fold"]) != int(held_fold)]
    held = [index for index, qid in enumerate(qids) if int(fold_by_qid[qid]["fold"]) == int(held_fold)]
    if not fit or not held or set(fit) & set(held) or len(fit) + len(held) != len(train_rows):
        raise ValueError("invalid fit/held fold partition")
    fit_hashes = {str(fold_by_qid[qids[index]]["image_sha256"]) for index in fit}
    held_hashes = {str(fold_by_qid[qids[index]]["image_sha256"]) for index in held}
    overlap = fit_hashes & held_hashes
    if overlap:
        raise ValueError("image-content overlap in fold partition")
    return fit, held, {
        "held_fold": int(held_fold),
        "fit_rows": len(fit),
        "dev_rows": len(held),
        "fit_image_hashes": len(fit_hashes),
        "dev_image_hashes": len(held_hashes),
        "fit_dev_shared_image_hashes": len(overlap),
        "fit_qid_sha256": sha256_strings(sorted(qids[index] for index in fit)),
        "dev_qid_sha256": sha256_strings(sorted(qids[index] for index in held)),
    }


def build_fold_manifest(
    rows: Sequence[Mapping[str, object]],
    fold_map: Mapping[str, int],
    *,
    dataset: str,
    seed: int,
) -> dict:
    qids = [str(row["qid"]) for row in rows]
    if len(qids) != len(set(qids)):
        raise ValueError("duplicate qids in fold rows")
    if set(qids) != set(fold_map):
        raise ValueError("fold map qid mismatch")
    cache = {}
    row_hash = {}
    for row in rows:
        path = str(row["image"])
        if path not in cache:
            cache[path] = image_sha256(path)
        row_hash[str(row["qid"])] = cache[path]
    fold_ids = sorted({int(value) for value in fold_map.values()})
    folds = {}
    for fold in fold_ids:
        dev_qids = {qid for qid, value in fold_map.items() if int(value) == fold}
        fit_qids = set(qids) - dev_qids
        dev_hashes = {row_hash[qid] for qid in dev_qids}
        fit_hashes = {row_hash[qid] for qid in fit_qids}
        folds[str(fold)] = {
            "fit_rows": len(fit_qids),
            "dev_rows": len(dev_qids),
            "fit_image_hashes": len(fit_hashes),
            "dev_image_hashes": len(dev_hashes),
            "fit_dev_shared_image_hashes": len(fit_hashes & dev_hashes),
        }
    return {
        "dataset": str(dataset),
        "seed": int(seed),
        "rows": len(rows),
        "unique_image_contents": len(set(row_hash.values())),
        "folds": folds,
    }


def build_evidence_row(
    qid: object,
    selected: Sequence[Mapping[str, object]],
    risk_features: Mapping[str, object],
    *,
    fold: int,
) -> dict:
    if set(risk_features) != set(RISK_FEATURE_KEYS):
        raise ValueError("risk feature schema mismatch")
    evidence = [
        f"a similar case: {str(candidate['question']).strip()} -> {str(candidate['answer']).strip()}"
        for candidate in selected
    ]
    sources = [
        {
            "source_qid": str(candidate["qid"]),
            "support": float(candidate["support"]),
            "source_group": str(candidate.get("source_group", "")),
        }
        for candidate in selected
    ]
    row = {
        "qid": str(qid),
        "expert_applicable": bool(evidence),
        "expert_top": evidence,
        "provenance": {
            "selector_version": "xalign_v3",
            "fold": int(fold),
            "risk_features": {key: float(risk_features[key]) for key in RISK_FEATURE_KEYS},
            "sources": sources,
        },
    }
    validate_test_evidence_row(row)
    return row


def _find_forbidden_keys(value: object) -> set[str]:
    found = set()
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key) in FORBIDDEN_TEST_KEYS:
                found.add(str(key))
            found.update(_find_forbidden_keys(item))
    elif isinstance(value, list):
        for item in value:
            found.update(_find_forbidden_keys(item))
    return found


def validate_test_evidence_row(row: Mapping[str, object]) -> bool:
    expected = {"qid", "expert_applicable", "expert_top", "provenance"}
    if set(row) != expected:
        raise ValueError(f"test evidence keys must be {sorted(expected)}")
    forbidden = sorted(_find_forbidden_keys(row))
    if forbidden:
        raise ValueError(f"forbidden test evidence keys: {forbidden}")
    if not str(row["qid"]).strip():
        raise ValueError("qid must be non-empty")
    if not isinstance(row["expert_applicable"], bool):
        raise ValueError("expert_applicable must be bool")
    if not isinstance(row["expert_top"], list) or not all(
        isinstance(item, str) for item in row["expert_top"]
    ):
        raise ValueError("expert_top must be a list of strings")
    if bool(row["expert_top"]) != row["expert_applicable"]:
        raise ValueError("expert_applicable must match evidence presence")
    provenance = row["provenance"]
    if not isinstance(provenance, Mapping):
        raise ValueError("provenance must be a mapping")
    risk = provenance.get("risk_features")
    if not isinstance(risk, Mapping) or set(risk) != set(RISK_FEATURE_KEYS):
        raise ValueError("registered risk features are required")
    return True


def validate_oof_isolation(query_image_sha256: str, fit_image_sha256: Sequence[str]) -> bool:
    if str(query_image_sha256) in {str(value) for value in fit_image_sha256}:
        raise ValueError("image-content leakage between OOF query and fit corpus")
    return True


def merge_oof_records(
    train_rows: Sequence[Mapping[str, object]],
    evidence: Mapping[str, Mapping[str, object]],
    plain: Mapping[str, str],
    injected: Mapping[str, str],
    *,
    fold: int,
) -> list[dict]:
    qids = [str(row["qid"]) for row in train_rows]
    expected = set(qids)
    if len(qids) != len(expected) or set(evidence) != expected or set(plain) != expected or set(injected) != expected:
        raise ValueError("OOF qid mismatch")
    output = []
    for row in train_rows:
        qid = str(row["qid"])
        evidence_row = evidence[qid]
        validate_test_evidence_row(evidence_row)
        labels = outcome_labels(str(row["answer"]), str(plain[qid]), str(injected[qid]))
        output.append(
            {
                "qid": qid,
                "fold": int(fold),
                "features": dict(evidence_row["provenance"]["risk_features"]),
                "answer": str(row["answer"]),
                "atype": str(row["atype"]),
                "plain": str(plain[qid]),
                "injected": str(injected[qid]),
                **labels,
            }
        )
    return output


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    qids = [str(row["qid"]) for row in rows]
    if len(qids) != len(set(qids)):
        raise ValueError("duplicate qid in JSONL output")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)


def write_json_atomic(path: Path, value: object) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)


def prepare_group_folds(
    clean_root: Path,
    out_root: Path,
    *,
    datasets: Sequence[str],
    seed: int = 20260718,
) -> dict:
    summary = {}
    for dataset in datasets:
        rows = read_jsonl(Path(clean_root) / "data" / dataset / "train_full.jsonl")
        fold_map = assign_group_folds(rows, folds=3, seed=int(seed))
        path_hashes = {}
        fold_rows = []
        for row in rows:
            path = str(row["image"])
            if path not in path_hashes:
                path_hashes[path] = image_sha256(path)
            fold_rows.append(
                {
                    "qid": str(row["qid"]),
                    "fold": int(fold_map[str(row["qid"])]),
                    "image_sha256": path_hashes[path],
                }
            )
        manifest = build_fold_manifest(rows, fold_map, dataset=dataset, seed=int(seed))
        if any(item["fit_dev_shared_image_hashes"] for item in manifest["folds"].values()):
            raise ValueError(f"image group overlap detected for dataset={dataset}")
        fold_dir = Path(out_root) / "folds"
        write_jsonl_atomic(fold_dir / f"{dataset}.jsonl", fold_rows)
        write_json_atomic(fold_dir / f"{dataset}.manifest.json", manifest)
        summary[dataset] = manifest
    return summary


def fit_risk_policies(
    oof_records: Sequence[Mapping[str, object]],
    out_dir: Path,
    *,
    seed: int = 20260718,
    steps: int = 200,
) -> dict:
    folds = sorted({int(record["fold"]) for record in oof_records})
    if folds != [0, 1, 2]:
        raise ValueError(f"risk policies require folds [0, 1, 2], got {folds}")
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = {"folds": {}}
    for held_fold in folds:
        train_folds = set(folds) - {held_fold}
        model, manifest = fit_controller(
            oof_records,
            train_folds=train_folds,
            held_fold=held_fold,
            seed=int(seed) + held_fold,
            steps=int(steps),
        )
        dev = [dict(record) for record in oof_records if int(record["fold"]) == held_fold]
        probabilities = predict_probabilities(model, dev)
        for record, probability in zip(dev, probabilities):
            record.update(probability)
        policy = select_policy(dev)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "feature_dim": len(RISK_FEATURE_KEYS),
                "manifest": manifest,
            },
            output / f"fold{held_fold}.pt",
        )
        write_json_atomic(output / f"fold{held_fold}.manifest.json", manifest)
        write_json_atomic(output / f"fold{held_fold}.policy.json", policy)
        summary["folds"][str(held_fold)] = {
            "manifest": manifest,
            "selected": policy["selected"],
        }
    write_json_atomic(output / "risk_summary.json", summary)
    return summary


def score_coherent_candidates(
    head: torch.nn.Module,
    *,
    query_qids: Sequence[object],
    query_image: torch.Tensor,
    query_question: torch.Tensor,
    query_hashes: Sequence[str],
    candidate_rows: Sequence[Mapping[str, object]],
    candidate_image: torch.Tensor,
    candidate_question: torch.Tensor,
    candidate_answer: torch.Tensor,
    candidate_hashes: Sequence[str],
    fold: int,
    device: torch.device,
    batch_size: int,
    pool_size: int = 5,
    answer_weight: float = 0.75,
    question_weight: float = 0.70,
) -> list[dict]:
    query_count = len(query_qids)
    candidate_count = len(candidate_rows)
    if query_image.shape[0] != query_count or query_question.shape[0] != query_count:
        raise ValueError("query tensor row mismatch")
    if len(query_hashes) != query_count:
        raise ValueError("query hash row mismatch")
    if any(tensor.shape[0] != candidate_count for tensor in (candidate_image, candidate_question, candidate_answer)):
        raise ValueError("candidate tensor row mismatch")
    if len(candidate_hashes) != candidate_count or candidate_count == 0:
        raise ValueError("candidate hash row mismatch")
    if not 0.0 <= answer_weight <= 1.0 or not 0.0 <= question_weight <= 1.0:
        raise ValueError("score weights must be in [0, 1]")
    candidate_image = F.normalize(candidate_image.float(), dim=-1).to(device)
    candidate_question = F.normalize(candidate_question.float(), dim=-1).to(device)
    candidate_answer = F.normalize(candidate_answer.float(), dim=-1).to(device)
    head = head.to(device).eval()
    output = []
    with torch.no_grad():
        for start in range(0, query_count, int(batch_size)):
            stop = min(start + int(batch_size), query_count)
            image = F.normalize(query_image[start:stop].float(), dim=-1).to(device)
            question = F.normalize(query_question[start:stop].float(), dim=-1).to(device)
            support_embedding = head(image, question)
            image_similarity = ((image @ candidate_image.T) + 1.0) / 2.0
            question_similarity = ((question @ candidate_question.T) + 1.0) / 2.0
            answer_support = ((support_embedding @ candidate_answer.T) + 1.0) / 2.0
            joint = image_similarity.clamp_min(1e-6).pow(1.0 - float(question_weight))
            joint = joint * question_similarity.clamp_min(1e-6).pow(float(question_weight))
            score = float(answer_weight) * answer_support + (1.0 - float(answer_weight)) * joint
            for local in range(stop - start):
                global_index = start + local
                blocked = torch.tensor(
                    [str(value) == str(query_hashes[global_index]) for value in candidate_hashes],
                    dtype=torch.bool,
                    device=device,
                )
                row_scores = score[local].masked_fill(blocked, -torch.inf)
                finite = torch.nonzero(torch.isfinite(row_scores), as_tuple=False).flatten()
                if not len(finite):
                    raise ValueError(f"no finite candidate for qid={query_qids[global_index]}")
                count = min(int(pool_size), len(finite))
                values, indices = torch.topk(row_scores, k=count)
                ranked = []
                for value, candidate_index in zip(values.tolist(), indices.tolist()):
                    candidate = dict(candidate_rows[int(candidate_index)])
                    candidate["support"] = float(value)
                    candidate["question_similarity"] = float(question_similarity[local, candidate_index])
                    candidate["image_similarity"] = float(image_similarity[local, candidate_index])
                    candidate["source_group"] = str(candidate_hashes[int(candidate_index)])
                    ranked.append(candidate)
                ranked_embeddings = candidate_answer.index_select(0, indices).cpu()
                selected, risk_features = select_coherent_evidence(ranked, ranked_embeddings)
                output.append(
                    build_evidence_row(
                        query_qids[global_index], selected, risk_features, fold=int(fold)
                    )
                )
    return output


def apply_risk_gate(
    evidence_rows: Sequence[Mapping[str, object]],
    probabilities: Sequence[Mapping[str, object]],
    policy: Mapping[str, object],
) -> list[dict]:
    if len(evidence_rows) != len(probabilities):
        raise ValueError("risk probability row mismatch")
    lambda_harm = float(policy["lambda_harm"])
    threshold = float(policy["threshold"])
    if not math.isfinite(lambda_harm) or not math.isfinite(threshold):
        raise ValueError("risk policy must be finite")
    output = []
    for source, probability in zip(evidence_rows, probabilities):
        row = deepcopy(dict(source))
        p_gain = float(probability["p_gain"])
        p_harm = float(probability["p_harm"])
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in (p_gain, p_harm)):
            raise ValueError("risk probabilities must be finite in [0, 1]")
        score = p_gain - lambda_harm * p_harm
        selected = score >= threshold
        if not selected:
            row["expert_applicable"] = False
            row["expert_top"] = []
        row["provenance"]["risk_gate"] = {
            "p_gain": p_gain,
            "p_harm": p_harm,
            "lambda_harm": lambda_harm,
            "threshold": threshold,
            "score": score,
            "selected": bool(selected),
        }
        validate_test_evidence_row(row)
        output.append(row)
    return output


def _load_legacy_module(legacy_code_root: Path):
    root = Path(legacy_code_root).resolve()
    expected = {name: root / f"{name}.py" for name in ("xalign_evidence", "xalign_run")}
    missing = [str(path) for path in expected.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing frozen XAlign-v2 dependency: {missing}")
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    for name, path in expected.items():
        loaded = sys.modules.get(name)
        if loaded is not None and Path(str(loaded.__file__)).resolve() != path.resolve():
            del sys.modules[name]
    module = importlib.import_module("xalign_run")
    if Path(str(module.__file__)).resolve() != expected["xalign_run"].resolve():
        raise ImportError("loaded XAlign-v2 module from an unexpected path")
    return module


def _torch_save_atomic(value: object, path: Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, target)


def _fold_context(
    clean_root: Path, out_root: Path, dataset: str, held_fold: int
) -> tuple[list[dict], list[dict], list[int], list[int], dict]:
    train_rows = read_jsonl(Path(clean_root) / "data" / dataset / "train_full.jsonl")
    fold_rows = read_jsonl(Path(out_root) / "folds" / f"{dataset}.jsonl")
    fit_indices, held_indices, partition = partition_fold_indices(
        train_rows, fold_rows, held_fold=int(held_fold)
    )
    fold_by_qid = {str(row["qid"]): row for row in fold_rows}
    ordered_fold_rows = [fold_by_qid[str(row["qid"])] for row in train_rows]
    return train_rows, ordered_fold_rows, fit_indices, held_indices, partition


def run_dev_head_stage(
    clean_root: Path,
    feature_root: Path,
    out_root: Path,
    dataset: str,
    fold: int,
    *,
    legacy_code_root: Path,
    device: torch.device,
    seed: int = 20260718,
    hidden_dim: int = 256,
    epochs: int = 6,
    train_batch_size: int = 256,
    learning_rate: float = 1e-3,
) -> dict:
    train_rows, _, features = load_feature_bundle(clean_root, feature_root, dataset)
    context_rows, fold_rows, fit_indices, _, partition = _fold_context(
        clean_root, out_root, dataset, fold
    )
    if [str(row["qid"]) for row in context_rows] != [str(row["qid"]) for row in train_rows]:
        raise ValueError("fold context and feature training order differ")
    legacy = _load_legacy_module(legacy_code_root)
    stage_seed = int(seed) + int(fold)
    head, losses = legacy.train_head(
        features,
        train_rows,
        fit_indices,
        device=torch.device(device),
        seed=stage_seed,
        hidden_dim=int(hidden_dim),
        epochs=int(epochs),
        batch_size=int(train_batch_size),
        learning_rate=float(learning_rate),
    )
    checkpoint_path = Path(out_root) / "checkpoints" / dataset / f"fold{fold}.pt"
    legacy_files = [Path(legacy_code_root) / "xalign_evidence.py", Path(legacy_code_root) / "xalign_run.py"]
    checkpoint = {
        "state_dict": head.cpu().state_dict(),
        "embedding_dim": int(features["train_image"].shape[-1]),
        "hidden_dim": int(hidden_dim),
        "dataset": str(dataset),
        "fold": int(fold),
        "seed": stage_seed,
        "losses": [float(value) for value in losses],
        "fit_qid_sha256": partition["fit_qid_sha256"],
        "fit_image_sha256": sorted(
            {str(fold_rows[index]["image_sha256"]) for index in fit_indices}
        ),
        "legacy_source_sha256": {path.name: sha256_file(path) for path in legacy_files},
    }
    _torch_save_atomic(checkpoint, checkpoint_path)
    manifest = {
        "stage": "dev-head",
        "dataset": str(dataset),
        "fold": int(fold),
        "partition": partition,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "losses": checkpoint["losses"],
        "test_labels_used": False,
    }
    write_json_atomic(checkpoint_path.with_suffix(".manifest.json"), manifest)
    return manifest


def _load_alignment_head(checkpoint_path: Path, legacy_code_root: Path, device: torch.device):
    legacy = _load_legacy_module(legacy_code_root)
    checkpoint = torch_load_compatible(checkpoint_path, map_location="cpu")
    head = legacy.AlignmentHead(checkpoint["embedding_dim"], checkpoint["hidden_dim"])
    head.load_state_dict(checkpoint["state_dict"])
    return head.to(device).eval(), checkpoint


def run_dev_evidence_stage(
    clean_root: Path,
    feature_root: Path,
    out_root: Path,
    dataset: str,
    fold: int,
    *,
    legacy_code_root: Path,
    device: torch.device,
    score_batch_size: int = 96,
) -> dict:
    train_rows, _, features = load_feature_bundle(clean_root, feature_root, dataset)
    _, fold_rows, fit_indices, held_indices, partition = _fold_context(
        clean_root, out_root, dataset, fold
    )
    checkpoint_path = Path(out_root) / "checkpoints" / dataset / f"fold{fold}.pt"
    head, checkpoint = _load_alignment_head(checkpoint_path, legacy_code_root, device)
    if checkpoint["fit_qid_sha256"] != partition["fit_qid_sha256"]:
        raise ValueError("checkpoint was not trained on the registered fit partition")
    fit_rows = [train_rows[index] for index in fit_indices]
    held_rows = [train_rows[index] for index in held_indices]
    fit_hashes = [str(fold_rows[index]["image_sha256"]) for index in fit_indices]
    held_hashes = [str(fold_rows[index]["image_sha256"]) for index in held_indices]
    if set(fit_hashes) & set(held_hashes):
        raise ValueError("OOF evidence contains an image-content overlap")
    evidence = score_coherent_candidates(
        head,
        query_qids=[row["qid"] for row in held_rows],
        query_image=features["train_image"].index_select(0, torch.tensor(held_indices)),
        query_question=features["train_question"].index_select(0, torch.tensor(held_indices)),
        query_hashes=held_hashes,
        candidate_rows=fit_rows,
        candidate_image=features["train_image"].index_select(0, torch.tensor(fit_indices)),
        candidate_question=features["train_question"].index_select(0, torch.tensor(fit_indices)),
        candidate_answer=features["train_answer"].index_select(0, torch.tensor(fit_indices)),
        candidate_hashes=fit_hashes,
        fold=int(fold),
        device=torch.device(device),
        batch_size=int(score_batch_size),
    )
    evidence_path = Path(out_root) / "oof_evidence" / dataset / f"fold{fold}.jsonl"
    inputs_path = Path(out_root) / "oof_inputs" / dataset / f"fold{fold}.jsonl"
    inputs = [
        {"qid": str(row["qid"]), "image": str(row["image"]), "question": str(row["question"])}
        for row in held_rows
    ]
    write_jsonl_atomic(evidence_path, evidence)
    write_jsonl_atomic(inputs_path, inputs)
    manifest = {
        "stage": "dev-evidence",
        "dataset": str(dataset),
        "fold": int(fold),
        "rows": len(evidence),
        "applicable": sum(bool(row["expert_applicable"]) for row in evidence),
        "fit_dev_shared_image_hashes": 0,
        "input_sha256": sha256_file(inputs_path),
        "evidence_sha256": sha256_file(evidence_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "test_labels_used": False,
    }
    write_json_atomic(evidence_path.with_suffix(".manifest.json"), manifest)
    return manifest


def _prediction_map(path: Path) -> dict[str, str]:
    rows = read_jsonl(path)
    output = {str(row["qid"]): str(row["pred"]) for row in rows}
    if len(output) != len(rows):
        raise ValueError(f"duplicate prediction qids: {path}")
    return output


def run_oof_merge_stage(clean_root: Path, out_root: Path, dataset: str) -> list[dict]:
    train_rows, _, _, _, _ = _fold_context(clean_root, out_root, dataset, 0)
    fold_rows = read_jsonl(Path(out_root) / "folds" / f"{dataset}.jsonl")
    fold_by_qid = {str(row["qid"]): int(row["fold"]) for row in fold_rows}
    plain_all = _prediction_map(
        Path(clean_root) / "predictions" / "development" / dataset / "base_train.jsonl"
    )
    if set(plain_all) != {str(row["qid"]) for row in train_rows}:
        raise ValueError("plain OOF prediction qids do not match official train rows")
    merged_by_qid = {}
    for fold in range(3):
        held_rows = [row for row in train_rows if fold_by_qid[str(row["qid"])] == fold]
        qids = {str(row["qid"]) for row in held_rows}
        evidence_rows = read_jsonl(Path(out_root) / "oof_evidence" / dataset / f"fold{fold}.jsonl")
        evidence = {str(row["qid"]): row for row in evidence_rows}
        injected = _prediction_map(
            Path(out_root) / "oof_predictions" / dataset / f"fold{fold}.jsonl"
        )
        plain = {qid: plain_all[qid] for qid in qids}
        fold_records = merge_oof_records(
            held_rows, evidence, plain, injected, fold=fold
        )
        for record in fold_records:
            qid = str(record["qid"])
            if qid in merged_by_qid:
                raise ValueError(f"duplicate merged OOF qid: {qid}")
            merged_by_qid[qid] = record
    expected = [str(row["qid"]) for row in train_rows]
    if set(merged_by_qid) != set(expected):
        raise ValueError("merged OOF records do not cover official train")
    records = [merged_by_qid[qid] for qid in expected]
    path = Path(out_root) / "oof_records" / f"{dataset}.jsonl"
    write_jsonl_atomic(path, records)
    write_json_atomic(
        path.with_suffix(".manifest.json"),
        {
            "stage": "oof-merge",
            "dataset": str(dataset),
            "rows": len(records),
            "fold_counts": {
                str(fold): sum(int(row["fold"]) == fold for row in records) for fold in range(3)
            },
            "oof_sha256": sha256_file(path),
            "test_labels_used": False,
        },
    )
    return records


def _load_risk_controller(path: Path) -> RiskController:
    checkpoint = torch_load_compatible(path, map_location="cpu")
    model = RiskController(int(checkpoint["feature_dim"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def run_test_evidence_stage(
    clean_root: Path,
    feature_root: Path,
    out_root: Path,
    dataset: str,
    fold: int,
    *,
    legacy_code_root: Path,
    device: torch.device,
    score_batch_size: int = 96,
) -> dict:
    train_rows, test_rows, features = load_feature_bundle(clean_root, feature_root, dataset)
    _, fold_rows, fit_indices, _, partition = _fold_context(clean_root, out_root, dataset, fold)
    checkpoint_path = Path(out_root) / "checkpoints" / dataset / f"fold{fold}.pt"
    head, checkpoint = _load_alignment_head(checkpoint_path, legacy_code_root, device)
    if checkpoint["fit_qid_sha256"] != partition["fit_qid_sha256"]:
        raise ValueError("test head does not match registered fit partition")
    fit_rows = [train_rows[index] for index in fit_indices]
    fit_hashes = [str(fold_rows[index]["image_sha256"]) for index in fit_indices]
    test_hashes = [image_sha256(str(row["image"])) for row in test_rows]
    always = score_coherent_candidates(
        head,
        query_qids=[row["qid"] for row in test_rows],
        query_image=features["test_image"],
        query_question=features["test_question"],
        query_hashes=test_hashes,
        candidate_rows=fit_rows,
        candidate_image=features["train_image"].index_select(0, torch.tensor(fit_indices)),
        candidate_question=features["train_question"].index_select(0, torch.tensor(fit_indices)),
        candidate_answer=features["train_answer"].index_select(0, torch.tensor(fit_indices)),
        candidate_hashes=fit_hashes,
        fold=int(fold),
        device=torch.device(device),
        batch_size=int(score_batch_size),
    )
    risk_root = Path(out_root) / "risk" / dataset
    controller = _load_risk_controller(risk_root / f"fold{fold}.pt")
    risk_records = [
        {"features": dict(row["provenance"]["risk_features"])} for row in always
    ]
    probabilities = predict_probabilities(controller, risk_records)
    policy_doc = json.loads((risk_root / f"fold{fold}.policy.json").read_text(encoding="utf-8"))
    gated = apply_risk_gate(always, probabilities, policy_doc["selected"])
    path = Path(out_root) / "test_evidence" / dataset / f"fold{fold}.jsonl"
    write_jsonl_atomic(path, gated)
    manifest = {
        "stage": "test-evidence",
        "dataset": str(dataset),
        "fold": int(fold),
        "rows": len(gated),
        "applicable": sum(bool(row["expert_applicable"]) for row in gated),
        "qid_sha256": sha256_strings([row["qid"] for row in gated]),
        "evidence_sha256": sha256_file(path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "risk_checkpoint_sha256": sha256_file(risk_root / f"fold{fold}.pt"),
        "test_answer_accessed": False,
        "final_answer_component": "frozen_qwen_single_forward",
    }
    write_json_atomic(path.with_suffix(".manifest.json"), manifest)
    return manifest


def run_audit_stage(clean_root: Path, out_root: Path, *, datasets: Sequence[str]) -> dict:
    report = {"status": "PASS", "datasets": {}, "private_scoring_opened": False}
    for dataset in datasets:
        train_rows = read_jsonl(Path(clean_root) / "data" / dataset / "train_full.jsonl")
        test_rows = read_jsonl(Path(clean_root) / "data" / dataset / "test_inputs.jsonl")
        fold_manifest = json.loads(
            (Path(out_root) / "folds" / f"{dataset}.manifest.json").read_text(encoding="utf-8")
        )
        if any(value["fit_dev_shared_image_hashes"] for value in fold_manifest["folds"].values()):
            raise ValueError(f"fold overlap audit failed: {dataset}")
        oof_path = Path(out_root) / "oof_records" / f"{dataset}.jsonl"
        oof_rows = read_jsonl(oof_path)
        if len(oof_rows) != len(train_rows):
            raise ValueError(f"OOF row audit failed: {dataset}")
        test_qids = {str(row["qid"]) for row in test_rows}
        applicable = []
        for fold in range(3):
            evidence_path = Path(out_root) / "test_evidence" / dataset / f"fold{fold}.jsonl"
            evidence = read_jsonl(evidence_path)
            if {str(row["qid"]) for row in evidence} != test_qids:
                raise ValueError(f"test evidence qid audit failed: {dataset} fold={fold}")
            for row in evidence:
                validate_test_evidence_row(row)
            serialized = json.dumps(evidence, ensure_ascii=False)
            if "scoring_private" in serialized:
                raise ValueError("private scoring path leaked into test evidence")
            applicable.append(sum(bool(row["expert_applicable"]) for row in evidence))
            for suffix in ("pt", "policy.json", "manifest.json"):
                if not (Path(out_root) / "risk" / dataset / f"fold{fold}.{suffix}").is_file():
                    raise FileNotFoundError(f"missing risk artifact: {dataset} fold={fold} {suffix}")
        report["datasets"][dataset] = {
            "train_rows": len(train_rows),
            "test_rows": len(test_rows),
            "oof_rows": len(oof_rows),
            "test_evidence_folds": 3,
            "applicable_by_fold": applicable,
            "fit_dev_shared_image_hashes": 0,
        }
    write_json_atomic(Path(out_root) / "audit" / "pre_generation_audit.json", report)
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=(
            "folds",
            "dev-head",
            "dev-evidence",
            "oof-merge",
            "risk-fit",
            "test-evidence",
            "audit",
        ),
    )
    parser.add_argument(
        "--clean-root", type=Path, default=Path("/home/ubuntu/remedi_vqa/std_runs_clean_20260718")
    )
    parser.add_argument(
        "--feature-root", type=Path, default=Path("/home/ubuntu/remedi_vqa/std_runs_xalign/features")
    )
    parser.add_argument(
        "--out-root", type=Path, default=Path("/home/ubuntu/remedi_vqa/std_runs_xalign_v3_20260718")
    )
    parser.add_argument(
        "--legacy-code-root", type=Path, default=Path("/home/ubuntu/remedi_vqa")
    )
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--ds", choices=DATASETS)
    parser.add_argument("--fold", type=int, choices=range(3))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--score-batch-size", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--risk-steps", type=int, default=200)
    args = parser.parse_args(argv)
    if args.stage in FOLD_STAGES and (args.ds is None or args.fold is None):
        parser.error(f"--ds and --fold are required for --stage {args.stage}")
    if args.stage in {"oof-merge", "risk-fit"} and args.ds is None:
        parser.error(f"--ds is required for --stage {args.stage}")
    args.device = torch.device(args.device)
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    args.out_root.mkdir(parents=True, exist_ok=True)
    if args.stage == "folds":
        result = prepare_group_folds(
            args.clean_root, args.out_root, datasets=args.datasets, seed=args.seed
        )
    elif args.stage == "dev-head":
        result = run_dev_head_stage(
            args.clean_root,
            args.feature_root,
            args.out_root,
            args.ds,
            args.fold,
            legacy_code_root=args.legacy_code_root,
            device=args.device,
            seed=args.seed,
            hidden_dim=args.hidden_dim,
            epochs=args.epochs,
            train_batch_size=args.train_batch_size,
            learning_rate=args.learning_rate,
        )
    elif args.stage == "dev-evidence":
        result = run_dev_evidence_stage(
            args.clean_root,
            args.feature_root,
            args.out_root,
            args.ds,
            args.fold,
            legacy_code_root=args.legacy_code_root,
            device=args.device,
            score_batch_size=args.score_batch_size,
        )
    elif args.stage == "oof-merge":
        result = {"dataset": args.ds, "rows": len(run_oof_merge_stage(args.clean_root, args.out_root, args.ds))}
    elif args.stage == "risk-fit":
        records = read_jsonl(args.out_root / "oof_records" / f"{args.ds}.jsonl")
        result = fit_risk_policies(
            records,
            args.out_root / "risk" / args.ds,
            seed=args.seed,
            steps=args.risk_steps,
        )
    elif args.stage == "test-evidence":
        result = run_test_evidence_stage(
            args.clean_root,
            args.feature_root,
            args.out_root,
            args.ds,
            args.fold,
            legacy_code_root=args.legacy_code_root,
            device=args.device,
            score_batch_size=args.score_batch_size,
        )
    else:
        result = run_audit_stage(args.clean_root, args.out_root, datasets=args.datasets)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
