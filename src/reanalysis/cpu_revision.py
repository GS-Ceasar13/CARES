#!/usr/bin/env python3
"""Isolated OPEN-only CARES revision: freeze first, review, then CPU scoring.

No historical output is written. ``freeze`` performs integrity checks only.
The ``score`` subcommand requires an independent review receipt bound to this
file and the exact FREEZE.json. Source files are rehashed before scoring.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
import sys
import tarfile
import uuid

import numpy as np

HERE = Path(__file__).resolve().parent
CANONICAL_SCORER = HERE.parent / "jbhi_xalign_confirm_20260719/analysis/xalign_metrics.py"
_spec = importlib.util.spec_from_file_location("revision_canonical_metrics", CANONICAL_SCORER)
_canonical = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_canonical)
normalize_answer = _canonical.normalize_answer
open_recall = _canonical.open_recall

DATASETS = {"vqarad": (451, 200), "slake": (1061, 645), "pathvqa": (6719, 3357)}
PUBLISHED_SYSTEMS = (
    "Base", "Blind", "Naive-K3", "CRAG", "GSCo-RAD", "MMed-RAG", "MOTOR",
    "RULE", "FactMM-RAG-adapted", "MIRA-adapted", "CARES",
)
CONTROLS = ("Always-Inject", "Selected-set-Top1", "CARES-gated-selected-set-Top1")
FOLDED = {"CRAG", "MMed-RAG", "CARES"}
EVIDENCE_STEMS = {"Naive-K3": "naive_k3", "CRAG": "crag", "GSCo-RAD": "gsco_rad", "MMed-RAG": "mmedrag", "MOTOR": "motor", "RULE": "rule"}
ADAPTED = {"FactMM-RAG-adapted": "factmm_rag_adapted", "MIRA-adapted": "mira_adapted"}
ENDPOINTS = ("open_em", "open_recall", "wrong_flip", "correction", "net", "coverage")
TRANSITIONS = ("00", "01", "10", "11")
FEATURE_KEYS = ("top_support", "score_margin", "support_mean", "support_std", "question_top", "question_mean", "image_top", "image_mean", "answer_pair_mean", "answer_pair_min", "cluster_share", "contradiction", "unique_answer_ratio", "evidence_count")
SHA_RE = re.compile(r"[0-9a-f]{64}")
SEED = 20261103


def canonical_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf8")


def object_sha(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_entry(path, role):
    path = Path(path).resolve()
    return {"path": str(path), "role": role, "sha256": sha256_file(path), "bytes": path.stat().st_size}


def unique_map(rows, label):
    result = {}
    for row in rows:
        if not isinstance(row, dict) or type(row.get("qid")) is not str or not row["qid"]:
            raise ValueError(f"invalid qid in {label}")
        qid = row["qid"]
        if qid in result:
            raise ValueError(f"duplicate qid {qid!r} in {label}")
        result[qid] = row
    if not result:
        raise ValueError(f"empty input: {label}")
    return result


def read_jsonl(path):
    path = Path(path)
    with path.open(encoding="utf8") as handle:
        return unique_map((json.loads(line) for line in handle if line.strip()), str(path))


def require_qids(actual, expected, label):
    if set(actual) != set(expected):
        raise ValueError(f"QID membership mismatch: {label}; missing={len(set(expected)-set(actual))}, extra={len(set(actual)-set(expected))}")


def prediction_map(rows, expected):
    require_qids(rows, expected, "predictions")
    if any(type(row.get("pred")) is not str for row in rows.values()):
        raise ValueError("prediction must be a string")
    return {qid: row["pred"] for qid, row in rows.items()}


def validate_gate_fallback(base, predictions, gates, kind):
    require_qids(predictions, base, "prediction fallback")
    require_qids(gates, base, "gate fallback")
    if kind == "image_ablation":
        if any(g is not None for g in gates.values()):
            raise ValueError("image-ablation injection gates must be null")
        return
    for qid in base:
        if type(gates[qid]) is not bool:
            raise ValueError(f"gate must be boolean: {qid}")
        if kind == "reference" and gates[qid]:
            raise ValueError("Base reference cannot be an injection")
        if not gates[qid] and predictions[qid] != base[qid]:
            raise ValueError(f"raw Base fallback violated: {qid}")


def validate_routes(rows, system):
    keys = {"qid", "route", "prompt_sha256"} | ({"config"} if system == "Always-Inject" else set())
    allowed = {"ablation_generated", "v3_cache_equivalent"} if system == "Always-Inject" else {"v3_cache", "v5_generated"}
    for qid, row in rows.items():
        if set(row) != keys or not SHA_RE.fullmatch(str(row.get("prompt_sha256", ""))):
            raise ValueError(f"prompt route schema/hash invalid: {qid}")
        if row["route"] not in allowed or (system == "Always-Inject" and row["config"] != "always_inject"):
            raise ValueError(f"unexpected prompt route/config: {qid}")


def validate_cares_evidence(rows, head):
    for qid, row in rows.items():
        gate = row.get("expert_applicable")
        provenance = row.get("provenance", {})
        policy = provenance.get("risk_gate", {})
        if type(gate) is not bool or type(provenance.get("fold")) is not int or provenance["fold"] != int(head) or type(policy.get("selected")) is not bool or policy["selected"] != gate:
            raise ValueError(f"CARES head/gate provenance mismatch: {qid}")
        features = provenance.get("risk_features", {})
        if set(features) != set(FEATURE_KEYS) or any(type(v) not in {int, float} or not math.isfinite(v) for v in features.values()):
            raise ValueError(f"CARES risk feature schema invalid: {qid}")
        if provenance.get("selector_version") != "xalign_v3":
            raise ValueError(f"unexpected CARES selector version: {qid}")
        for key in ("p_gain", "p_harm", "score", "lambda_harm", "threshold"):
            if type(policy.get(key)) not in {int, float} or not math.isfinite(policy[key]):
                raise ValueError(f"invalid CARES gate score: {qid}")
        if not math.isclose(policy["score"], policy["p_gain"] - policy["lambda_harm"] * policy["p_harm"], abs_tol=1e-6) or gate != (policy["score"] >= policy["threshold"]):
            raise ValueError(f"CARES gate score/threshold mismatch: {qid}")
        sources = provenance.get("sources", [])
        if not isinstance(sources, list) or not 1 <= len(sources) <= 3:
            raise ValueError(f"invalid selected source list: {qid}")
        for source in sources:
            if not SHA_RE.fullmatch(str(source.get("source_group", ""))) or type(source.get("support")) not in {int, float} or not math.isfinite(source["support"]):
                raise ValueError(f"invalid selected source group/support: {qid}")
        if not isinstance(row.get("expert_top"), list) or any(type(t) is not str for t in row["expert_top"]) or (not gate and row["expert_top"]):
            raise ValueError(f"invalid evidence display: {qid}")


def selected_copy(evidence, training, base, *, use_gate):
    """Copy first actually selected exemplar, not discarded retrieval top-1."""
    require_qids(evidence, base, "selected-source evidence")
    predictions, gates, sources = {}, {}, {}
    for qid, row in evidence.items():
        if type(row.get("expert_applicable")) is not bool:
            raise ValueError("copy source gate must be boolean")
        selected = row.get("provenance", {}).get("sources", [])
        if not selected:
            raise ValueError(f"training source unavailable: {qid}")
        source_ids = [s.get("source_qid") for s in selected]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError(f"duplicate training sources: {qid}")
        refs = []
        for source_id in source_ids:
            if not isinstance(source_id, str) or not source_id.startswith("train_") or source_id not in training:
                raise ValueError(f"unresolved training source: {qid}/{source_id}")
            candidate = training[source_id]
            if type(candidate.get("answer")) is not str or type(candidate.get("question")) is not str:
                raise ValueError(f"malformed training source: {source_id}")
            refs.append(f"a similar case: {candidate['question']} -> {candidate['answer']}")
        if row["expert_applicable"] and row.get("expert_top") != refs:
            raise ValueError(f"training-source/display reference identity mismatch: {qid}")
        gates[qid] = row["expert_applicable"] if use_gate else True
        sources[qid] = source_ids[0]
        predictions[qid] = training[source_ids[0]]["answer"] if gates[qid] else base[qid]
    validate_gate_fallback(base, predictions, gates, "copy")
    return predictions, gates, sources


def adapter_gates(inputs, predictions, expected):
    require_qids(inputs, expected, "adapted inputs")
    require_qids(predictions, expected, "adapted predictions")
    gates = {}
    for qid, row in inputs.items():
        core = dict(row)
        registered = core.pop("input_sha256", None)
        if registered != object_sha(core):
            raise ValueError(f"adapted input hash mismatch: {qid}")
        if predictions[qid].get("input_sha256") != registered:
            raise ValueError(f"prediction input hash mismatch: {qid}")
        if row.get("test_labels_accessed") is not False:
            raise ValueError(f"adapted input is not label-blind: {qid}")
        references = row.get("references")
        if not isinstance(references, list) or any(type(ref) is not str for ref in references):
            raise ValueError(f"invalid adapted references: {qid}")
        gates[qid] = bool(references)
    return gates


def image_member(dataset, image_path):
    marker = "/imgs/"
    if marker not in image_path:
        raise ValueError(f"unrecognized image source alias: {image_path}")
    suffix = image_path.split(marker, 1)[1]
    parts = PurePosixPath(suffix).parts
    if not parts or ".." in parts or PurePosixPath(suffix).is_absolute():
        raise ValueError("unsafe image archive member")
    return f"{dataset}/{suffix}"


def verify_archive_images(archive, queries):
    required = defaultdict(list)
    for dataset, rows in queries.items():
        for qid, row in rows.items():
            if not SHA_RE.fullmatch(str(row.get("image_sha256", ""))):
                raise ValueError("missing actual image content hash")
            required[image_member(dataset, row["image"])].append((dataset, qid, row["image_sha256"]))
    seen, matched = set(), 0
    with tarfile.open(archive, "r|*") as stream:
        for member in stream:
            if member.name not in required:
                continue
            if member.name in seen or not member.isfile():
                raise ValueError(f"duplicate/nonregular image archive member: {member.name}")
            data = stream.extractfile(member)
            digest = hashlib.sha256()
            for chunk in iter(lambda: data.read(1024 * 1024), b""):
                digest.update(chunk)
            observed = digest.hexdigest()
            for _, qid, expected in required[member.name]:
                if observed != expected:
                    raise ValueError(f"actual image content hash mismatch: {qid}")
                matched += 1
            seen.add(member.name)
    if seen != set(required):
        raise ValueError(f"missing image archive members: {len(set(required)-seen)}")
    return {"matched_qids": matched, "matched_members": len(seen), "content_clusters": {d: len({r["image_sha256"] for r in rows.values()}) for d, rows in queries.items()}}


def reporting_folds(images, *, seed=SEED, n_folds=3):
    groups = defaultdict(list)
    for qid, content_hash in images.items():
        groups[content_hash].append(qid)
    order = sorted(groups, key=lambda h: hashlib.sha256(f"{seed}|{h}".encode()).hexdigest())
    sizes = [0] * n_folds
    output = {}
    for group in order:
        fold = min(range(n_folds), key=lambda f: (sizes[f], f))
        for qid in groups[group]:
            output[qid] = fold
        sizes[fold] += len(groups[group])
    return output


def summarize_qids(qids, *, n_prediction, kind):
    if not qids:
        raise ValueError("no OPEN QIDs")
    rows = list(qids.values())
    summary = {key: None if any(r[key] is None for r in rows) else statistics.fmean(r[key] for r in rows) for key in ENDPOINTS}
    n = len(rows)
    summary.update(n_unique_qid=n, n_images=len({r["image_sha256"] for r in rows}), n_prediction=n_prediction, base_em=statistics.fmean(r["base_em"] for r in rows), kind=kind)
    summary["transitions"] = {s: math.fsum(r[f"t{s}"] for r in rows) for s in TRANSITIONS}
    mass = None if summary["coverage"] is None else math.fsum(r["coverage"] for r in rows)
    summary["conditional_wrong_flip"] = math.fsum(r["wrong_flip"] for r in rows) / mass if mass else None
    summary["conditional_correction"] = math.fsum(r["correction"] for r in rows) / mass if mass else None
    if not math.isclose(sum(summary["transitions"].values()), n, abs_tol=1e-9):
        raise ValueError("four transitions do not partition OPEN QIDs")
    if summary["wrong_flip"] > summary["base_em"] + 1e-12 or summary["correction"] > 1 - summary["base_em"] + 1e-12:
        raise ValueError("transition bound violated")
    if not math.isclose(summary["net"], summary["open_em"] - summary["base_em"], abs_tol=1e-12):
        raise ValueError("Net != method EM - Base EM")
    return summary


def score_system(gold, base, predictions, gates, images, kind):
    require_qids(base, gold, "Base")
    require_qids(images, gold, "image identities")
    require_qids(gates, predictions, "head indices")
    if not predictions:
        raise ValueError("missing model heads")
    for head in predictions:
        validate_gate_fallback(base, predictions[head], gates[head], kind)
    if any(row.get("atype") not in {"OPEN", "CLOSED"} for row in gold.values()):
        raise ValueError("unsupported answer type")
    raw, qids = [], {}
    for qid in sorted(gold):
        if gold[qid]["atype"] != "OPEN":
            continue
        answer = gold[qid]["answer"]
        e0 = float(normalize_answer(base[qid]) == normalize_answer(answer))
        per_head = []
        for head in sorted(predictions):
            prediction, gate = predictions[head][qid], gates[head][qid]
            e1 = float(normalize_answer(prediction) == normalize_answer(answer))
            row = {"qid": qid, "head": head, "image_sha256": images[qid], "answer": answer, "base_pred": base[qid], "pred": prediction, "gate": gate, "base_em": e0, "open_em": e1, "open_recall": open_recall(prediction, answer), "wrong_flip": e0 * (1 - e1), "correction": (1 - e0) * e1, "net": e1 - e0, "coverage": None if gate is None else float(gate)}
            row.update({f"t{s}": float(s == f"{int(e0)}{int(e1)}") for s in TRANSITIONS})
            raw.append(row)
            per_head.append(row)
        averaged = {"qid": qid, "image_sha256": images[qid], "n_heads": len(per_head)}
        for key in (*ENDPOINTS, "base_em", *(f"t{s}" for s in TRANSITIONS)):
            averaged[key] = None if per_head[0][key] is None else statistics.fmean(r[key] for r in per_head)
        qids[qid] = averaged
    return raw, qids, summarize_qids(qids, n_prediction=len(raw), kind=kind)


def cluster_inference(deltas, cluster_ids, *, replicates=20000, seed=SEED):
    """Paired QID-weighted cluster bootstrap and cluster sign-flip test.

    Each matrix column is a prespecified contrast/endpoint. The same bootstrap
    draws are used across every column. CIs are marginal, not Holm-adjusted.
    """
    values = np.asarray(deltas, dtype=np.float64)
    if values.ndim != 2 or len(values) != len(cluster_ids) or not len(values) or not values.shape[1]:
        raise ValueError("invalid paired contrast matrix")
    if not np.isfinite(values).all() or replicates < 1:
        raise ValueError("nonfinite contrast or invalid replicates")
    labels = sorted(set(cluster_ids))
    if len(labels) < 2:
        raise ValueError("image-cluster inference requires at least two images")
    index = {label: i for i, label in enumerate(labels)}
    sums = np.zeros((len(labels), values.shape[1]))
    sizes = np.zeros(len(labels))
    for row, label in zip(values, cluster_ids):
        sums[index[label]] += row
        sizes[index[label]] += 1
    observed = values.mean(axis=0)
    rng = np.random.default_rng(seed)
    draws = np.empty((replicates, values.shape[1]))
    probabilities = np.full(len(labels), 1 / len(labels))
    for start in range(0, replicates, 256):
        stop = min(start + 256, replicates)
        counts = rng.multinomial(len(labels), probabilities, size=stop-start)
        draws[start:stop] = (counts @ sums) / (counts @ sizes)[:, None]
    limits = np.quantile(draws, [.025, .975], axis=0)
    if len(labels) <= 15:
        signs = np.asarray(list(itertools.product((-1., 1.), repeat=len(labels))))
        null = (signs @ sums) / len(values)
        p = (np.abs(null) >= np.abs(observed)[None, :] - 1e-12).mean(axis=0)
        test = "exact paired image-cluster sign flip"
    else:
        counts = np.zeros(values.shape[1], dtype=np.int64)
        rng = np.random.default_rng(seed + 1)
        for start in range(0, replicates, 256):
            batch = min(256, replicates-start)
            signs = 2 * rng.integers(0, 2, size=(batch, len(labels))) - 1
            null = (signs @ sums) / len(values)
            counts += (np.abs(null) >= np.abs(observed)[None, :] - 1e-12).sum(axis=0)
        p = (counts + 1) / (replicates + 1)
        test = "Monte Carlo paired image-cluster sign flip; plus-one correction"
    return [{"estimate": float(observed[j]), "ci95": [float(limits[0, j]), float(limits[1, j])], "p_value": float(p[j]), "n_qids": len(values), "n_clusters": len(labels), "bootstrap_replicates": replicates, "test": test, "ci_semantics": "marginal paired image-cluster percentile CI; not multiplicity adjusted", "null_assumption": "paired system-label exchangeability at image-cluster level"} for j in range(values.shape[1])]


def holm(p_values):
    if any(not 0 <= p <= 1 for p in p_values.values()):
        raise ValueError("invalid p-value")
    result, running = {}, 0.
    ordered = sorted(p_values, key=lambda k: (p_values[k], k))
    for i, key in enumerate(ordered):
        running = max(running, min(1., (len(ordered)-i)*p_values[key]))
        result[key] = running
    return result


def conditional_cluster_intervals(rows, *, replicates=20000, seed=SEED):
    """Descriptive ratio-of-sums CIs; undefined draws are never zero-filled.

    QID rows have already been averaged across heads. Uniform image-cluster
    draws are identical to cluster_inference for the same cohort/seed.
    These nonlinear ratio endpoints have no comparative p-value here.
    """
    if not rows or replicates < 1:
        raise ValueError("invalid conditional bootstrap inputs")
    if any(r["coverage"] is None for r in rows):
        if not all(r["coverage"] is None for r in rows):
            raise ValueError("mixed conditional applicability")
        return {key: {"estimate": None, "ci95": None, "status": "not_applicable", "valid_replicates": 0, "zero_denominator_replicates": 0} for key in ("wrong_flip", "correction")}
    matrix = np.asarray([[r["wrong_flip"], r["correction"], r["coverage"]] for r in rows], dtype=float)
    if not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix[:, :2] > matrix[:, 2, None] + 1e-12).any():
        raise ValueError("conditional numerator/denominator invalid")
    mass = matrix[:, 2].sum()
    if mass == 0:
        return {key: {"estimate": None, "ci95": None, "status": "zero_coverage", "valid_replicates": 0, "zero_denominator_replicates": replicates} for key in ("wrong_flip", "correction")}
    labels = sorted({r["image_sha256"] for r in rows})
    index = {label: i for i, label in enumerate(labels)}
    sums = np.zeros((len(labels), 3))
    for row, vector in zip(rows, matrix):
        sums[index[row["image_sha256"]]] += vector
    rng = np.random.default_rng(seed)
    valid, excluded = [], 0
    for start in range(0, replicates, 256):
        counts = rng.multinomial(len(labels), np.full(len(labels), 1/len(labels)), size=min(256, replicates-start))
        totals = counts @ sums
        positive = totals[:, 2] > 0
        excluded += int((~positive).sum())
        valid.extend((totals[positive, :2] / totals[positive, 2, None]).tolist())
    valid_array = np.asarray(valid)
    result = {}
    for j, key in enumerate(("wrong_flip", "correction")):
        result[key] = {"estimate": float(matrix[:, j].sum()/mass), "ci95": np.quantile(valid_array[:, j], [.025, .975]).tolist() if valid else None, "status": "valid" if excluded == 0 else "conditional_on_positive_denominator_draws" if valid else "no_valid_bootstrap_draws", "valid_replicates": len(valid), "zero_denominator_replicates": excluded, "bootstrap_replicates": replicates, "n_clusters": len(labels), "ci_semantics": "descriptive ratio-of-sums image-cluster percentile CI; zero-denominator draws excluded and counted; outside comparative Holm family"}
    return result


def verify_frozen_sources(registry):
    for entry in registry["sources"]:
        path = Path(entry["path"])
        if not path.is_file() or path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"frozen source changed: {path}")


def write_json(path, document):
    with Path(path).open("x", encoding="utf8", newline="\n") as handle:
        json.dump(document, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def write_freeze(output, registry):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "FREEZE.json", registry)


def require_review(receipt, freeze_path):
    review = json.loads(Path(receipt).read_text(encoding="utf8"))
    if review.get("status") != "approved" or not str(review.get("reviewer", "")).strip() or review.get("runner_sha256") != sha256_file(__file__) or review.get("freeze_sha256") != sha256_file(freeze_path):
        raise ValueError("independent review receipt does not approve these exact runner/freeze hashes")
    return review


def prepare_workspace(workspace, *, verify_images=True):
    """Load exact immutable artifacts; perform no correctness calculation."""
    workspace = Path(workspace).resolve()
    root = workspace / "Med_DVI/jbhi_xalign_confirm_20260719"
    frozen = root / "frozen_inputs"
    plus = root / "additional_open_baselines_20260726"
    source_entries, loaded = {}, {}
    def load(path, role):
        path = Path(path)
        rows = read_jsonl(path)
        entry = source_entry(path, role)
        entry.update(rows=len(rows), qid_set_sha256=object_sha(sorted(rows)), ordered_qids_sha256=object_sha(list(rows)), schema_key_sets=sorted({tuple(sorted(row)) for row in rows.values()}))
        source_entries[str(path.resolve())] = entry
        return rows
    checksum_path = frozen / "SHA256SUMS.txt"
    expected_sha = {}
    for line in checksum_path.read_text(encoding="utf8").splitlines():
        if line.strip():
            digest, relative = line.split(None, 1)
            expected_sha[(frozen / relative.strip()).resolve()] = digest
    source_entries[str(checksum_path.resolve())] = source_entry(checksum_path, "historical_frozen_checksum_ledger")
    for code, role in ((Path(__file__), "revision_runner"), (CANONICAL_SCORER, "canonical_normalization_and_recall")):
        source_entries[str(code.resolve())] = source_entry(code, role)
    audit = {"datasets": {}, "blocked_controls": {"Original-retrieval-Top1": "Not present in selected-source cache. Requires separately frozen original retrieval ranking.", "Pre-coherence-reranked-Top1": "Selected sources omit discarded ranked candidates. No inference from display text."}, "scoring_performed": False}
    for dataset, (expected_rows, expected_open) in DATASETS.items():
        gold = load(frozen / "gold" / dataset / "gold.jsonl", f"{dataset}:gold")
        if len(gold) != expected_rows or sum(r.get("atype") == "OPEN" for r in gold.values()) != expected_open:
            raise ValueError(f"official population contract mismatch: {dataset}")
        for row in gold.values():
            if set(row) != {"qid", "answer", "atype"} or type(row["answer"]) is not str or row["atype"] not in {"OPEN", "CLOSED"}:
                raise ValueError("gold schema mismatch")
        qids = set(gold)
        metadata = load(root / "stress/source_inputs" / f"{dataset}.test_inputs.jsonl", f"{dataset}:query_metadata")
        query = load(plus / "query_inputs" / dataset / "fold0/inputs.jsonl", f"{dataset}:image_content_metadata")
        require_qids(metadata, qids, "query metadata")
        require_qids(query, qids, "image content metadata")
        for qid in qids:
            if set(metadata[qid]) != {"qid", "image", "question"} or query[qid].get("test_labels_accessed") is not False:
                raise ValueError("query metadata is not label blind")
            if any(query[qid].get(k) != metadata[qid][k] for k in ("qid", "image", "question")) or not SHA_RE.fullmatch(str(query[qid].get("image_sha256", ""))):
                raise ValueError(f"image/query metadata mismatch: {dataset}/{qid}")
        base_rows = load(frozen / "systems/Base" / dataset / "prediction.jsonl", f"{dataset}:Base:predictions")
        base = prediction_map(base_rows, qids)
        systems, evidence_heads, parity = {}, {}, []
        for system in PUBLISHED_SYSTEMS:
            heads = ("0", "1", "2") if system in FOLDED else ("single",)
            kind = "reference" if system == "Base" else "image_ablation" if system == "Blind" else "exemplar_injector"
            predictions, gates = {}, {}
            for head in heads:
                if system in ADAPTED:
                    stem = ADAPTED[system]
                    pred_rows = load(plus / "remote_results_r2/predictions" / stem / f"{dataset}.jsonl", f"{dataset}:{system}:predictions")
                    inp = load(plus / "remote_results_r2/frozen_inputs_r1" / stem / f"{dataset}.jsonl", f"{dataset}:{system}:inputs")
                    gates[head] = adapter_gates(inp, pred_rows, qids)
                    if any(inp[q]["image_sha256"] != query[q]["image_sha256"] or inp[q]["question"] != query[q]["question"] for q in qids):
                        raise ValueError("adapted baseline input/image mismatch")
                else:
                    source_system = "XAlign-v5" if system == "CARES" else system
                    filename = f"fold{head}.jsonl" if head != "single" else "prediction.jsonl"
                    pred_rows = load(frozen / "systems" / source_system / dataset / filename, f"{dataset}:{system}:{head}:predictions")
                    if system in {"Base", "Blind"}:
                        gates[head] = {qid: None if system == "Blind" else False for qid in qids}
                    else:
                        if system == "CARES":
                            ep = frozen / "v3_gate_evidence" / dataset / f"fold{head}.jsonl"
                        else:
                            name = EVIDENCE_STEMS[system] + (f"_fold{head}" if head != "single" else "")
                            ep = frozen / "remote_archives/controlled_evidence" / dataset / f"{name}.jsonl"
                        evidence = load(ep, f"{dataset}:{system}:{head}:gate")
                        require_qids(evidence, qids, "evidence")
                        gates[head] = {qid: row.get("expert_applicable") for qid, row in evidence.items()}
                        if system == "CARES":
                            validate_cares_evidence(evidence, head)
                            evidence_heads[head] = evidence
                predictions[head] = prediction_map(pred_rows, qids)
                validate_gate_fallback(base, predictions[head], gates[head], kind)
            systems[system] = {"kind": kind, "predictions": predictions, "gates": gates}
        train_root = root / "structural_selected_c1_posthoc_20260724/restore_staging/std_runs_clean_20260718/data"
        training = load(train_root / dataset / "train_full.jsonl", f"{dataset}:training_answer_bank")
        if any(not q.startswith("train_") for q in training):
            raise ValueError("nontraining QID in source-answer bank")
        for control in CONTROLS:
            kind = "exemplar_injector" if control == "Always-Inject" else "copy"
            predictions, gates, copied_sources = {}, {}, {}
            for head in ("0", "1", "2"):
                if control == "Always-Inject":
                    generated = root / "ablation/remote_output_20260720"
                    pp = generated / "always_inject" / dataset / f"fold{head}.jsonl"
                    rp = generated / "routes/always_inject" / dataset / f"fold{head}.jsonl"
                    marker_path = generated / "markers" / f"always_inject__{dataset}__fold{head}.done.json"
                    marker = json.loads(marker_path.read_text(encoding="utf8"))
                    source_entries[str(marker_path.resolve())] = source_entry(marker_path, f"{dataset}:always:{head}:completion_marker")
                    pred_rows = load(pp, f"{dataset}:always:{head}:predictions")
                    routes = load(rp, f"{dataset}:always:{head}:routes")
                    originals = load(frozen / "v5_routes" / dataset / f"fold{head}.jsonl", f"{dataset}:CARES:{head}:routes")
                    for rows in (routes, originals):
                        require_qids(rows, qids, "prompt routes")
                    validate_routes(routes, "Always-Inject")
                    validate_routes(originals, "CARES")
                    if marker.get("status") != "complete" or marker.get("rows") != expected_rows or marker.get("prediction_sha256") != source_entries[str(pp.resolve())]["sha256"] or marker.get("route_sha256") != source_entries[str(rp.resolve())]["sha256"]:
                        raise ValueError("always completion marker identity mismatch")
                    predictions[head] = prediction_map(pred_rows, qids)
                    gates[head] = {qid: True for qid in qids}
                    accepted = [q for q in qids if evidence_heads[head][q]["expert_applicable"]]
                    if any(originals[q].get("prompt_sha256") != routes[q].get("prompt_sha256") for q in accepted):
                        raise ValueError("CARES/always accepted prompt mismatch")
                    if any(systems["CARES"]["predictions"][head][q] != predictions[head][q] for q in accepted):
                        raise ValueError("CARES/always accepted prediction mismatch")
                    parity.append({"head": head, "accepted": len(accepted), "prompt_matches": len(accepted), "prediction_matches": len(accepted)})
                else:
                    predictions[head], gates[head], copied_sources[head] = selected_copy(evidence_heads[head], training, base, use_gate=control.startswith("CARES-gated"))
                validate_gate_fallback(base, predictions[head], gates[head], kind)
            systems[control] = {"kind": kind, "predictions": predictions, "gates": gates, "source_qids": copied_sources}
        images = {qid: query[qid]["image_sha256"] for qid in qids}
        open_images = {qid: images[qid] for qid in qids if gold[qid]["atype"] == "OPEN"}
        loaded[dataset] = {"gold": gold, "base": base, "query": query, "images": images, "systems": systems, "reporting_folds": reporting_folds(open_images)}
        audit["datasets"][dataset] = {"n_full": len(qids), "n_open": len(open_images), "n_content_images_full": len(set(images.values())), "n_content_images_open": len(set(open_images.values())), "training_bank_rows": len(training), "accepted_parity": parity, "system_heads": {s: list(x["predictions"]) for s, x in systems.items()}, "derived_control_hashes": {s: object_sha(systems[s]) for s in CONTROLS}}
    archive = plus / "test_images.tar.gz"
    source_entries[str(archive.resolve())] = source_entry(archive, "actual_image_bytes_archive")
    if verify_images:
        audit["image_bytes_validation"] = verify_archive_images(archive, {d: x["query"] for d, x in loaded.items()})
    for entry in source_entries.values():
        path = Path(entry["path"])
        if frozen in path.parents and path != checksum_path.resolve():
            if expected_sha.get(path) != entry["sha256"]:
                raise ValueError(f"historical frozen checksum mismatch: {path}")
    protocol = {"population": "official OPEN only for every endpoint", "base_unconditional_transitions": "zero, not N/A", "blind_semantics": "image-ablation comparator; injection coverage and conditional injection endpoints N/A", "estimand": "equal weight per unique QID after endpoint-wise averaging of that QID's frozen head predictions", "cluster": "actual image bytes SHA256", "bootstrap_replicates": 20000, "seed": SEED, "primary_endpoints": ["open_em", "open_recall"], "secondary_endpoints": ["wrong_flip", "correction", "net", "coverage"], "comparison_rule": "CARES minus every other registered system, no best-system selection", "multiplicity": "one Holm family across all datasets, comparators, and primary/secondary endpoint tests; a priori N/A Blind coverage excluded", "ci": "95% marginal paired image-cluster percentile intervals, not simultaneous intervals", "conditional_injection_ci": "descriptive per-system ratio-of-sums image-cluster bootstrap on head-averaged QID contributions, identical image draws; zero-denominator replicates excluded with counts/status; Base zero coverage and Blind N/A; no comparative p-values, outside Holm family", "reporting_fold_SD": "separate descriptive heterogeneity; never training-seed SD", "copy_control": "first source in actual coherence-selected exemplar order, never inferred original retrieval top-1"}
    registry = {"schema_version": "1.0", "workspace": str(workspace), "created_utc": datetime.now(timezone.utc).isoformat(), "scoring_performed": False, "published_systems": list(PUBLISHED_SYSTEMS), "additional_controls": list(CONTROLS), "protocol": protocol, "sources": sorted(source_entries.values(), key=lambda e: e["path"]), "audit": audit}
    return loaded, registry


def write_csv(path, rows):
    if not rows:
        raise ValueError("refusing to write empty result table")
    with Path(path).open("x", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def freeze(workspace):
    loaded, registry = prepare_workspace(workspace, verify_images=True)
    verify_frozen_sources(registry)
    run_dir = HERE / "runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    write_freeze(run_dir, registry)
    membership = [{"dataset": d, "qid": q, "image_sha256": item["images"][q], "reporting_fold": item["reporting_folds"][q]} for d, item in loaded.items() for q in sorted(item["reporting_folds"])]
    write_csv(run_dir / "image_membership.csv", membership)
    write_json(run_dir / "AUDIT.json", registry["audit"])
    return run_dir


def score(run_dir, receipt):
    run_dir = Path(run_dir).resolve()
    if run_dir.parent != (HERE / "runs").resolve():
        raise ValueError("score input must be an isolated revision runs/<id> directory")
    freeze_path = run_dir / "FREEZE.json"
    review = require_review(receipt, freeze_path)
    registry = json.loads(freeze_path.read_text(encoding="utf8"))
    verify_frozen_sources(registry)
    loaded, reconstructed = prepare_workspace(registry["workspace"], verify_images=False)
    original_audit = registry["audit"]
    if reconstructed["protocol"] != registry["protocol"] or reconstructed["audit"]["datasets"] != original_audit["datasets"]:
        raise ValueError("reconstructed protocol/controls differ from frozen registration")
    output = run_dir / "scores"
    output.mkdir(exist_ok=False)
    write_json(output / "REVIEW_RECEIPT.json", review)
    summaries, comparisons, raw_rows, qid_rows, reporting_rows = {}, {}, [], [], []
    for d, item in loaded.items():
        summaries[d], all_qids = {}, {}
        for system, data in item["systems"].items():
            raw, qids, summary = score_system(item["gold"], item["base"], data["predictions"], data["gates"], item["images"], data["kind"])
            raw_rows.extend({"dataset": d, "system": system, **r} for r in raw)
            qid_rows.extend({"dataset": d, "system": system, **r} for r in qids.values())
            all_qids[system] = qids
            summary["conditional_injection_intervals"] = conditional_cluster_intervals(list(qids.values()), replicates=registry["protocol"]["bootstrap_replicates"], seed=SEED)
            fold_stats = []
            for fold in range(3):
                sub = {q: r for q, r in qids.items() if item["reporting_folds"][q] == fold}
                stats = summarize_qids(sub, n_prediction=len(sub)*len(data["predictions"]), kind=data["kind"])
                fold_stats.append(stats)
                reporting_rows.append({"dataset": d, "system": system, "reporting_fold": fold, "n_unique_qid": len(sub), **{e: stats[e] for e in ENDPOINTS}})
            summary["reporting_fold_descriptive"] = {e: None if summary[e] is None else {"macro_mean": statistics.fmean(x[e] for x in fold_stats), "sample_sd": statistics.stdev(x[e] for x in fold_stats)} for e in ENDPOINTS}
            summaries[d][system] = summary
        qid_order = sorted(all_qids["CARES"])
        columns = [(s, e) for s in all_qids if s != "CARES" for e in ENDPOINTS if not (s == "Blind" and e == "coverage")]
        deltas = [[all_qids["CARES"][q][e] - all_qids[s][q][e] for s, e in columns] for q in qid_order]
        results = cluster_inference(deltas, [item["images"][q] for q in qid_order], replicates=registry["protocol"]["bootstrap_replicates"], seed=SEED)
        for (s, e), result in zip(columns, results):
            key = f"{d}|CARES-minus-{s}|{e}"
            comparisons[key] = {"dataset": d, "comparator": s, "endpoint": e, "direction": "CARES minus comparator; positive favors CARES for EM/Recall/Correction/Net, negative for Wrong-Flip; coverage is behavioral", **result}
    adjusted = holm({key: row["p_value"] for key, row in comparisons.items()})
    for key in comparisons:
        comparisons[key]["p_holm"] = adjusted[key]
        comparisons[key]["holm_family_size"] = len(adjusted)
    verify_frozen_sources(registry)
    write_csv(output / "items_by_head.csv", raw_rows)
    write_csv(output / "items_by_qid.csv", qid_rows)
    write_csv(output / "reporting_folds_descriptive.csv", reporting_rows)
    write_json(output / "metrics.json", summaries)
    write_json(output / "paired_comparisons.json", comparisons)
    write_json(output / "COMPLETE.json", {"status": "complete", "freeze_sha256": sha256_file(freeze_path), "runner_sha256": sha256_file(__file__), "protocol": registry["protocol"], "outputs": {p.name: sha256_file(p) for p in sorted(output.iterdir()) if p.is_file()}})
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze_parser = sub.add_parser("freeze", help="integrity/schema/image validation only; no scoring")
    freeze_parser.add_argument("--workspace", type=Path, required=True)
    score_parser = sub.add_parser("score", help="score only after exact independent review receipt")
    score_parser.add_argument("--run-dir", type=Path, required=True)
    score_parser.add_argument("--review-receipt", type=Path, required=True)
    args = parser.parse_args(argv)
    result = freeze(args.workspace) if args.command == "freeze" else score(args.run_dir, args.review_receipt)
    print(json.dumps({"command": args.command, "output": str(result), "scoring_performed": args.command == "score"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
