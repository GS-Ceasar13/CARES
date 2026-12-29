import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_router():
    path = ROOT / "xalign_v5_router.py"
    assert path.is_file(), "xalign_v5_router.py is missing"
    spec = importlib.util.spec_from_file_location("xalign_v5_router", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_normalization_prefix_and_unknown_default():
    module = load_router()
    assert module.normalize_text("  What's_shown?! ") == "what s shown"
    assert module.question_prefix("  What is shown?") == "what"
    assert module.question_prefix("---") == ""
    assert module.route_prefix("unknown", {}) is False


def test_verbosity_threshold_uses_open_gold_containment_only():
    module = load_router()
    rows = [
        {"qid": "q1", "atype": "OPEN", "answer": "mass", "injected": "a large mass"},
        {"qid": "q2", "atype": "OPEN", "answer": "lung", "injected": "lung"},
        {"qid": "q3", "atype": "OPEN", "answer": "kidney", "injected": "liver"},
        {"qid": "q4", "atype": "CLOSED", "answer": "yes", "injected": "probably yes"},
    ]
    stats = module.compute_verbosity_stats(rows)
    assert stats == {
        "open_rows": 3,
        "wrong_open_em": 2,
        "contained_non_em": 1,
        "mean_surplus_tokens": 2.0,
    }
    assert module.dataset_span_enabled(stats, min_count=1, min_surplus=2.0) is True
    assert module.dataset_span_enabled(stats, min_count=2, min_surplus=2.0) is False


def test_prefix_fit_is_qid_exact_and_enforces_support_and_purity():
    module = load_router()
    inputs = [
        {"qid": f"o{i}", "question": "What is shown?"} for i in range(20)
    ] + [{"qid": "c0", "question": "Is this normal?"}]
    oof = [
        {"qid": f"o{i}", "atype": "OPEN"} for i in range(19)
    ] + [
        {"qid": "o19", "atype": "CLOSED"},
        {"qid": "c0", "atype": "CLOSED"},
    ]
    fitted = module.fit_open_prefixes(inputs, oof, min_support=20, min_purity=0.95)
    assert fitted["what"] == {"support": 20, "open": 19, "open_purity": 0.95}
    assert fitted["is"] == {"support": 1, "open": 0, "open_purity": 0.0}
    assert module.route_prefix("what", fitted, min_support=20, min_purity=0.95) is True
    assert module.route_prefix("is", fitted, min_support=20, min_purity=0.95) is False


def test_manifest_is_train_only_hashed_and_selects_only_verbose_dataset(tmp_path):
    module = load_router()
    clean = tmp_path / "clean"
    v3 = tmp_path / "v3"
    for dataset, surplus in (("short", 1), ("verbose", 3)):
        data = clean / "data" / dataset
        oof_dir = v3 / "oof_records"
        data.mkdir(parents=True, exist_ok=True)
        oof_dir.mkdir(parents=True, exist_ok=True)
        inputs = []
        rows = []
        for index in range(25):
            qid = f"train_{index}"
            inputs.append({"qid": qid, "question": "What is shown?", "image": "unused"})
            injected = " ".join(["extra"] * surplus + ["mass"])
            rows.append({"qid": qid, "atype": "OPEN", "answer": "mass", "injected": injected})
        (data / "train_inputs.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in inputs), encoding="utf-8"
        )
        (oof_dir / f"{dataset}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    manifest = module.fit_router_manifest(clean, v3, ["short", "verbose"])
    assert manifest["protocol_class"] == "post_hoc_exploratory"
    assert manifest["thresholds"] == {
        "min_contained_non_em": 25,
        "min_mean_surplus_tokens": 3.0,
        "min_prefix_support": 20,
        "min_prefix_open_purity": 0.95,
    }
    assert manifest["datasets"]["short"]["span_dataset_enabled"] is False
    assert manifest["datasets"]["verbose"]["span_dataset_enabled"] is True
    assert len(manifest["datasets"]["verbose"]["source_sha256"]["train_inputs"]) == 64
    assert len(manifest["datasets"]["verbose"]["source_sha256"]["oof_records"]) == 64
