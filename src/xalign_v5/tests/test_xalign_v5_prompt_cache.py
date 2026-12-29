import ast
import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V4_ROOT = ROOT.parent / "xalign_v4_20260719"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V4_ROOT))

import clean_protocol
import xalign_v4_prompt


def load_module(filename, name):
    path = ROOT / filename
    assert path.is_file(), f"{filename} is missing"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def manifest(enabled=True):
    return {
        "thresholds": {
            "min_prefix_support": 20,
            "min_prefix_open_purity": 0.95,
        },
        "datasets": {
            "pathvqa": {
                "span_dataset_enabled": enabled,
                "prefixes": {
                    "what": {"support": 100, "open": 100, "open_purity": 1.0},
                    "is": {"support": 100, "open": 0, "open_purity": 0.0},
                },
            }
        },
    }


def applicable():
    return {
        "qid": "q1",
        "expert_applicable": True,
        "expert_top": ["What is shown? -> fibrosis"],
    }


def test_route_requires_dataset_gate_evidence_and_open_safe_prefix():
    module = load_module("xalign_v5_prompt.py", "xalign_v5_prompt_route")
    assert module.should_use_span("pathvqa", "What is shown?", applicable(), manifest()) is True
    assert module.should_use_span("pathvqa", "Is this normal?", applicable(), manifest()) is False
    item = applicable()
    item["expert_applicable"] = False
    assert module.should_use_span("pathvqa", "What is shown?", item, manifest()) is False
    assert module.should_use_span("vqarad", "What is shown?", applicable(), manifest()) is False


def test_default_is_v3_and_span_is_archived_v4_byte_for_byte():
    module = load_module("xalign_v5_prompt.py", "xalign_v5_prompt_bytes")
    question = "Where is it?"
    refs = ["Where is it? -> liver"]
    assert module.build_v5_prompt(question, refs, False) == clean_protocol.build_prompt(question, refs)
    assert module.build_v5_prompt(question, refs, True) == xalign_v4_prompt.build_v4_prompt(question, refs)
    assert module.build_v5_prompt(question, None, False) == clean_protocol.build_prompt(question, None)


class RaisingMapping(dict):
    def __getitem__(self, key):
        raise AssertionError("cache was read on a generated route")


def test_span_route_never_reads_v3_cache_and_default_route_does():
    module = load_module("std_infer_xalign_v5.py", "std_infer_xalign_v5_cache")
    assert module.choose_cached_prediction(True, "q1", RaisingMapping()) is None
    assert module.choose_cached_prediction(False, "q1", {"q1": "cached"}) == "cached"


def test_worker_has_one_generate_site_and_no_test_label_or_v4_output_access():
    path = ROOT / "std_infer_xalign_v5.py"
    assert path.is_file(), "std_infer_xalign_v5.py is missing"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    generate_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "generate"
    ]
    assert len(generate_calls) == 1
    for forbidden in ("scoring_private", "v4_posthoc_metrics", "xalign_v4_20260719_answer_span/test_predictions"):
        assert forbidden not in source
    assert 'max_new_tokens=24' in source
    assert 'do_sample=False' in source
