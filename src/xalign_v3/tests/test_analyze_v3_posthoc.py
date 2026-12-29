import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "analyze_v3_posthoc.py"


def load_module():
    if not MODULE_PATH.is_file():
        raise AssertionError("post-hoc diagnostic module is missing")
    spec = importlib.util.spec_from_file_location("analyze_v3_posthoc", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_simulate_subset_reproduces_help_harm_and_open_recall():
    module = load_module()
    gold = [
        {"qid": "c_help", "atype": "CLOSED", "answer": "yes"},
        {"qid": "c_harm", "atype": "CLOSED", "answer": "no"},
        {"qid": "o_partial", "atype": "OPEN", "answer": "left kidney"},
        {"qid": "o_idle", "atype": "OPEN", "answer": "right lung"},
    ]
    base = [
        {"qid": "c_help", "pred": "no"},
        {"qid": "c_harm", "pred": "no"},
        {"qid": "o_partial", "pred": "left"},
        {"qid": "o_idle", "pred": "right lung"},
    ]
    injected = [
        {"qid": "c_help", "pred": "yes"},
        {"qid": "c_harm", "pred": "yes"},
        {"qid": "o_partial", "pred": "left kidney"},
        {"qid": "o_idle", "pred": "right lung"},
    ]
    evidence = [
        {"qid": "c_help", "expert_applicable": True, "provenance": {"risk_gate": {"score": 0.9}}},
        {"qid": "c_harm", "expert_applicable": True, "provenance": {"risk_gate": {"score": 0.1}}},
        {"qid": "o_partial", "expert_applicable": True, "provenance": {"risk_gate": {"score": 0.8}}},
        {"qid": "o_idle", "expert_applicable": False, "provenance": {"risk_gate": {"score": -0.2}}},
    ]

    summary = module.simulate_subset(
        gold,
        base,
        injected,
        evidence,
        lambda row: row["provenance"]["risk_gate"]["score"] >= 0.5,
    )

    assert summary["selected"] == 2
    assert summary["help"] == 2
    assert summary["harm_count"] == 0
    assert summary["metrics"]["closed_acc"] == 1.0
    assert summary["metrics"]["open_recall"] == 1.0
    assert summary["metrics"]["open_em"] == 1.0
    assert summary["metrics"]["harm"] == 0.0


def test_nonselected_prediction_change_is_rejected():
    module = load_module()
    gold = [{"qid": "q", "atype": "CLOSED", "answer": "yes"}]
    base = [{"qid": "q", "pred": "yes"}]
    injected = [{"qid": "q", "pred": "no"}]
    evidence = [{"qid": "q", "expert_applicable": False, "provenance": {"risk_gate": {"score": 0.0}}}]

    try:
        module.simulate_subset(gold, base, injected, evidence, lambda row: True)
    except ValueError as exc:
        assert "nonselected prediction differs from base" in str(exc)
    else:
        raise AssertionError("nonselected prediction drift was not rejected")
