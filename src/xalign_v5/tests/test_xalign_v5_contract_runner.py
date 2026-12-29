import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_module(filename, name):
    path = ROOT / filename
    assert path.is_file(), f"{filename} is missing"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_preflight_rejects_private_labels_and_v4_prediction_sources(tmp_path):
    module = load_module("preflight_xalign_v5.py", "preflight_xalign_v5_sources")
    module.validate_inference_sources([tmp_path / "data" / "test_inputs.jsonl"])
    with pytest.raises(ValueError, match="forbidden inference source"):
        module.validate_inference_sources([tmp_path / "scoring_private" / "gold.jsonl"])
    with pytest.raises(ValueError, match="forbidden inference source"):
        module.validate_inference_sources(
            [tmp_path / "xalign_v4_20260719_answer_span" / "test_predictions" / "fold0.jsonl"]
        )


def test_scorer_requires_generation_complete_marker(tmp_path):
    module = load_module("score_xalign_v5_posthoc.py", "score_xalign_v5_marker")
    with pytest.raises(PermissionError, match="generation-complete marker"):
        module.run_score_stage(tmp_path / "clean", tmp_path / "out", datasets=["toy"])


def test_runner_is_gpu0_only_guarded_and_scores_after_all_folds():
    path = ROOT / "run_xalign_v5_20260719.sh"
    assert path.is_file(), "run_xalign_v5_20260719.sh is missing"
    source = path.read_text(encoding="utf-8")
    assert "CUDA_VISIBLE_DEVICES=0" in source
    assert "MIN_FREE_GIB=10" in source
    assert "fit_v5_router.py" in source
    assert "std_infer_xalign_v5.py" in source
    assert "V5_TEST_GENERATION_COMPLETE" in source
    assert "score_xalign_v5_posthoc.py" in source
    assert source.index("std_infer_xalign_v5.py") < source.index("V5_TEST_GENERATION_COMPLETE")
    assert source.index("V5_TEST_GENERATION_COMPLETE") < source.index("score_xalign_v5_posthoc.py")
    assert "xalign_v4_20260719_answer_span/test_predictions" not in source
    assert "std_infer_clean" not in source


def test_runner_uses_independent_output_and_v3_read_only_cache():
    source = (ROOT / "run_xalign_v5_20260719.sh").read_text(encoding="utf-8")
    assert "std_runs_xalign_v5_20260719_train_router" in source
    assert 'V3="/home/ubuntu/remedi_vqa/std_runs_xalign_v3_20260719"' in source
    assert '--v3-cache "$V3/test_predictions/$dataset/fold${fold}.jsonl"' in source
    assert '--route-out "$route"' in source
