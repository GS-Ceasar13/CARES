from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_runner_is_resumable_guarded_and_preserves_existing_queue():
    text = (ROOT / "run_xalign_v3_20260719.sh").read_text(encoding="utf-8")
    assert "gpu0.lock" in text
    assert "flock" in text
    assert "DISK_GUARD" in text
    assert "10485760" in text
    assert "CUDA_VISIBLE_DEVICES" in text
    assert "V3_TEST_GENERATION_COMPLETE" in text
    assert "score_xalign_v3_posthoc.py" in text
    assert "dev-head" in text and "dev-evidence" in text
    assert "oof-merge" in text and "risk-fit" in text and "test-evidence" in text
    assert "pkill" not in text
    assert "kill " not in text
    assert "rm -rf" not in text


def test_runner_uses_one_worker_per_allowed_gpu_and_waits_for_idle():
    text = (ROOT / "run_xalign_v3_20260719.sh").read_text(encoding="utf-8")
    assert "GPU_LIST=(0 5 6 7)" in text
    assert "util" in text
    assert "free_mb" in text
    assert "claim_job" in text
    assert "mkdir \"$CLAIMS/$job\"" in text


def test_worker_checks_gpu_idle_before_atomically_claiming_a_job():
    text = (ROOT / "run_xalign_v3_20260719.sh").read_text(encoding="utf-8")
    worker = text.split("worker() {", 1)[1].split("run_workers() {", 1)[0]
    execute = text.split("execute_job() {", 1)[1].split("worker() {", 1)[0]
    assert worker.index('wait_for_idle_gpu "$gpu"') < worker.index('job=$(claim_job "$phase")')
    assert 'wait_for_idle_gpu "$gpu"' not in execute


def test_idle_wait_is_cancelled_when_the_phase_has_no_claimable_job():
    text = (ROOT / "run_xalign_v3_20260719.sh").read_text(encoding="utf-8")
    idle_wait = text.split("wait_for_idle_gpu() {", 1)[1].split("execute_job() {", 1)[0]
    worker = text.split("worker() {", 1)[1].split("run_workers() {", 1)[0]
    assert "local gpu=$1 phase=$2" in idle_wait
    assert 'all_done "$phase" || ! has_claimable_job "$phase"' in idle_wait
    assert 'if ! wait_for_idle_gpu "$gpu" "$phase"; then' in worker
