import json
import sys
import subprocess

from experiments.research import run_compile_cache_cohort as runner
from experiments.research.compile_cache_analysis import analyze_rows


def test_compile_cache_order_balances_baseline_and_keeps_cold_before_warm():
    order = runner.balanced_order(5, 73021)
    assert order == runner.balanced_order(5, 73021)
    assert len(order) == 15
    for block in range(1, 6):
        current = [condition for run_block, condition in order if run_block == block]
        assert set(current) == {"baseline", "cold", "warm"}
        assert current.index("cold") < current.index("warm")


def test_cache_snapshot_records_files_and_stable_tree_digest(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "kernel.bin").write_bytes(b"compiled kernel")
    (cache / "metadata.json").write_text('{"version": 1}')
    first = runner.cache_snapshot(cache)
    second = runner.cache_snapshot(cache)
    assert first == second
    assert first["file_count"] == 2
    assert first["bytes"] == len(b"compiled kernel") + len('{"version": 1}')
    assert first["tree_sha256"]


def test_trial_preserves_child_failure_without_raw_output(tmp_path, monkeypatch):
    observed = {}
    def failed_child(command, **kwargs):
        observed["command"] = command
        assert "--budget-authorization" in command
        return subprocess.CompletedProcess(command, 2, "", "argparse failure")

    monkeypatch.setattr(runner.subprocess, "run", failed_child)
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *args, **kwargs: "a" * 40)
    cohort = tmp_path / "cohort"
    cohort.mkdir()
    python_link = tmp_path / "venv-python"
    python_link.symlink_to(sys.executable)
    result = runner.run_trial("baseline", 1, cohort, tmp_path / "model",
                              python_link, tmp_path / "cache",
                              "unit-test authorization", "Qwen/Qwen2.5-7B",
                              "fixed-model-revision")
    trial_dir = runner.Path(result["run_dir"])
    assert observed["command"][0] == str(python_link)
    assert observed["command"][observed["command"].index("--model") + 1] == "Qwen/Qwen2.5-7B"
    assert observed["command"][observed["command"].index("--model-revision") + 1] == "fixed-model-revision"
    assert result["status"] == "failed"
    assert (trial_dir / "raw.json").is_file()
    assert (trial_dir / "stderr.log").read_text() == "argparse failure"
    manifest = json.loads((trial_dir / "manifest.json").read_text())
    assert manifest["status"] == "failed"


def test_compile_analysis_pairs_cold_warm_and_checks_cache_reuse():
    rows = []
    for block, cold, warm in ((1, 24.0, 12.0), (2, 25.0, 12.5)):
        rows.extend([
            {"block": block, "condition": "cold", "status": "completed",
             "first_call_s": cold, "steady_forward_host_s": 0.008,
             "cuda_event_execution_s": 0.0079},
            {"block": block, "condition": "warm", "status": "completed",
             "first_call_s": warm, "steady_forward_host_s": 0.0081,
             "cuda_event_execution_s": 0.008,
             "cache_before": {"file_count": 3, "bytes": 100},
             "cache_reused_files": 3, "cache_new_files": []},
        ])
    result = analyze_rows(rows)
    assert result["paired_cold_minus_warm_first_call_s"]["median"] == 12.25
    assert result["paired_cold_over_warm_first_call_ratio"]["median"] == 2.0
    assert result["all_warm_trials_reused_existing_cache"] is True
