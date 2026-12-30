from experiments.research.benchmark_diagnostic_decision import benchmark
import os
import subprocess
import sys
from pathlib import Path


def test_decision_latency_benchmark_compares_rules_after_measurements_exist():
    rows = [
        {"condition": "baseline", "status": "completed", "model_load_s": 10 + i * 0.1,
         "cgroup_memory_psi_some_fraction": 0.01 + i * 0.001, "run_id": f"b{i}"}
        for i in range(5)
    ]
    rows += [
        {"condition": "fault", "status": "completed", "model_load_s": 12.0,
         "cgroup_memory_psi_some_fraction": 0.10, "run_id": "fault"},
        {"condition": "recovery", "status": "completed", "model_load_s": 10.2,
         "cgroup_memory_psi_some_fraction": 0.012, "run_id": "recovery"},
    ]

    result = benchmark(rows, iterations=10, warmup=1, bootstrap_draws=100)

    assert result["calibration_control_count"] == 5
    assert result["scored_trial_count"] == 2
    for method in ("phase_timing_only", "independent_psi_threshold", "evidence_engine"):
        timing = result["methods"][method]["per_call_latency_ns"]
        assert timing["count"] == 20
        assert timing["median"] > 0
        assert timing["p95"] >= timing["median"]
    assert "fault-onset-to-alert latency" in result["limitations"][1]


def test_decision_latency_script_supports_direct_invocation():
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH="src")
    completed = subprocess.run(
        [sys.executable, str(root / "experiments/research/benchmark_diagnostic_decision.py"), "--help"],
        cwd=root, env=env, capture_output=True, text=True, timeout=10,
    )
    assert completed.returncode == 0
    assert "--cohort" in completed.stdout
