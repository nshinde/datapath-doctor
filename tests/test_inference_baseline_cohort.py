from experiments.research.run_inference_baseline_cohort import distribution
import os
import subprocess
import sys
from pathlib import Path


def test_no_fault_baseline_distribution_reports_median_mad_range():
    assert distribution([1.0, 3.0, 2.0]) == {
        "count": 3, "median": 2.0, "mad": 1.0, "min": 1.0, "max": 3.0,
    }


def test_no_fault_baseline_distribution_handles_empty_values():
    assert distribution([]) == {
        "count": 0, "median": None, "mad": None, "min": None, "max": None,
    }


def test_no_fault_baseline_runner_direct_script_help(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    result = subprocess.run(
        [sys.executable, str(root / "experiments/research/run_inference_baseline_cohort.py"), "--help"],
        cwd=tmp_path, env=env, text=True, capture_output=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "--target-cpus" in result.stdout
