from experiments.research.run_model_cache_cohort import condition_verified
import os
import subprocess
import sys
from pathlib import Path


def test_model_cache_condition_requires_every_weight_file_to_match():
    cold = [{"fraction": 0.0}, {"fraction": 0.01}]
    warm = [{"fraction": 1.0}, {"fraction": 0.99}]
    assert condition_verified("cold", cold)
    assert condition_verified("warm", warm)
    assert not condition_verified("cold", [{"fraction": 0.0}, {"fraction": 0.02}])
    assert not condition_verified("warm", [{"fraction": 1.0}, {"fraction": 0.98}])


def test_model_cache_condition_rejects_empty_or_unknown_state():
    assert not condition_verified("cold", [])
    assert not condition_verified("warm", [])
    assert not condition_verified("unknown", [{"fraction": 1.0}])


def test_model_cache_runner_direct_script_help_from_other_directory(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    result = subprocess.run(
        [sys.executable, str(root / "experiments/research/run_model_cache_cohort.py"), "--help"],
        cwd=tmp_path, env=env, text=True, capture_output=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "--model-dir" in result.stdout
