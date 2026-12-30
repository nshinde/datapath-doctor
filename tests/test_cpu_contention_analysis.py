from datapath_doctor.cpu_contention_analysis import _distribution
from datapath_doctor.cpu_contention_evaluation import evaluate_trials
import pytest


def test_distribution_keeps_count_median_mad_and_range():
    result = _distribution([4.0, 4.2, 4.4, 4.6, 8.0])
    assert result["count"] == 5
    assert result["median"] == pytest.approx(4.4)
    assert result["mad"] == pytest.approx(0.2)
    assert (result["min"], result["max"]) == (4.0, 8.0)


def test_distribution_marks_missing_values_without_zero_imputation():
    assert _distribution([None, None]) == {
        "count": 0, "median": None, "mad": None, "min": None, "max": None,
    }


def _cohort(prefix, *, heldout=False):
    rows = []
    for block in range(1, 6):
        for condition in ("baseline", "fault", "recovery"):
            value = 1.0 + 0.01 * block
            wait = 0.01 + block * 0.001
            verified = condition != "fault" or heldout
            if condition == "fault":
                value = 1.8 + block * 0.01
                wait = 0.4 + block * 0.01
            rows.append({"run_id": f"{prefix}-{block}-{condition}", "block": block,
                         "condition": condition, "model_load_s": value,
                         "process_runnable_wait_fraction": wait,
                         "helper_verified": verified})
    return rows


def test_cpu_holdout_uses_development_baseline_and_block_uncertainty():
    result = evaluate_trials(_cohort("dev"), _cohort("test", heldout=True),
                             bootstrap_samples=500, seed=5)
    assert result["development_baseline_trials"] == 5
    assert result["heldout_positive_cpu_faults"] == 5
    for name in ("timing_only", "independent_threshold", "evidence_engine"):
        assert result["metrics"][name]["tp"] == 5
        assert result["metrics"][name]["fp"] == 0
        assert result["metrics"][name]["block_bootstrap_95"]["f1"] == [1.0, 1.0]
    assert result["metrics"]["evidence_engine"]["top1_cpu_localization_accuracy"] == 1.0


def test_cpu_holdout_requires_verified_fault_and_scheduler_signal():
    heldout = _cohort("test", heldout=True)
    heldout[0]["process_runnable_wait_fraction"] = None
    with pytest.raises(ValueError, match="scheduler-wait"):
        evaluate_trials(_cohort("dev"), heldout, bootstrap_samples=10)
    heldout = _cohort("test", heldout=True)
    heldout[1]["helper_verified"] = False
    with pytest.raises(ValueError, match="ground truth"):
        evaluate_trials(_cohort("dev"), heldout, bootstrap_samples=10)
