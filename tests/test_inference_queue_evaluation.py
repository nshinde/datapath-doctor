import pytest

from datapath_doctor.inference_queue_evaluation import evaluate_requests
from datapath_doctor.inference_queue_analysis import CONDITIONS


def _cohort(seed, *, heldout=False):
    trials = []
    for block in range(1, 6):
        for condition in CONDITIONS:
            waits = [0.00002, 0.00004]
            ahead = [0, 0]
            if condition == "burst":
                waits = [0.00003, 0.012 + block * 0.0001]
                ahead = [0, 1]
            requests = [
                {
                    "request_id": f"{seed}-{block}-{condition}-{index}",
                    "queue_wait_s": wait,
                    "outstanding_requests_ahead_at_enqueue": count,
                }
                for index, (wait, count) in enumerate(zip(waits, ahead))
            ]
            trials.append({"block": block, "condition": condition, "requests": requests})
    return {"trials": trials}


def test_queue_evaluation_uses_balanced_block_bootstrap_and_reports_metrics():
    result = evaluate_requests(_cohort("development"), _cohort("heldout"),
                               bootstrap_samples=500, seed=3)

    assert result["development_baseline_requests"] == 10
    assert result["heldout_requests"] == 30
    assert result["heldout_positive_queue_requests"] == 5
    for baseline in ("timing_only", "independent_threshold", "evidence_engine"):
        metrics = result["metrics"][baseline]
        assert metrics["tp"] == 5
        assert metrics["fp"] == 0
        assert metrics["recall"] == 1.0
        assert metrics["block_bootstrap_95"]["f1"] == [1.0, 1.0]
    assert result["metrics"]["evidence_engine"]["top1_queue_localization_accuracy"] == 1.0
    assert result["metrics"]["evidence_engine"]["abstention_rate_on_positive_cases"] == 0.0
    assert result["queue_wait_at_detected_positive_s"]["count"] == 5


def test_queue_evaluation_requires_five_independent_development_baseline_blocks():
    development = _cohort("development")
    development["trials"] = [trial for trial in development["trials"]
                             if not (trial["condition"] == "baseline" and trial["block"] == 5)]
    with pytest.raises(ValueError, match="five independent baseline blocks"):
        evaluate_requests(development, _cohort("heldout"), bootstrap_samples=20)


def test_queue_evaluation_rejects_unknown_heldout_conditions():
    heldout = _cohort("heldout")
    heldout["trials"][0]["condition"] = "unlabelled"
    with pytest.raises(ValueError, match="unknown conditions"):
        evaluate_requests(_cohort("development"), heldout, bootstrap_samples=20)


def test_queue_evaluation_requires_balanced_heldout_blocks():
    heldout = _cohort("heldout")
    heldout["trials"][0]["requests"].pop()
    with pytest.raises(ValueError, match="five balanced blocks"):
        evaluate_requests(_cohort("development"), heldout, bootstrap_samples=20)
