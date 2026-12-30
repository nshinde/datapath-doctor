from experiments.research.run_instrumentation_overhead_cohort import distribution
from experiments.research.analyze_instrumentation_overhead import analyze_summary


def test_overhead_distribution_reports_median_mad_range():
    assert distribution([1.0, 3.0, 2.0]) == {
        "count": 3, "median": 2.0, "mad": 1.0, "min": 1.0, "max": 3.0,
    }


def test_overhead_distribution_handles_no_complete_pairs():
    assert distribution([]) == {
        "count": 0, "median": None, "mad": None, "min": None, "max": None,
    }


def test_overhead_analysis_resamples_complete_pairs_only():
    rows = []
    for block in range(1, 6):
        rows.extend([
            {"block": block, "condition": "control", "status": "completed",
             "model_ready_elapsed_s": 10.0, "first_token_latency_s": 0.020},
            {"block": block, "condition": "instrumented", "status": "completed",
             "model_ready_elapsed_s": 11.0, "first_token_latency_s": 0.021},
        ])
    rows.append({"block": 6, "condition": "control", "status": "completed",
                 "model_ready_elapsed_s": 10.0, "first_token_latency_s": 0.020})
    result = analyze_summary({"cohort_id": "test", "results": rows}, draws=100)
    readiness = result["metrics"]["model_ready_elapsed_s"]
    assert readiness["valid_pairs"] == 5
    assert readiness["paired_instrumented_minus_control"]["median"] == 1.0
    assert readiness["median_difference_bootstrap_95pct"] == [1.0, 1.0]
