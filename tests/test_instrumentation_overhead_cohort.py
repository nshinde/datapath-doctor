from experiments.research.run_instrumentation_overhead_cohort import distribution


def test_overhead_distribution_reports_median_mad_range():
    assert distribution([1.0, 3.0, 2.0]) == {
        "count": 3, "median": 2.0, "mad": 1.0, "min": 1.0, "max": 3.0,
    }


def test_overhead_distribution_handles_no_complete_pairs():
    assert distribution([]) == {
        "count": 0, "median": None, "mad": None, "min": None, "max": None,
    }
