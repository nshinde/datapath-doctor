import pytest

from datapath_doctor.storage_contention_analysis import distribution, paired_differences


def test_distribution_reports_median_mad_and_full_range():
    result = distribution([4.0, 4.4, 5.0, 8.0, 9.0])
    assert result["count"] == 5
    assert result["median"] == 5.0
    assert result["mad"] == 1.0
    assert (result["min"], result["max"]) == (4.0, 9.0)


def test_distribution_does_not_replace_missing_telemetry_with_zero():
    assert distribution([None, None]) == {
        "count": 0, "median": None, "mad": None, "min": None, "max": None,
    }


def test_paired_differences_match_by_block_and_skip_incomplete_pairs():
    results = [
        {"block": 1, "condition": "baseline", "status": "completed", "load": 4.0},
        {"block": 1, "condition": "fault", "status": "completed", "load": 4.2},
        {"block": 2, "condition": "baseline", "status": "completed", "load": 5.0},
        {"block": 2, "condition": "fault", "status": "failed", "load": 8.0},
        {"block": 3, "condition": "baseline", "status": "completed", "load": 6.0},
    ]
    assert paired_differences(results, "fault", "baseline", "load") == [pytest.approx(0.2)]
