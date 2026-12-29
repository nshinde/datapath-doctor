from datapath_doctor.cpu_contention_analysis import _distribution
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
