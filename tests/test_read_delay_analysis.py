import pytest

from datapath_doctor.read_delay_analysis import distribution


def test_distribution_keeps_full_read_delay_spread():
    result = distribution([1.0, 2.0, 4.0, 5.0, 10.0])
    assert result["count"] == 5
    assert result["median"] == 4.0
    assert result["mad"] == 2.0
    assert (result["min"], result["max"]) == (1.0, 10.0)


def test_distribution_does_not_fill_missing_delay_with_zero():
    assert distribution([None]) == {
        "count": 0, "median": None, "mad": None, "min": None, "max": None,
    }
