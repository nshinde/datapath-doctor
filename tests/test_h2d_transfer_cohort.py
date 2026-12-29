from experiments.research.run_h2d_transfer_cohort import (
    CONDITIONS,
    MAX_SIZE_BYTES,
    balanced_order,
    distribution,
)
import pytest


def test_h2d_cohort_balances_all_conditions_within_blocks():
    order = balanced_order(5, 8237)
    assert order == balanced_order(5, 8237)
    assert len(order) == 20
    for block in range(1, 6):
        assert {condition for current, condition in order if current == block} == set(CONDITIONS)


def test_h2d_transfer_bound_is_128_mib():
    assert MAX_SIZE_BYTES == 128 * 1024**2
    assert CONDITIONS == ("pageable", "pinned", "pinned_delay", "pinned_recovery")


def test_h2d_distribution_reports_unimputed_measurements():
    result = distribution([0.01, 0.02, 0.03])
    assert result["count"] == 3
    assert result["median"] == pytest.approx(0.02)
    assert result["mad"] == pytest.approx(0.01)
    assert (result["min"], result["max"]) == (0.01, 0.03)
