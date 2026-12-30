from experiments.research.run_inference_queue_cohort import (
    CONDITIONS,
    SPACED_ARRIVAL_S,
    balanced_order,
    distribution,
)


def test_balanced_order_contains_each_condition_once_per_block():
    order = balanced_order(5, 44)
    assert len(order) == 15
    for block in range(1, 6):
        assert {condition for observed, condition in order if observed == block} == set(CONDITIONS)
    assert order == balanced_order(5, 44)


def test_spaced_arrival_exceeds_single_token_service_target():
    assert SPACED_ARRIVAL_S == 0.300


def test_distribution_reports_median_mad_and_range():
    assert distribution([1, 2, 100]) == {
        "count": 3, "median": 2.0, "mad": 1.0, "min": 1.0, "max": 100.0,
    }
