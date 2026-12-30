from experiments.research.run_inference_queue_cohort import (
    CONDITIONS,
    SPACED_ARRIVAL_S,
    balanced_order,
    distribution,
    outstanding_requests_ahead,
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


def test_request_overlap_is_reconstructed_from_enqueue_and_completion_times():
    records = [
        {"enqueued_ns": 10, "completed_ns": 50},
        {"enqueued_ns": 20, "completed_ns": 60},
        {"enqueued_ns": 70, "completed_ns": 90},
    ]
    assert outstanding_requests_ahead(records) == [0, 1, 0]
