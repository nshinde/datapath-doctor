from experiments.research.run_inference_queue_cohort import (
    CONDITIONS,
    SPACED_ARRIVAL_S,
    balanced_order,
    distribution,
    outstanding_requests_ahead,
    prompt_fingerprint,
)
from datapath_doctor.inference_queue_analysis import analyze_raw
from experiments.research.run_model_startup import process_schedstat_snapshot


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


def test_prompt_provenance_is_hash_only_and_length_counted():
    fingerprint = prompt_fingerprint("different held-out prompt")
    assert fingerprint["prompt_characters"] == len("different held-out prompt")
    assert len(fingerprint["prompt_sha256"]) == 64


def test_process_schedstat_snapshot_sums_per_thread_wait_time(tmp_path):
    task_root = tmp_path / "task"
    (task_root / "101").mkdir(parents=True)
    (task_root / "102").mkdir()
    (task_root / "101" / "schedstat").write_text("100 200 3\n")
    (task_root / "102" / "schedstat").write_text("400 500 7\n")
    assert process_schedstat_snapshot(task_root) == {"task_count": 2, "runnable_wait_ns": 700}


def test_analysis_requires_balanced_verified_queue_overlap():
    trials = []
    for block in (1, 2):
        for condition in CONDITIONS:
            ahead = [0, 1] if condition == "burst" else [0, 0]
            requests = [
                {"output_tokens": 1, "outstanding_requests_ahead_at_enqueue": count,
                 "queue_wait_s": 0.01 * count, "end_to_end_latency_s": 0.02 + 0.01 * count,
                 "service_wall_s": 0.02, "cuda_event_execution_s": 0.019}
                for count in ahead
            ]
            trials.append({"block": block, "condition": condition, "requests": requests})
    summary = analyze_raw({"trials": trials})
    assert summary["validation"]["burst_overlap_verified_in_every_block"] is True
    assert summary["paired_block_differences"]["burst_minus_baseline"]["queue_wait_s"]["median"] == 0.005
    trials.pop()
    try:
        analyze_raw({"trials": trials})
    except ValueError as error:
        assert "every block" in str(error)
    else:
        raise AssertionError("incomplete cohort should be rejected")
