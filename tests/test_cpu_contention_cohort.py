from experiments.research.run_cpu_contention_cohort import (
    balanced_order,
    distribution,
    fault_record,
    summarize_results,
)


def test_balanced_order_has_all_conditions_once_per_block_and_is_reproducible():
    first = balanced_order(5, 1234)
    assert first == balanced_order(5, 1234)
    assert len(first) == 15
    for block in range(1, 6):
        conditions = [condition for current, condition in first if current == block]
        assert sorted(conditions) == ["baseline", "fault", "recovery"]


def test_balanced_order_changes_condition_order_across_blocks():
    orders = [tuple(condition for current, condition in balanced_order(5, 4601)
                    if current == block) for block in range(1, 6)]
    assert len(set(orders)) > 1


def test_distribution_reports_median_mad_and_full_range():
    summary = distribution([1.0, 2.0, 10.0])
    assert summary == {"count": 3, "median": 2.0, "mad": 1.0,
                       "min": 1.0, "max": 10.0}


def test_summary_keeps_each_condition_separate():
    summary = summarize_results([
        {"condition": "baseline", "model_load_s": 1.0,
         "helper_cpu_fraction_of_one_core": None, "status": "completed"},
        {"condition": "fault", "model_load_s": 2.0,
         "helper_cpu_fraction_of_one_core": 0.9, "status": "completed"},
    ])
    assert summary["baseline"]["model_load_s"]["median"] == 1.0
    assert summary["fault"]["model_load_s"]["median"] == 2.0
    assert summary["fault"]["helper_cpu_fraction_of_one_core"]["median"] == 0.9


def test_disabled_fault_uses_schema_not_applicable_authorization():
    record = fault_record("recovery", [0, 1])
    assert record["enabled"] is False
    assert record["kind"] is None
    assert record["authorization"] == "not_applicable"

