from experiments.research.run_vllm_serving_cohort import balanced_order


def test_vllm_serving_order_is_reproducible_and_balanced_per_block():
    first = balanced_order(5, 31)
    assert first == balanced_order(5, 31)
    assert len(first) == 10
    for block in range(1, 6):
        conditions = [condition for trial_block, condition in first if trial_block == block]
        assert sorted(conditions) == ["burst4", "single"]


def test_vllm_serving_orders_differ_with_seed():
    assert balanced_order(5, 31) != balanced_order(5, 32)
