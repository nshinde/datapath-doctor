from experiments.research.run_compile_cache_cohort import balanced_order, cache_snapshot


def test_compile_cache_order_balances_baseline_and_keeps_cold_before_warm():
    order = balanced_order(5, 73021)
    assert order == balanced_order(5, 73021)
    assert len(order) == 15
    for block in range(1, 6):
        current = [condition for run_block, condition in order if run_block == block]
        assert set(current) == {"baseline", "cold", "warm"}
        assert current.index("cold") < current.index("warm")


def test_cache_snapshot_records_files_and_stable_tree_digest(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "kernel.bin").write_bytes(b"compiled kernel")
    (cache / "metadata.json").write_text('{"version": 1}')
    first = cache_snapshot(cache)
    second = cache_snapshot(cache)
    assert first == second
    assert first["file_count"] == 2
    assert first["bytes"] == len(b"compiled kernel") + len('{"version": 1}')
    assert first["tree_sha256"]
