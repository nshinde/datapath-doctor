from experiments.research.run_memory_allocation_cohort import (
    HELPER_MAX_SECONDS,
    MAX_ALLOCATION_BYTES,
    balanced_order,
    cgroup_snapshot,
    memory_helper_script,
    model_cli_args,
    verified_helper_rss,
)


def test_memory_allocation_order_is_balanced_and_reproducible():
    order = balanced_order(5, 8103)
    assert order == balanced_order(5, 8103)
    assert len(order) == 15
    for block in range(1, 6):
        assert {condition for current, condition in order if current == block} == {
            "baseline", "fault", "recovery",
        }


def test_memory_fault_bounds_allocation_and_helper_lifetime():
    assert MAX_ALLOCATION_BYTES == 5 * 1024**3
    assert HELPER_MAX_SECONDS == 30
    script = memory_helper_script()
    assert "size=5*1024**3" in script
    assert "deadline=time.monotonic()+30" in script
    assert "time.sleep(max(0,deadline-time.monotonic()))" in script


def test_cgroup_snapshot_preserves_unlimited_limits_and_events(tmp_path):
    (tmp_path / "memory.current").write_text("4096\n")
    (tmp_path / "memory.high").write_text("max\n")
    (tmp_path / "memory.max").write_text("max\n")
    (tmp_path / "memory.swap.max").write_text("0\n")
    (tmp_path / "memory.pressure").write_text("some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
    (tmp_path / "memory.events").write_text("high 0\nmax 0\noom 0\n")
    snapshot = cgroup_snapshot(tmp_path)
    assert snapshot["memory_current"] == 4096
    assert snapshot["memory_high"] == "max"
    assert snapshot["memory_max"] == "max"
    assert snapshot["memory_swap_max"] == 0
    assert snapshot["memory_events"] == {"high": 0, "max": 0, "oom": 0}


def test_helper_self_rss_remains_valid_after_bounded_helper_exits():
    rss = MAX_ALLOCATION_BYTES
    observed, verified = verified_helper_rss(None, {"vmrss_bytes": rss}, "fault")
    assert observed == rss
    assert verified is True


def test_memory_cohort_default_model_preserves_existing_0_5b_workload():
    assert model_cli_args("/models/qwen", "Qwen/Qwen2.5-0.5B", "rev", "auth") == [
        "--model-dir", "/models/qwen", "--model", "Qwen/Qwen2.5-0.5B",
        "--model-revision", "rev", "--device", "cuda:0", "--dtype", "float16",
        "--budget-authorization", "auth",
    ]
    assert model_cli_args("/models/qwen", "Qwen/Qwen2.5-7B", "rev", "auth")[3] == "Qwen/Qwen2.5-7B"
