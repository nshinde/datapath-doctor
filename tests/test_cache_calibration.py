from experiments.research.cache_calibration import (
    parse_process_io,
    verified_cold,
    verified_warm,
)


def test_parse_process_io_uses_only_present_proc_counters():
    counters = parse_process_io("rchar: 10\nsyscr: 2\nread_bytes: 4096\n")
    assert counters == {"rchar": 10, "syscr": 2, "read_bytes": 4096}


def test_cold_requires_advice_residency_transition_and_fetch_accounting():
    after_advice = {"fraction": 0.0}
    cold = {
        "residency_after": {"fraction": 1.0},
        "process_io_delta": {"read_bytes": 8192},
    }
    assert verified_cold(after_advice, cold, 8192)
    cold["process_io_delta"]["read_bytes"] = 0
    assert not verified_cold(after_advice, cold, 8192)
    assert not verified_cold({"fraction": 1.0}, cold, 8192)


def test_zero_mincore_residency_alone_never_verifies_cold():
    assert not verified_cold(
        {"fraction": 0.0},
        {"residency_after": {"fraction": 0.0},
         "process_io_delta": {"read_bytes": 8192}},
        8192,
    )


def test_warm_requires_residency_and_negligible_fetch_accounting():
    warm = {
        "residency_before": {"fraction": 1.0},
        "process_io_delta": {"read_bytes": 0, "rchar": 8192},
    }
    assert verified_warm(warm, 8192)
    warm["process_io_delta"]["read_bytes"] = 8192
    assert not verified_warm(warm, 8192)

