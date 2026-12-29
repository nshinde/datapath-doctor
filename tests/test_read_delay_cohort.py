from experiments.research.run_read_delay_cohort import (
    CHUNK_BYTES,
    DELAY_MS,
    _as_bytes,
    balanced_order,
    distribution,
)


def test_read_delay_pilot_uses_bounded_chunk_and_delay_values():
    assert CHUNK_BYTES == 8 * 1024**2
    assert DELAY_MS == 25
    assert CHUNK_BYTES * 128 == 1024**3


def test_read_delay_cohort_order_is_balanced_and_seeded():
    order = balanced_order(5, 9517)
    assert order == balanced_order(5, 9517)
    assert len(order) == 15
    for block in range(1, 6):
        assert {condition for current, condition in order if current == block} == {
            "baseline", "fault", "recovery",
        }


def test_timeout_logs_accept_text_or_bytes():
    assert _as_bytes("partial") == b"partial"
    assert _as_bytes(b"partial") == b"partial"
    assert _as_bytes(None) == b""


def test_read_delay_distribution_reports_spread():
    result = distribution([1.0, 2.0, 3.0])
    assert result == {"count": 3, "median": 2.0, "mad": 1.0,
                      "min": 1.0, "max": 3.0}
