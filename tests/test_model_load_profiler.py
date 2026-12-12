from datetime import datetime, timezone

import pytest

from datapath_doctor.collectors import ModelLoadProfiler, ModelLoadSample


class FakeClock:
    def __init__(self):
        self.value = 10.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


def test_measure_load_records_timing_and_returns_result():
    clock = FakeClock()
    profiler = ModelLoadProfiler(
        clock=clock,
        wall_clock=lambda: datetime(2026, 1, 2, tzinfo=timezone.utc),
    )

    def load(name, *, device):
        clock.advance(0.25)
        return {"name": name, "device": device}

    result = profiler.measure_load(
        load,
        "weights",
        device="cpu",
        source="local_nvme",
        payload_bytes=4096,
        serialization_format="safetensors",
    )

    assert result == {"name": "weights", "device": "cpu"}
    assert profiler.samples == [
        ModelLoadSample(
            started_at_utc="2026-01-02T00:00:00+00:00",
            source="local_nvme",
            duration_s=pytest.approx(0.25),
            success=True,
            payload_bytes=4096,
            serialization_format="safetensors",
        )
    ]
    assert "path" not in profiler.samples[0].to_dict()


def test_load_failure_is_recorded_and_original_exception_reraised():
    clock = FakeClock()
    profiler = ModelLoadProfiler(clock=clock)

    def fail():
        clock.advance(0.1)
        raise OSError("sensitive path should not be stored")

    with pytest.raises(OSError, match="sensitive path"):
        profiler.measure_load(fail, source="remote_store")

    sample = profiler.samples[0]
    assert sample.success is False
    assert sample.error_type == "OSError"
    assert sample.duration_s == pytest.approx(0.1)
    assert "sensitive path" not in str(sample.to_dict())


@pytest.mark.parametrize("source", ["", "   ", None])
def test_invalid_source_is_rejected_before_call(source):
    profiler = ModelLoadProfiler()
    called = False

    def load():
        nonlocal called
        called = True

    with pytest.raises(ValueError, match="source"):
        profiler.measure_load(load, source=source)

    assert not called
    assert profiler.samples == []


@pytest.mark.parametrize("payload_bytes", [-1, 1.5, True, "10"])
def test_invalid_payload_size_is_rejected(payload_bytes):
    profiler = ModelLoadProfiler()
    with pytest.raises(ValueError, match="payload_bytes"):
        profiler.measure_load(lambda: None, source="local", payload_bytes=payload_bytes)
    assert profiler.samples == []


@pytest.mark.parametrize("serialization_format", ["", "   ", 1])
def test_invalid_format_is_rejected(serialization_format):
    profiler = ModelLoadProfiler()
    with pytest.raises(ValueError, match="serialization_format"):
        profiler.measure_load(
            lambda: None,
            source="local",
            serialization_format=serialization_format,
        )
    assert profiler.samples == []
