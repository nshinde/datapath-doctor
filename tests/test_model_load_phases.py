import pytest

from datapath_doctor.collectors.model_load_phases import ModelLoadPhaseProfiler


class Clock:
    def __init__(self):
        self.now = 10.0

    def __call__(self):
        return self.now

    def step(self, seconds):
        self.now += seconds


def test_host_and_explicit_completion_are_separate():
    clock = Clock()
    profiler = ModelLoadPhaseProfiler(clock=clock)
    def submit():
        clock.step(0.25)
        return "tensor"
    def wait():
        clock.step(0.75)
    assert profiler.measure("host_to_device", submit, payload_bytes=1024,
                            wait_for_completion=wait) == "tensor"
    sample = profiler.samples[0]
    assert sample.host_duration_s == 0.25
    assert sample.completion_wait_s == 0.75
    assert sample.total_duration_s == 1.0
    assert sample.completion_callback_succeeded
    assert sample.success and sample.failed_stage is None
    assert sample.payload_bytes == 1024


def test_no_callback_does_not_claim_completion():
    clock = Clock()
    profiler = ModelLoadPhaseProfiler(clock=clock)
    profiler.measure("storage_read", lambda: clock.step(0.5))
    sample = profiler.samples[0]
    assert sample.host_duration_s == sample.total_duration_s == 0.5
    assert sample.completion_wait_s is None
    assert not sample.completion_callback_succeeded


@pytest.mark.parametrize("stage", ["operation", "completion"])
def test_failure_is_recorded_and_original_exception_propagates(stage):
    clock = Clock()
    profiler = ModelLoadPhaseProfiler(clock=clock)
    error = OSError("sensitive detail")
    def operation():
        clock.step(0.25)
        if stage == "operation":
            raise error
    def wait():
        clock.step(0.5)
        raise error
    with pytest.raises(OSError) as caught:
        profiler.measure("restore", operation, wait_for_completion=wait)
    assert caught.value is error
    sample = profiler.samples[0]
    assert not sample.success
    assert sample.failed_stage == stage
    assert sample.error_type == "OSError"
    assert sample.completion_wait_s == (None if stage == "operation" else 0.5)
    assert "sensitive detail" not in str(sample.to_dict())
    profiler.measure("restore", lambda: None)
    assert profiler.samples[-1].success


def test_bounded_retention_and_sequence():
    profiler = ModelLoadPhaseProfiler(max_samples=2)
    for _ in range(5):
        profiler.measure("warmup", lambda: None)
    assert [s.sequence for s in profiler.samples] == [3, 4]
    assert profiler.dropped_samples == 3


def test_nested_operation_rejected_and_profiler_recovers():
    profiler = ModelLoadPhaseProfiler()
    with pytest.raises(RuntimeError, match="nested"):
        profiler.measure("restore", lambda: profiler.measure("warmup", lambda: None))
    assert len(profiler.samples) == 1
    assert not profiler.samples[0].success
    profiler.measure("warmup", lambda: None)
    assert profiler.samples[-1].success


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_capacity(limit):
    with pytest.raises(ValueError):
        ModelLoadPhaseProfiler(max_samples=limit)


@pytest.mark.parametrize("payload", [-1, True, 1.5, "1"])
def test_invalid_payload(payload):
    profiler = ModelLoadPhaseProfiler()
    with pytest.raises(ValueError):
        profiler.measure("storage_read", lambda: None, payload_bytes=payload)
    assert profiler.samples == ()


def test_invalid_phase_or_callback():
    profiler = ModelLoadPhaseProfiler()
    with pytest.raises(ValueError):
        profiler.measure("unrecognized", lambda: None)
    with pytest.raises(TypeError):
        profiler.measure("warmup", lambda: None, wait_for_completion=1)
    assert profiler.samples == ()


@pytest.mark.parametrize("phase", ["tokenizer_load", "model_load", "input_prepare",
                                  "first_token", "video_generation", "artifact_encode"])
def test_inference_startup_stages_are_instrumentable(phase):
    profiler = ModelLoadPhaseProfiler()
    profiler.measure(phase, lambda: None)
    assert profiler.samples[0].phase == phase
    assert profiler.samples[0].success
