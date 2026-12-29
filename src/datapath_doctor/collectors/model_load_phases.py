"""Bounded, opt-in timing of explicitly instrumented model-loading phases.

Host return is not device completion. An optional caller-supplied completion
callback is timed separately; the caller owns stream/device selection and
must isolate earlier queued work if attributing the wait to this phase.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional, TypeVar

T = TypeVar("T")
PHASES = frozenset({
    "storage_read", "deserialize", "host_allocate", "host_to_device",
    "device_to_device", "initialize", "compile", "warmup",
    "snapshot", "restore", "tokenizer_load", "model_load",
    "input_prepare", "first_token", "video_generation", "artifact_encode", "other",
})


@dataclass(frozen=True)
class ModelLoadPhaseSample:
    sequence: int
    phase: str
    started_monotonic_s: float
    host_duration_s: float
    completion_wait_s: Optional[float]
    total_duration_s: float
    payload_bytes: Optional[int]
    success: bool
    completion_callback_succeeded: bool
    error_type: Optional[str]
    failed_stage: Optional[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelLoadPhaseProfiler:
    """Time sequential, non-overlapping phases in one process/thread.

    This object is deliberately not a concurrent trace collector. Create one
    per worker or session. Samples are bounded; dropped_samples counts
    evictions. Payload bytes are metadata, not physical I/O counters.
    """

    def __init__(
        self, *, max_samples: int = 1024,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1:
            raise ValueError("max_samples must be a positive integer")
        self._samples: deque[ModelLoadPhaseSample] = deque(maxlen=max_samples)
        self._clock = clock
        self._capacity = max_samples
        self._active = False
        self._sequence = 0
        self.dropped_samples = 0

    @property
    def samples(self) -> tuple[ModelLoadPhaseSample, ...]:
        return tuple(self._samples)

    def measure(
        self, phase: str, operation: Callable[[], T], *,
        payload_bytes: Optional[int] = None,
        wait_for_completion: Optional[Callable[[], None]] = None,
    ) -> T:
        """Return the operation result; record timing and re-raise failures.

        The callback is never implicit and is called only after host success.
        A successful callback establishes only that the specified callback
        returned, not that all GPU work or storage I/O completed.
        """
        if not isinstance(phase, str) or phase not in PHASES:
            raise ValueError("unknown model loading phase")
        if payload_bytes is not None and (
            isinstance(payload_bytes, bool) or not isinstance(payload_bytes, int)
            or payload_bytes < 0
        ):
            raise ValueError("payload_bytes must be a non-negative integer")
        if not callable(operation) or (
            wait_for_completion is not None and not callable(wait_for_completion)
        ):
            raise TypeError("operation and completion callback must be callable")
        if self._active:
            raise RuntimeError("nested phases are not supported")
        start = self._clock()
        self._active = True
        host_end = None
        completion_end = None
        success = False
        completion_succeeded = False
        error_type = None
        failed_stage = None
        try:
            result = operation()
            host_end = self._clock()
            if wait_for_completion is not None:
                wait_for_completion()
                completion_end = self._clock()
                completion_succeeded = True
            success = True
            return result
        except BaseException as exc:
            error_type = type(exc).__name__
            failed_stage = "operation" if host_end is None else "completion"
            raise
        finally:
            try:
                end = completion_end if completion_end is not None else (
                    host_end if success and host_end is not None else self._clock()
                )
                host = end if host_end is None else host_end
                wait = None
                if wait_for_completion is not None and host_end is not None:
                    wait = max(0.0, end - host)
                if len(self._samples) == self._capacity:
                    self.dropped_samples += 1
                self._samples.append(ModelLoadPhaseSample(
                    sequence=self._sequence, phase=phase,
                    started_monotonic_s=start,
                    host_duration_s=max(0.0, host - start),
                    completion_wait_s=wait,
                    total_duration_s=max(0.0, end - start),
                    payload_bytes=payload_bytes, success=success,
                    completion_callback_succeeded=completion_succeeded,
                    error_type=error_type, failed_stage=failed_stage,
                ))
                self._sequence += 1
            finally:
                self._active = False
