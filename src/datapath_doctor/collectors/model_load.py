"""Opt-in instrumentation for model-weight loading operations.

The collector measures the caller-provided load function end to end. It does
not synchronize CUDA, infer that weights reached device memory, or inspect the
serialized file. The caller may attach a known payload size and a safe source
label; raw paths and exception messages are deliberately not retained.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class ModelLoadSample:
    """One timed load call; ``payload_bytes`` is supplied by the caller."""

    started_at_utc: str
    source: str
    duration_s: float
    success: bool
    payload_bytes: Optional[int] = None
    serialization_format: Optional[str] = None
    error_type: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible record without paths or error messages."""
        return asdict(self)


class ModelLoadProfiler:
    """Measure model-weight loading without requiring PyTorch or a GPU.

    ``measure_load`` wraps the full caller-selected operation, which may
    include storage reads and deserialization. It intentionally does not
    include a CUDA synchronization or claim that asynchronous device transfer
    has completed. Payload size is optional metadata, not a measured byte
    counter.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.perf_counter,
        wall_clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._clock = clock
        self._wall_clock = wall_clock
        self.samples: list[ModelLoadSample] = []

    def measure_load(
        self,
        load_fn: Callable[..., T],
        *args: Any,
        source: str,
        payload_bytes: Optional[int] = None,
        serialization_format: Optional[str] = None,
        **kwargs: Any,
    ) -> T:
        """Run ``load_fn`` and record elapsed time, including failures.

        ``source`` should be a non-sensitive label such as ``local_nvme`` or
        ``s3``. Do not pass a raw path as the label. Exceptions are re-raised;
        only their type is recorded.
        """
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source must be a non-empty, non-sensitive label")
        if payload_bytes is not None and (
            isinstance(payload_bytes, bool)
            or not isinstance(payload_bytes, int)
            or payload_bytes < 0
        ):
            raise ValueError("payload_bytes must be a non-negative integer or None")
        if serialization_format is not None and (
            not isinstance(serialization_format, str) or not serialization_format.strip()
        ):
            raise ValueError("serialization_format must be a non-empty string or None")

        start_utc = self._wall_clock().astimezone(timezone.utc).isoformat()
        start = self._clock()
        try:
            result = load_fn(*args, **kwargs)
        except Exception as exc:
            duration = max(0.0, self._clock() - start)
            self.samples.append(
                ModelLoadSample(
                    started_at_utc=start_utc,
                    source=source.strip(),
                    duration_s=duration,
                    success=False,
                    payload_bytes=payload_bytes,
                    serialization_format=serialization_format,
                    error_type=type(exc).__name__,
                )
            )
            raise

        duration = max(0.0, self._clock() - start)
        self.samples.append(
            ModelLoadSample(
                started_at_utc=start_utc,
                source=source.strip(),
                duration_s=duration,
                success=True,
                payload_bytes=payload_bytes,
                serialization_format=serialization_format,
            )
        )
        return result
