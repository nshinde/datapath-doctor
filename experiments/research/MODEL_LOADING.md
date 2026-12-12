# Model loading instrumentation

The existing ModelLoadProfiler API remains unchanged. The new
ModelLoadPhaseProfiler is an opt-in, bounded, sequential collector. Instrument
only boundaries the application actually controls. A phase is not a diagnosis.

```python
from datapath_doctor.collectors.model_load_phases import ModelLoadPhaseProfiler

profiler = ModelLoadPhaseProfiler(max_samples=100)
data = profiler.measure("storage_read", lambda: read_weights())
weights = profiler.measure("deserialize", lambda: deserialize(data))
# Example for a caller-controlled CUDA stream; synchronize before the
# measured phase if earlier queued work must not contribute to the wait.
stream.synchronize()
gpu_weights = profiler.measure(
    "host_to_device", lambda: move_on_stream(weights, stream),
    wait_for_completion=stream.synchronize,
)
records = [sample.to_dict() for sample in profiler.samples]
```

The illustrative functions above are application hooks, not built-in functions.
Host time measures caller return. Completion wait measures the callback, not a
CUDA event or proof of physical transfer. Use CUDA events and stream-scoped
measurements for device timing in a later benchmark. Synchronization perturbs
overlap; compare instrumented and uninstrumented baselines. Payload metadata is
not a physical byte counter. Lazy mmap faults may occur in later phases. Do not
sum phases across workers or concurrent streams as wall-clock latency.

Monotonic timestamps have a process-local reference; do not compare them
directly across hosts. Retain per-run records before eviction and report
dropped_samples. Failed phases record exception class, not message or path.
A single profiler is intended for one sequential worker or session.

No real GPU result is claimed by this increment. Tests use a deterministic
clock or CPU-only calls. The benchmark runner, evidence validator, independent
ground truth, diagnostic rules and GPU validation are separate milestones.
