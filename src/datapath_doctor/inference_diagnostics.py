"""Baseline-calibrated cross-layer inference diagnostics with abstention.

The engine consumes aligned phase and subsystem measurements. It never turns
an unavailable sensor into a negative observation and requires independent
corroboration before naming a root-cause candidate. Findings are candidates,
not causal claims; intervention labels are needed to validate causality.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Iterable, Mapping


@dataclass(frozen=True)
class RobustBand:
    """A healthy reference band estimated from independent baseline trials."""

    median: float
    mad: float
    count: int
    multiplier: float = 3.5

    @classmethod
    def fit(cls, values: Iterable[float], *, multiplier: float = 3.5) -> "RobustBand":
        clean = [float(value) for value in values if math.isfinite(float(value))]
        if len(clean) < 5:
            raise ValueError("at least five finite baseline observations are required")
        if not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("multiplier must be finite and positive")
        median = statistics.median(clean)
        mad = statistics.median(abs(value - median) for value in clean)
        return cls(median=median, mad=mad, count=len(clean), multiplier=multiplier)

    def score(self, value: float) -> float | None:
        """Return robust distance from the healthy median; None if scale is zero."""
        if not math.isfinite(value):
            return None
        scale = 1.4826 * self.mad
        if scale == 0:
            return None if value == self.median else math.inf
        return abs(value - self.median) / scale

    def is_high_outlier(self, value: float) -> bool:
        score = self.score(value)
        return score is not None and value > self.median and score > self.multiplier


@dataclass(frozen=True)
class Signal:
    """One timestamp-aligned measurement with an explicit observability state."""

    value: float | None
    source: str
    status: str = "observed"  # observed | missing | unsupported
    unit: str = ""

    def __post_init__(self) -> None:
        if self.status not in {"observed", "missing", "unsupported"}:
            raise ValueError("invalid signal status")
        if self.status == "observed" and (
            self.value is None or not math.isfinite(self.value)
        ):
            raise ValueError("observed signals require a finite value")


@dataclass(frozen=True)
class InferenceTrial:
    """Aligned lifecycle phase durations and sensor observations for one trial."""

    phase_s: Mapping[str, float]
    signals: Mapping[str, Signal]
    trial_id: str = ""


@dataclass(frozen=True)
class Finding:
    category: str
    classification: str  # root_cause_candidate | contributing_factor | symptom | abstain
    confidence: str  # corroborated | partial | insufficient | unsupported
    summary: str
    evidence: Mapping[str, object] = field(default_factory=dict)


def fit_baseline(trials: Iterable[InferenceTrial], *, multiplier: float = 3.5) -> dict[str, RobustBand]:
    """Fit per-metric robust bands from healthy development trials only."""
    samples: dict[str, list[float]] = {}
    for trial in trials:
        for name, value in trial.phase_s.items():
            if math.isfinite(value):
                samples[f"phase.{name}"] = samples.get(f"phase.{name}", []) + [float(value)]
        for name, signal in trial.signals.items():
            if signal.status == "observed" and signal.value is not None:
                key = f"signal.{name}"
                samples[key] = samples.get(key, []) + [signal.value]
    return {name: RobustBand.fit(values, multiplier=multiplier)
            for name, values in samples.items() if len(values) >= 5}


def diagnose(trial: InferenceTrial, baseline: Mapping[str, RobustBand]) -> list[Finding]:
    """Evaluate general cross-layer patterns and retain abstentions explicitly."""
    def phase_outlier(name: str) -> bool:
        value = trial.phase_s.get(name)
        band = baseline.get(f"phase.{name}")
        return value is not None and band is not None and band.is_high_outlier(value)

    def signal_outlier(name: str) -> bool:
        signal = trial.signals.get(name)
        band = baseline.get(f"signal.{name}")
        return (signal is not None and signal.status == "observed" and
                signal.value is not None and band is not None and
                band.is_high_outlier(signal.value))

    def unavailable(*names: str) -> list[str]:
        return [name for name in names if name not in trial.signals or
                trial.signals[name].status != "observed"]

    findings: list[Finding] = []
    rules = (
        ("storage", "storage_read", ("storage_fetch_bytes", "io_psi_some", "device_await_ms"),
         "Storage read phase is elevated with independent I/O evidence."),
        ("storage_cache_model_load", "model_load",
         ("model_weight_read_fraction",),
         "Model-load phase is elevated with process reads proportional to model-weight size."),
        ("cpu_deserialization", "deserialize", ("process_cpu_fraction", "cpu_psi_some"),
         "Deserialization phase is elevated with independent CPU pressure evidence."),
        ("cpu_model_load", "model_load", ("cpu_psi_some_fraction",
                                            "process_runnable_wait_fraction"),
         "Model-load phase is elevated with aligned system CPU pressure evidence."),
        ("memory", "host_allocate", ("memory_psi_some", "allocation_stall_s"),
         "Host allocation phase is elevated with independent memory pressure evidence."),
        ("memory_model_load", "model_load", ("cgroup_memory_psi_some_fraction",),
         "Model-load phase is elevated with aligned cgroup memory-pressure evidence."),
        ("host_to_device", "host_to_device", ("cuda_event_transfer_s", "gpu_copy_util_fraction"),
         "Host-to-device phase is elevated with device-side transfer evidence."),
        ("compile", "compile", ("compile_cache_miss", "compile_work_s"),
         "Compilation phase is elevated with compile-cache or compiler-work evidence."),
        ("restore", "restore", ("restore_io_wait_s", "restore_storage_fetch_bytes"),
         "Restore phase is elevated with independent restore I/O evidence."),
        ("device_execution", "device_execute", ("cuda_event_device_s", "gpu_util_fraction"),
         "Device execution phase is elevated with CUDA or GPU utilization evidence."),
        ("queueing", "queue_wait", ("active_requests", "queue_depth",
                                     "outstanding_requests_ahead"),
         "Request queue wait is elevated with independent queue occupancy evidence."),
    )
    for category, phase, corroborators, summary in rules:
        elevated_phase = phase_outlier(phase)
        observed = [name for name in corroborators if signal_outlier(name)]
        missing = unavailable(*corroborators)
        if len(observed) >= 1:
            if elevated_phase:
                findings.append(Finding(category, "root_cause_candidate", "corroborated", summary,
                                        {"phase": phase, "corroborating_signals": observed,
                                         "missing_signals": missing,
                                         "warning": "candidate requires intervention-based causal validation"}))
            else:
                findings.append(Finding(category, "contributing_factor", "partial",
                                        f"Subsystem evidence is elevated without an elevated {phase} phase.",
                                        {"phase": phase, "corroborating_signals": observed,
                                         "missing_signals": missing}))
        elif elevated_phase and any(name in trial.signals and
                                    trial.signals[name].status == "observed"
                                    for name in corroborators):
            findings.append(Finding(category, "symptom", "insufficient",
                                    f"{phase} is elevated, but observed subsystem signals do not corroborate it.",
                                    {"phase": phase, "normal_or_noncorroborating_signals": list(corroborators)}))
        elif elevated_phase:
            findings.append(Finding(category, "abstain", "unsupported",
                                    f"{phase} is elevated, but its subsystem is not observable in this trial.",
                                    {"phase": phase, "unsupported_or_missing_signals": missing or list(corroborators)}))

    lifecycle = ("gpu_initialization", "model_load", "warmup", "first_token", "video_generation")
    anomalous_lifecycle = [name for name in lifecycle if phase_outlier(name)]
    if anomalous_lifecycle:
        covered = {finding.evidence.get("phase") for finding in findings}
        symptoms = [name for name in anomalous_lifecycle if name not in covered]
        if symptoms:
            findings.append(Finding("lifecycle_latency", "symptom", "insufficient",
                                    "Inference lifecycle latency is elevated without enough subsystem evidence to localize it.",
                                    {"phases": symptoms}))
    if not findings:
        findings.append(Finding("inference", "abstain", "insufficient",
                                "No calibrated cross-layer anomaly is supported by this trial.",
                                {"reason": "no phase outlier with usable corroboration"}))
    return findings

