"""Workload- and host-specific calibration with healthy-probe-only updates.

Profiles are selected by an exact workload context. The bank never learns
from a diagnostic decision: a trusted caller must explicitly attest each
calibration probe as healthy before it can enter the rolling baseline.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Mapping

from datapath_doctor.inference_diagnostics import (
    Finding, InferenceTrial, RobustBand, diagnose, fit_baseline,
)


@dataclass(frozen=True)
class WorkloadContext:
    """Exact calibration stratum; signatures should encode material runtime inputs."""

    model_id: str
    model_revision: str
    dtype: str
    workload_kind: str
    workload_signature: str
    host_signature: str
    software_signature: str

    def __post_init__(self) -> None:
        for name in ("model_id", "model_revision", "dtype", "workload_kind",
                     "workload_signature", "host_signature", "software_signature"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")

    @property
    def key(self) -> str:
        payload = json.dumps({
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "dtype": self.dtype,
            "workload_kind": self.workload_kind,
            "workload_signature": self.workload_signature,
            "host_signature": self.host_signature,
            "software_signature": self.software_signature,
        }, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class VerifiedHealthyProbe:
    """A measurement admitted by an independent healthy-probe attestation."""

    probe_id: str
    context: WorkloadContext
    trial: InferenceTrial
    sequence: int
    observed_at_s: float
    evidence_source: str
    evidence_ref: str

    def __post_init__(self) -> None:
        for name in ("probe_id", "evidence_source", "evidence_ref"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must be nonempty")
        if self.sequence < 0:
            raise ValueError("sequence must be nonnegative")
        if not math.isfinite(self.observed_at_s):
            raise ValueError("observed_at_s must be finite")


@dataclass(frozen=True)
class CalibrationProfile:
    context: WorkloadContext
    version: int
    bands: Mapping[str, RobustBand]
    probe_ids: tuple[str, ...]
    first_sequence: int
    last_sequence: int
    fitted_at_s: float


@dataclass(frozen=True)
class CalibrationDecision:
    profile_version: int | None
    findings: tuple[Finding, ...]
    abstained: bool
    reason: str | None = None


class WorkloadCalibrationBank:
    """Bounded rolling profiles updated only by attested healthy probes.

    The exact context key prevents pooling across model revisions, input or
    serving signatures, hardware, or software. There is deliberately no
    fallback to a neighboring model size or host. Callers should provision a
    separate healthy canary for each context they want to diagnose.
    """

    def __init__(self, *, minimum_probes: int = 5, window_size: int = 30,
                 max_profile_age_s: float | None = 86400.0,
                 multiplier: float = 3.5) -> None:
        if minimum_probes < 5:
            raise ValueError("minimum_probes must be at least five")
        if window_size < minimum_probes:
            raise ValueError("window_size must be at least minimum_probes")
        if max_profile_age_s is not None and (
            not math.isfinite(max_profile_age_s) or max_profile_age_s <= 0
        ):
            raise ValueError("max_profile_age_s must be finite and positive or None")
        if not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("multiplier must be finite and positive")
        self.minimum_probes = minimum_probes
        self.window_size = window_size
        self.max_profile_age_s = max_profile_age_s
        self.multiplier = multiplier
        self._probes: dict[str, list[VerifiedHealthyProbe]] = {}
        self._profiles: dict[str, CalibrationProfile] = {}
        self._seen_ids: dict[str, set[str]] = {}
        self._versions: dict[str, int] = {}

    def add_verified_healthy_probe(self, probe: VerifiedHealthyProbe) -> CalibrationProfile | None:
        """Append a chronological, externally attested healthy probe.

        Fault labels and engine predictions are not accepted by this API.
        A profile is unavailable until enough same-context probes provide at
        least one fully observed metric band.
        """
        key = probe.context.key
        seen = self._seen_ids.setdefault(key, set())
        if probe.probe_id in seen:
            raise ValueError("duplicate probe_id for calibration context")
        history = self._probes.setdefault(key, [])
        if history:
            last = history[-1]
            if probe.sequence <= last.sequence:
                raise ValueError("probe sequence must increase; future or repeated observations are rejected")
            if probe.observed_at_s <= last.observed_at_s:
                raise ValueError("probe timestamp must increase within a context")
        seen.add(probe.probe_id)
        history.append(probe)
        if len(history) > self.window_size:
            del history[:-self.window_size]
        if len(history) < self.minimum_probes:
            return None

        bands = fit_baseline((item.trial for item in history), multiplier=self.multiplier)
        if not bands:
            return None
        version = self._versions.get(key, 0) + 1
        profile = CalibrationProfile(
            context=probe.context,
            version=version,
            bands=bands,
            probe_ids=tuple(item.probe_id for item in history),
            first_sequence=history[0].sequence,
            last_sequence=history[-1].sequence,
            fitted_at_s=probe.observed_at_s,
        )
        self._profiles[key] = profile
        self._versions[key] = version
        return profile

    def get_profile(self, context: WorkloadContext, *, now_s: float | None = None) -> CalibrationProfile | None:
        """Return a fresh profile for an exact context, never a cross-context fallback."""
        profile = self._profiles.get(context.key)
        if profile is None:
            return None
        if self.max_profile_age_s is not None and now_s is None:
            return None
        if now_s is not None:
            if not math.isfinite(now_s):
                raise ValueError("now_s must be finite")
            if now_s < profile.fitted_at_s:
                return None
            if (self.max_profile_age_s is not None and
                    now_s - profile.fitted_at_s > self.max_profile_age_s):
                return None
        return profile

    def diagnose(self, trial: InferenceTrial, context: WorkloadContext, *,
                 now_s: float | None = None) -> CalibrationDecision:
        profile = self.get_profile(context, now_s=now_s)
        if profile is None:
            reason = ("profile_missing_or_stale" if context.key in self._profiles
                      else "no_exact_context_profile")
            finding = Finding(
                "calibration_health", "abstain", "insufficient",
                "No fresh healthy calibration profile matches this exact workload and host context.",
                {"context_key": context.key, "reason": reason},
            )
            return CalibrationDecision(None, (finding,), True, reason)
        findings = tuple(diagnose(trial, profile.bands))
        return CalibrationDecision(profile.version, findings, False)
