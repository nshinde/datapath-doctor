"""Compare repeated, verified explicit-read checkpoint-loading observations.

This is an offline phase-regression detector, not a root-cause classifier.
Caller-selected cohorts are not proof of fault injection or causal isolation.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

from datapath_doctor.experiment_evidence import EvidenceError, validate_record

WORKLOAD = "explicit_read_safetensors_checkpoint"
PHASES = {
    "cpu": ("storage_read", "deserialize"),
    "cuda:0": ("storage_read", "deserialize", "initialize", "host_to_device"),
}


def _duration(value):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        raise EvidenceError("phase duration must be finite and nonnegative")
    return float(value)


def _read_run(path: Path, schema: dict):
    record = json.loads(path.read_text(encoding="utf-8"))
    validate_record(record, schema, path.parent)
    if record["status"] != "completed":
        raise EvidenceError("only completed runs can be compared")
    if record["experiment_type"] in {"synthetic", "simulation"}:
        raise EvidenceError("synthetic and simulated runs are not observations")
    if record["source"].get("dirty") is not False:
        raise EvidenceError("comparison requires a clean, recorded source commit")
    workload = record["workload"]
    if workload["name"] != WORKLOAD:
        raise EvidenceError("unsupported comparison workload")
    params = workload.get("parameters", {})
    device = params.get("device")
    if device not in PHASES:
        raise EvidenceError("unsupported device")
    raw_artifacts = [a for a in record["artifacts"] if a["role"] == "raw_output"]
    if len(raw_artifacts) != 1 or raw_artifacts[0]["path"] != "raw.json":
        raise EvidenceError("expected exactly one checkpoint runner raw.json")
    raw = json.loads((path.parent / "raw.json").read_text(encoding="utf-8"))
    if (raw.get("checkpoint_sha256") != params.get("expected_sha256")
            or not raw.get("checkpoint_sha256")):
        raise EvidenceError("checkpoint identity does not match manifest")
    if raw.get("error_type") is not None or raw.get("dropped_samples") != 0:
        raise EvidenceError("incomplete phase observations")
    for name in ("checkpoint_bytes", "tensor_count", "tensor_bytes"):
        value = raw.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise EvidenceError(f"invalid {name}")
    samples = raw.get("phases", [])
    if (not isinstance(samples, list)
            or not all(isinstance(s, dict) for s in samples)
            or tuple(s.get("phase") for s in samples) != PHASES[device]
            or [s.get("sequence") for s in samples] != list(range(len(samples)))):
        raise EvidenceError("unexpected or incomplete phase sequence")
    durations = {}
    for sample in samples:
        if sample.get("success") is not True or sample.get("error_type") is not None:
            raise EvidenceError("failed phase observation")
        duration = _duration(sample.get("total_duration_s"))
        host = _duration(sample.get("host_duration_s"))
        wait = sample.get("completion_wait_s")
        if sample["phase"] == "host_to_device" and (
            wait is None or sample.get("completion_callback_succeeded") is not True
        ):
            raise EvidenceError("host-to-device completion callback missing")
        if not math.isclose(duration, host + (0 if wait is None else _duration(wait)),
                            abs_tol=1e-7, rel_tol=1e-6):
            raise EvidenceError("inconsistent phase durations")
        durations[sample["phase"]] = duration
    metrics = record.get("metrics", [])
    if len(metrics) != len(durations):
        raise EvidenceError("missing or extra phase metrics")
    for phase, value in durations.items():
        matching = [m for m in metrics if m["name"] == phase + "_wall_time"]
        if (len(matching) != 1 or matching[0]["unit"] != "s"
                or matching[0]["measurement_kind"] != "software_measurement"
                or matching[0].get("sample_count") != 1
                or not math.isclose(_duration(matching[0]["value"]), value,
                                    abs_tol=1e-9, rel_tol=1e-9)):
            raise EvidenceError("manifest metric does not match raw phase")
    # Matching the recorded configuration is necessary, but cannot establish
    # identical physical hosts, cache residency, or an isolated intervention.
    key = {
        "source": record["source"],
        "environment": record["environment"],
        "model": workload.get("model"),
        "model_provenance": workload.get("model_provenance"),
        "parameters": params,
        "checkpoint_bytes": raw["checkpoint_bytes"],
        "tensor_count": raw["tensor_count"],
        "tensor_bytes": raw["tensor_bytes"],
    }
    if not key["model"] or not key["model_provenance"]:
        raise EvidenceError("missing model identity or provenance")
    return {
        "run_id": record["run_id"],
        "raw_sha256": raw_artifacts[0]["sha256"],
        "key": key,
        "durations": durations,
    }


def _summary(values):
    center = median(values)
    return {
        "count": len(values),
        "median_s": center,
        "mad_s": median(abs(v - center) for v in values),
        "min_s": min(values),
        "max_s": max(values),
    }


def summarize_runs(runs, schema, *, min_trials=5):
    """Validate and summarize one repeated cohort without making a comparison.

    This is useful for a baseline-only pilot. It reports descriptive
    phase-level software measurements and provenance, with no diagnostic or
    root-cause label.
    """
    if isinstance(min_trials, bool) or not isinstance(min_trials, int) or min_trials < 2:
        raise ValueError("min_trials must be an integer of at least 2")
    observations = [_read_run(Path(path), schema) for path in runs]
    if len(observations) < min_trials:
        raise EvidenceError(f"need at least {min_trials} runs in cohort")
    if len({run["run_id"] for run in observations}) != len(observations):
        raise EvidenceError("duplicate run ID in cohort")
    if any(run["key"] != observations[0]["key"] for run in observations):
        raise EvidenceError("recorded configuration differs across runs")
    phases = {
        phase: _summary([run["durations"][phase] for run in observations])
        for phase in observations[0]["durations"]
    }
    return {
        "analysis_version": "1.0",
        "measurement_kind": "software_measurement",
        "configuration": observations[0]["key"],
        "sample_count": len(observations),
        "runs": [{"run_id": run["run_id"], "raw_sha256": run["raw_sha256"]}
                 for run in observations],
        "phases": phases,
        "root_cause": None,
        "limitations": [
            "One recorded cohort; no comparison or intervention is implied.",
            "Software wall-clock phases are not hardware counters.",
            "Sequential checkpoint shard phases are not end-to-end inference latency.",
        ],
    }


def compare_runs(baseline, candidate, schema, *, min_trials=5,
                 min_ratio=1.2, min_delta_s=0.01):
    """Return descriptive phase regressions, with exact run provenance.

    No p-values, confidence levels, hardware bottleneck verdicts, or inferred
    fault labels are emitted. Thresholds are caller-configurable heuristics.
    """
    if (isinstance(min_trials, bool) or not isinstance(min_trials, int)
            or min_trials < 2 or _duration(min_ratio) <= 1
            or _duration(min_delta_s) <= 0):
        raise ValueError("require at least two trials, ratio > 1 and positive delta")
    before = [_read_run(Path(p), schema) for p in baseline]
    after = [_read_run(Path(p), schema) for p in candidate]
    if len(before) < min_trials or len(after) < min_trials:
        raise EvidenceError(f"need at least {min_trials} runs per cohort")
    all_runs = before + after
    if len({r["run_id"] for r in all_runs}) != len(all_runs):
        raise EvidenceError("duplicate run ID across cohorts")
    if any(r["key"] != before[0]["key"] for r in all_runs):
        raise EvidenceError("recorded configuration differs across runs")
    rows = []
    for phase in before[0]["durations"]:
        a = _summary([r["durations"][phase] for r in before])
        b = _summary([r["durations"][phase] for r in after])
        delta = b["median_s"] - a["median_s"]
        ratio = b["median_s"] / a["median_s"] if a["median_s"] > 0 else None
        if ratio is None:
            status = "insufficient_baseline_resolution"
        elif delta >= min_delta_s and ratio >= min_ratio:
            status = "phase_regression_observed"
        else:
            status = "no_phase_regression_at_threshold"
        rows.append({"phase": phase, "baseline": a, "candidate": b,
                     "median_delta_s": delta, "median_ratio": ratio, "status": status})
    def provenance(group):
        return [{k: r[k] for k in ("run_id", "raw_sha256")} for r in group]
    return {
        "analysis_version": "1.0",
        "measurement_kind": "software_measurement",
        "configuration": before[0]["key"],
        "thresholds": {"min_trials": min_trials, "min_ratio": min_ratio,
                       "min_delta_s": min_delta_s},
        "baseline": provenance(before),
        "candidate": provenance(after),
        "phases": rows,
        "root_cause": None,
        "limitations": [
            "Caller-selected cohorts; no proof of intervention or ground truth.",
            "Matching recorded metadata does not verify cache, topology, or isolation.",
            "Host-phase timing is not a hardware counter or GPU execution duration.",
            "Descriptive median/MAD and heuristic flags; not statistical significance.",
            "Sequential checkpoint shard phases, not end-to-end inference or a concurrent critical path.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", required=True, type=Path)
    parser.add_argument("--baseline", required=True, nargs="+", type=Path)
    parser.add_argument("--candidate", nargs="+", type=Path,
                        help="Optional second cohort; omit for a baseline summary")
    parser.add_argument("--min-trials", type=int, default=5)
    parser.add_argument("--min-ratio", type=float, default=1.2)
    parser.add_argument("--min-delta-s", type=float, default=0.01)
    args = parser.parse_args(argv)
    try:
        schema = json.loads(args.schema.read_text(encoding="utf-8"))
        if args.candidate is None:
            result = summarize_runs(args.baseline, schema, min_trials=args.min_trials)
        else:
            result = compare_runs(args.baseline, args.candidate, schema,
                                  min_trials=args.min_trials, min_ratio=args.min_ratio,
                                  min_delta_s=args.min_delta_s)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, f"Cannot compare evidence: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
