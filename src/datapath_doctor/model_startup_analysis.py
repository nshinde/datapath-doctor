"""Validate and summarize repeated public-model startup observations."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

from datapath_doctor.experiment_evidence import EvidenceError, validate_record

WORKLOAD = "public_model_startup_first_token"
PHASES = (
    "tokenizer_load", "model_load", "initialize", "host_to_device",
    "input_prepare", "warmup", "input_prepare", "first_token",
)
PHASE_LABELS = (
    "tokenizer_load", "model_load", "initialize", "host_to_device",
    "input_prepare_before_warmup", "warmup",
    "input_prepare_before_first_token", "first_token",
)


def _number(value, name):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        raise EvidenceError(f"invalid {name}")
    return float(value)


def _read_run(path, schema):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_record(record, schema, Path(path).parent)
    if record["status"] != "completed" or record["experiment_type"] != "performance":
        raise EvidenceError("only completed performance observations are eligible")
    if record["source"].get("dirty") is not False:
        raise EvidenceError("summary requires a clean recorded source commit")
    workload = record["workload"]
    if workload["name"] != WORKLOAD:
        raise EvidenceError("unsupported model startup workload")
    artifacts = [item for item in record["artifacts"] if item["role"] == "raw_output"]
    if len(artifacts) != 1 or artifacts[0]["path"] != "raw.json":
        raise EvidenceError("expected exactly one raw.json artifact")
    raw = json.loads((Path(path).parent / "raw.json").read_text(encoding="utf-8"))
    if raw.get("error_type") is not None or raw.get("dropped_samples") != 0:
        raise EvidenceError("incomplete model startup observation")
    samples = raw.get("phases")
    if (not isinstance(samples, list)
            or tuple(sample.get("phase") for sample in samples) != PHASES
            or [sample.get("sequence") for sample in samples] != list(range(len(PHASES)))):
        raise EvidenceError("unexpected or incomplete startup phase sequence")
    durations = {}
    for label, sample in zip(PHASE_LABELS, samples):
        if sample.get("success") is not True or sample.get("error_type") is not None:
            raise EvidenceError("failed startup phase observation")
        total = _number(sample.get("total_duration_s"), "phase duration")
        host = _number(sample.get("host_duration_s"), "phase host duration")
        wait = sample.get("completion_wait_s")
        if sample["phase"] in {"host_to_device", "warmup", "first_token"}:
            if wait is None or sample.get("completion_callback_succeeded") is not True:
                raise EvidenceError("required CUDA completion callback missing")
        expected = host + (0 if wait is None else _number(wait, "completion wait"))
        if not math.isclose(total, expected, abs_tol=1e-7, rel_tol=1e-6):
            raise EvidenceError("inconsistent phase timing fields")
        durations[label] = total
    if raw.get("output_tokens") != 1 or raw.get("input_tokens", 0) < 1:
        raise EvidenceError("first-token completion is missing")
    latency = _number(raw.get("first_token_latency_s"), "first-token latency")
    if latency < durations["first_token"]:
        raise EvidenceError("end-to-end first-token latency shorter than generation phase")
    metrics = record.get("metrics", [])
    for name, value in [*zip((s["phase"] + "_wall_time" for s in samples),
                             (durations[label] for label in PHASE_LABELS)),
                        ("first_token_latency", latency)]:
        match = [m for m in metrics if m["name"] == name and m["unit"] == "s"
                 and m["measurement_kind"] == "software_measurement"
                 and m.get("sample_count") == 1 and math.isclose(
                     _number(m["value"], "manifest metric"), value,
                     abs_tol=1e-9, rel_tol=1e-9)]
        if not match:
            raise EvidenceError("manifest metric does not match raw observation")
    if not raw.get("model_files") or any(
        not isinstance(item.get("sha256"), str) or len(item["sha256"]) != 64
        for item in raw["model_files"]
    ):
        raise EvidenceError("missing model file provenance")
    key = {"source": record["source"], "environment": record["environment"],
           "model": workload.get("model"), "model_provenance": workload.get("model_provenance"),
           "parameters": workload.get("parameters"), "model_files": raw["model_files"]}
    if not key["model"] or not key["model_provenance"]:
        raise EvidenceError("missing model identity or revision")
    return {"run_id": record["run_id"], "raw_sha256": artifacts[0]["sha256"],
            "key": key, "durations": durations, "first_token_latency_s": latency}


def _summary(values):
    center = median(values)
    return {"count": len(values), "median_s": center,
            "mad_s": median(abs(value - center) for value in values),
            "min_s": min(values), "max_s": max(values)}


def summarize_startup_runs(runs, schema, *, min_trials=5):
    if isinstance(min_trials, bool) or not isinstance(min_trials, int) or min_trials < 2:
        raise ValueError("min_trials must be an integer of at least 2")
    observations = [_read_run(path, schema) for path in runs]
    if len(observations) < min_trials:
        raise EvidenceError(f"need at least {min_trials} runs in cohort")
    if len({run["run_id"] for run in observations}) != len(observations):
        raise EvidenceError("duplicate run ID in cohort")
    if any(run["key"] != observations[0]["key"] for run in observations):
        raise EvidenceError("recorded configuration differs across runs")
    phases = {
        label: _summary([run["durations"][label] for run in observations])
        for label in PHASE_LABELS
    }
    phases["first_token_latency_end_to_end"] = _summary(
        [run["first_token_latency_s"] for run in observations]
    )
    return {
        "analysis_version": "1.0", "measurement_kind": "software_measurement",
        "configuration": observations[0]["key"], "sample_count": len(observations),
        "runs": [{"run_id": run["run_id"], "raw_sha256": run["raw_sha256"]}
                 for run in observations],
        "phases": phases, "root_cause": None,
        "limitations": [
            "One repeated cohort; no comparison, intervention or ground-truth label is implied.",
            "Wall-clock phases are software measurements, not physical storage or GPU counters.",
            "The measured token follows one warmup request and does not characterize serving concurrency.",
            "Cache state is unknown and is not independently verified.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", required=True, type=Path)
    parser.add_argument("--runs", required=True, nargs="+", type=Path)
    parser.add_argument("--min-trials", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        schema = json.loads(args.schema.read_text(encoding="utf-8"))
        result = summarize_startup_runs(args.runs, schema, min_trials=args.min_trials)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, f"Cannot summarize model startup evidence: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
