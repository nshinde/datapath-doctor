"""Held-out evaluation of phase-aligned cgroup memory-pressure localization."""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from datapath_doctor.experiment_evidence import sha256_file, validate_record
from datapath_doctor.inference_diagnostics import (
    InferenceTrial, RobustBand, Signal, diagnose, fit_baseline,
)
from datapath_doctor.storage_contention_analysis import distribution


def load_trials(cohort_dir: Path, schema_path: Path) -> list[dict]:
    cohort_dir = Path(cohort_dir)
    summary = json.loads((cohort_dir / "cohort-summary.json").read_text())
    schema = json.loads(Path(schema_path).read_text())
    loaded = []
    for result in summary["results"]:
        run_dir = Path(result["run_dir"])
        manifest = json.loads((run_dir / "manifest.json").read_text())
        validate_record(manifest, schema, run_dir)
        raw_path = run_dir / "raw.json"
        raw = json.loads(raw_path.read_text())
        child_path = run_dir / raw["target_child_manifest"]
        child_manifest = json.loads(child_path.read_text())
        validate_record(child_manifest, schema, child_path.parent)
        child_raw_path = child_path.with_name("raw.json")
        child_raw = json.loads(child_raw_path.read_text())
        phase = next((p for p in child_raw["phases"]
                      if p["phase"] == "model_load" and p["success"]), None)
        signals = child_raw.get("phase_system_signals", {}).get("model_load", {})
        cgroup_psi = signals.get("cgroup_memory_psi_some_fraction")
        high_events = signals.get("cgroup_memory_high_events_delta")
        allocation_verified = bool(raw.get("helper_allocation_verified"))
        # Ground truth is verified resident allocation plus kernel memory.high
        # events during model_load. PSI remains an input to the detector only.
        ground_truth_pressure = bool(
            result["condition"] == "fault" and allocation_verified and
            high_events is not None and high_events > 0
        )
        loaded.append({
            "block": int(result["block"]), "condition": result["condition"],
            "status": result["status"], "model_load_s": (
                phase["total_duration_s"] if phase else None
            ),
            "cgroup_memory_psi_some_fraction": cgroup_psi,
            "cgroup_memory_high_events_delta": high_events,
            "helper_rss_bytes": raw.get("helper_rss_bytes"),
            "allocation_verified": allocation_verified,
            "ground_truth_pressure": ground_truth_pressure,
            "run_id": manifest["run_id"],
            "manifest_sha256": sha256_file(run_dir / "manifest.json"),
            "raw_sha256": sha256_file(raw_path),
            "child_manifest_sha256": sha256_file(child_path),
            "child_raw_sha256": sha256_file(child_raw_path),
        })
    return loaded


def _metrics(rows: list[dict], prediction_key: str) -> dict:
    tp = sum(r["ground_truth_pressure"] and r["predictions"][prediction_key] for r in rows)
    fp = sum(not r["ground_truth_pressure"] and r["predictions"][prediction_key] for r in rows)
    tn = sum(not r["ground_truth_pressure"] and not r["predictions"][prediction_key]
             for r in rows)
    fn = sum(r["ground_truth_pressure"] and not r["predictions"][prediction_key]
             for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall,
            "f1": (2 * precision * recall / (precision + recall)
                   if precision + recall else 0.0),
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0}


def _bootstrap(rows: list[dict], prediction_key: str, seed: int, draws: int = 2000) -> dict:
    blocks = sorted({r["block"] for r in rows})
    rng = random.Random(seed)
    samples = {name: [] for name in ("precision", "recall", "f1", "false_positive_rate")}
    by_block = {block: [r for r in rows if r["block"] == block] for block in blocks}
    for _ in range(draws):
        selected = [row for block in rng.choices(blocks, k=len(blocks))
                    for row in by_block[block]]
        metrics = _metrics(selected, prediction_key)
        for name in samples:
            samples[name].append(metrics[name])
    return {name: [statistics.quantiles(values, n=100)[1],
                   statistics.quantiles(values, n=100)[98]]
            for name, values in samples.items()}


def evaluate(development_dir: Path, holdout_dir: Path, schema_path: Path,
             bootstrap_seed: int = 73019) -> dict:
    development = load_trials(development_dir, schema_path)
    holdout = load_trials(holdout_dir, schema_path)
    controls = [row for row in development if row["condition"] in {"baseline", "recovery"}
                and row["status"] == "completed" and row["model_load_s"] is not None]
    engine_trials = [InferenceTrial(
        phase_s={"model_load": row["model_load_s"]},
        signals={"cgroup_memory_psi_some_fraction": Signal(
            row["cgroup_memory_psi_some_fraction"], "cgroup memory PSI / model_load duration",
            status="observed" if row["cgroup_memory_psi_some_fraction"] is not None else "missing",
            unit="fraction",
        )}, trial_id=row["run_id"],
    ) for row in controls]
    bands = fit_baseline(engine_trials)
    timing_band = bands["phase.model_load"]
    pressure_band = bands["signal.cgroup_memory_psi_some_fraction"]
    control_times = [row["model_load_s"] for row in controls]
    control_psi = [row["cgroup_memory_psi_some_fraction"] for row in controls
                   if row["cgroup_memory_psi_some_fraction"] is not None]
    # The independent threshold comparator uses the maximum healthy-control
    # value (empirical zero-false-positive development threshold).
    threshold_time = max(control_times)
    threshold_psi = max(control_psi) if control_psi else None
    rows = []
    for row in holdout:
        trial = InferenceTrial(
            phase_s={"model_load": row["model_load_s"]} if row["model_load_s"] is not None else {},
            signals={"cgroup_memory_psi_some_fraction": Signal(
                row["cgroup_memory_psi_some_fraction"], "cgroup memory PSI / model_load duration",
                status="observed" if row["cgroup_memory_psi_some_fraction"] is not None else "missing",
                unit="fraction",
            )}, trial_id=row["run_id"],
        )
        findings = diagnose(trial, bands)
        memory_finding = next((finding for finding in findings
                               if finding.category == "memory_model_load"), None)
        root_candidate = bool(memory_finding and
                              memory_finding.classification == "root_cause_candidate")
        output = dict(row)
        output["predictions"] = {
            "phase_timing_only": bool(row["model_load_s"] is not None and
                                       timing_band.is_high_outlier(row["model_load_s"])),
            "independent_psi_threshold": bool(
                threshold_psi is not None and row["cgroup_memory_psi_some_fraction"] is not None
                and row["cgroup_memory_psi_some_fraction"] > threshold_psi
            ),
            "evidence_engine_memory_root_candidate": root_candidate,
        }
        output["engine_finding"] = ({
            "classification": memory_finding.classification,
            "confidence": memory_finding.confidence,
            "evidence": dict(memory_finding.evidence),
        } if memory_finding else None)
        rows.append(output)
    method_keys = {
        "phase_timing_only": "phase_timing_only",
        "independent_psi_threshold": "independent_psi_threshold",
        "evidence_engine": "evidence_engine_memory_root_candidate",
    }
    metrics = {}
    for method, key in method_keys.items():
        metrics[method] = _metrics(rows, key)
        metrics[method]["block_bootstrap_95pct"] = _bootstrap(rows, key, bootstrap_seed)
    positives = [r for r in rows if r["ground_truth_pressure"]]
    ordered_root = [r for r in positives if r["predictions"]["evidence_engine_memory_root_candidate"]]
    metrics["evidence_engine"]["top_1_localization_accuracy"] = (
        len(ordered_root) / len(positives) if positives else None
    )
    metrics["evidence_engine"]["abstention_rate"] = sum(
        not r["predictions"]["evidence_engine_memory_root_candidate"] for r in rows
    ) / len(rows) if rows else None
    metrics["evidence_engine"]["positive_abstention_rate"] = sum(
        not r["predictions"]["evidence_engine_memory_root_candidate"] for r in positives
    ) / len(positives) if positives else None
    return {
        "evaluation_type": "held_out_memory_pressure_localization",
        "development_cohort": str(development_dir),
        "holdout_cohort": str(holdout_dir),
        "development_control_count": len(controls),
        "holdout_trial_count": len(rows),
        "heldout_ground_truth_positive_count": len(positives),
        "calibration": {
            "phase_model_load_robust_band": vars(timing_band),
            "model_load_time_threshold_max_healthy": threshold_time,
            "cgroup_memory_psi_robust_band": vars(pressure_band),
            "cgroup_memory_psi_threshold_max_healthy": threshold_psi,
            "engine_rule": "elevated model_load phase AND elevated aligned cgroup_memory_psi_some_fraction; robust baseline band multiplier 3.5",
        },
        "methods": metrics,
        "online_detection_latency_ms": None,
        "limitations": [
            "Ground truth requires verified helper RSS and phase-local memory.high kernel events; PSI is a detector input, not the treatment label.",
            "Five held-out positive blocks and ten controls on one A100 guest do not establish broad generalization.",
            "This cohort measures startup model loading only; no session serving, other models, or instrumentation overhead is evaluated.",
            "Online detection latency is not measured; the offline rule consumes completed phase telemetry.",
            "The independent PSI threshold and evidence engine use the same PSI sensor, so matching results do not establish incremental engine value.",
        ],
        "trials": rows,
    }


def evaluate_current_controls(cohort_dir: Path, schema_path: Path,
                              bootstrap_seed: int = 4401) -> dict:
    """Fit on randomized healthy baseline trials and score treatment/recovery."""
    loaded = load_trials(cohort_dir, schema_path)
    controls = [row for row in loaded if row["condition"] == "baseline"
                and row["status"] == "completed" and row["model_load_s"] is not None]
    scored = [row for row in loaded if row["condition"] != "baseline"]
    engine_trials = [InferenceTrial(
        phase_s={"model_load": row["model_load_s"]},
        signals={"cgroup_memory_psi_some_fraction": Signal(
            row["cgroup_memory_psi_some_fraction"], "cgroup memory PSI / model_load duration",
            status="observed" if row["cgroup_memory_psi_some_fraction"] is not None else "missing",
            unit="fraction",
        )}, trial_id=row["run_id"],
    ) for row in controls]
    bands = fit_baseline(engine_trials)
    timing_band = bands["phase.model_load"]
    pressure_band = bands["signal.cgroup_memory_psi_some_fraction"]
    healthy_psi = [row["cgroup_memory_psi_some_fraction"] for row in controls
                   if row["cgroup_memory_psi_some_fraction"] is not None]
    psi_threshold = max(healthy_psi) if healthy_psi else None
    for row in scored:
        trial = InferenceTrial(
            phase_s={"model_load": row["model_load_s"]} if row["model_load_s"] is not None else {},
            signals={"cgroup_memory_psi_some_fraction": Signal(
                row["cgroup_memory_psi_some_fraction"], "cgroup memory PSI / model_load duration",
                status="observed" if row["cgroup_memory_psi_some_fraction"] is not None else "missing",
                unit="fraction",
            )}, trial_id=row["run_id"],
        )
        finding = next((item for item in diagnose(trial, bands)
                        if item.category == "memory_model_load"), None)
        row["predictions"] = {
            "phase_timing_only": bool(row["model_load_s"] is not None and
                                       timing_band.is_high_outlier(row["model_load_s"])),
            "independent_psi_threshold": bool(
                psi_threshold is not None and
                row["cgroup_memory_psi_some_fraction"] is not None and
                row["cgroup_memory_psi_some_fraction"] > psi_threshold
            ),
            "evidence_engine_memory_root_candidate": bool(
                finding and finding.classification == "root_cause_candidate"
            ),
        }
        row["engine_finding"] = ({
            "classification": finding.classification,
            "confidence": finding.confidence,
            "evidence": dict(finding.evidence),
        } if finding else None)
    methods = {}
    for name, key in (("phase_timing_only", "phase_timing_only"),
                      ("independent_psi_threshold", "independent_psi_threshold"),
                      ("evidence_engine", "evidence_engine_memory_root_candidate")):
        methods[name] = _metrics(scored, key)
        methods[name]["block_bootstrap_95pct"] = _bootstrap(scored, key, bootstrap_seed)
    positives = [row for row in scored if row["ground_truth_pressure"]]
    methods["evidence_engine"]["top_1_localization_accuracy"] = (
        sum(row["predictions"]["evidence_engine_memory_root_candidate"] for row in positives)
        / len(positives) if positives else None
    )
    methods["evidence_engine"]["abstention_rate"] = (
        sum(not row["predictions"]["evidence_engine_memory_root_candidate"] for row in scored)
        / len(scored) if scored else None
    )
    methods["evidence_engine"]["positive_abstention_rate"] = (
        sum(not row["predictions"]["evidence_engine_memory_root_candidate"] for row in positives)
        / len(positives) if positives else None
    )
    return {
        "evaluation_type": "current_control_memory_pressure_localization",
        "cohort": str(cohort_dir),
        "calibration_control_count": len(controls),
        "scored_trial_count": len(scored),
        "heldout_ground_truth_positive_count": len(positives),
        "calibration": {
            "phase_model_load_robust_band": vars(timing_band),
            "cgroup_memory_psi_robust_band": vars(pressure_band),
            "independent_psi_threshold_max_healthy": psi_threshold,
            "engine_rule": "elevated model_load phase AND elevated aligned cgroup_memory_psi_some_fraction; robust baseline band multiplier 3.5",
        },
        "methods": methods,
        "online_detection_latency_ms": None,
        "limitations": [
            "Five randomized baseline trials calibrate the same cohort; only fault and recovery trials are scored.",
            "The result is a control-based treatment evaluation, not an independent cross-cohort holdout.",
            "Ground truth requires verified helper RSS and phase-local memory.high events; PSI is detector evidence, not the treatment label.",
            "The independent threshold and evidence engine use the same PSI sensor and require replication before claiming incremental value.",
            "This evaluates startup model loading on one A100 guest and does not measure serving sessions or online detection latency.",
        ],
        "trials": scored,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--current-controls", type=Path,
                        help="evaluate a cohort using its baseline trials for control-only calibration")
    parser.add_argument("--schema", type=Path, default=Path(__file__).resolve().parents[2]
                        / "experiments/research/experiment-record.schema.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.current_controls is not None:
        if args.development is not None or args.holdout is not None:
            parser.error("--current-controls cannot be combined with --development/--holdout")
        result = evaluate_current_controls(args.current_controls, args.schema)
    elif args.development is not None and args.holdout is not None:
        result = evaluate(args.development, args.holdout, args.schema)
    else:
        parser.error("provide --current-controls or both --development and --holdout")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
