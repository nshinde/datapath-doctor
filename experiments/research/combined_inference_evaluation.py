"""Held-out CPU localization for combined CPU/storage startup trials."""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from datapath_doctor.experiment_evidence import sha256_file, validate_record
from datapath_doctor.inference_diagnostics import (
    InferenceTrial, Signal, assess_calibration, diagnose, fit_baseline,
)

CONDITIONS = ("baseline", "storage", "cpu", "combined", "recovery")


def resolve_run_directory(cohort_dir: Path, recorded_path: str | Path) -> Path:
    """Resolve a cohort row's run path locally or after moving the cohort.

    Experiment summaries preserve the absolute path used on the A100. When a
    complete cohort directory is copied to another machine, its trial folder
    basename remains stable and is resolved relative to that local cohort.
    """
    recorded = Path(recorded_path)
    if recorded.is_dir():
        return recorded
    relocated = Path(cohort_dir) / recorded.name
    if relocated.is_dir():
        return relocated
    raise FileNotFoundError(
        f"trial directory is absent at recorded path and cohort-local path: {recorded}"
    )


def _load_summary(path: Path) -> dict:
    summary_path = Path(path) / "cohort-summary.json"
    summary = json.loads(summary_path.read_text())
    checksum = (summary_path.parent / "cohort-summary.sha256").read_text().split()[0]
    if sha256_file(summary_path) != checksum:
        raise ValueError("cohort summary checksum mismatch")
    return summary


def _child_evidence(run_dir: Path, schema: dict) -> tuple[dict, dict]:
    manifests = list((run_dir / "model-runs").glob("*/manifest.json"))
    if len(manifests) != 1:
        raise ValueError("expected exactly one target model manifest")
    path = manifests[0]
    manifest = json.loads(path.read_text())
    validate_record(manifest, schema, path.parent)
    raw = json.loads((path.parent / "raw.json").read_text())
    return manifest, raw


def load_baseline(path: Path, schema_path: Path) -> dict:
    summary = _load_summary(path)
    rows = []
    schema = json.loads(Path(schema_path).read_text())
    for item in summary["results"]:
        if item["status"] != "completed":
            raise ValueError("no-fault baseline cohort has a failed run")
        run_dir = resolve_run_directory(Path(path), item["run_dir"])
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        validate_record(manifest, schema, run_dir)
        raw = json.loads((run_dir / "raw.json").read_text())
        phase = next((x for x in raw["phases"] if x["phase"] == "model_load" and x["success"]), None)
        signals = raw.get("phase_system_signals", {}).get("model_load", {})
        if phase is None or signals.get("process_runnable_wait_fraction") is None:
            raise ValueError("no-fault baseline is missing scheduler-wait evidence")
        rows.append({"model_load_s": phase["total_duration_s"],
                     "cpu_psi_some_fraction": signals.get("cpu_psi_some_fraction"),
                     "process_runnable_wait_fraction": signals["process_runnable_wait_fraction"],
                     "run_id": manifest["run_id"]})
    if len(rows) < 5:
        raise ValueError("at least five no-fault baseline trials are required")
    return {"cohort_id": summary["cohort_id"], "model": summary["model"],
            "model_revision": summary["model_revision"], "rows": rows,
            "summary_sha256": sha256_file(Path(path) / "cohort-summary.json")}


def load_holdout(path: Path, schema_path: Path) -> dict:
    summary = _load_summary(path)
    schema = json.loads(Path(schema_path).read_text())
    seen = set()
    rows = []
    model_info = None
    for item in summary["trials"]:
        run_dir = resolve_run_directory(Path(path), item["run_dir"])
        parent_path = run_dir / "manifest.json"
        parent = json.loads(parent_path.read_text())
        validate_record(parent, schema, run_dir)
        raw = json.loads((run_dir / "raw.json").read_text())
        child, child_raw = _child_evidence(run_dir, schema)
        current_model = (parent["workload"]["model"], parent["workload"]["model_provenance"])
        if model_info is None:
            model_info = current_model
        elif model_info != current_model:
            raise ValueError("combined holdout mixes model revisions")
        condition, block = raw["condition"], int(raw["balanced_block"])
        if condition not in CONDITIONS or (block, condition) in seen:
            raise ValueError("duplicate or unexpected condition in holdout")
        seen.add((block, condition))
        if raw["target_status"] != "completed" or parent["status"] != "completed":
            raise ValueError("held-out target or intervention trial failed")
        has_cpu = condition in {"cpu", "combined"}
        has_storage = condition in {"storage", "combined"}
        if bool(raw["cpu_helper"]["verified"]) != has_cpu:
            raise ValueError("CPU helper delivery label failed independent verification")
        if bool(raw["storage_helper"]["verified"]) != has_storage:
            raise ValueError("storage helper delivery label failed independent verification")
        phase = next((x for x in child_raw["phases"]
                      if x["phase"] == "model_load" and x["success"]), None)
        if phase is None:
            raise ValueError("held-out child lacks successful model-load timing")
        signals = child_raw.get("phase_system_signals", {}).get("model_load", {})
        rows.append({"block": block, "condition": condition,
                     "run_dir": str(run_dir),
                     "cpu_treatment_verified": bool(raw["cpu_helper"]["verified"]),
                     "storage_treatment_verified": bool(raw["storage_helper"]["verified"]),
                     "model_load_s": float(phase["total_duration_s"]),
                     "cpu_psi_some_fraction": signals.get("cpu_psi_some_fraction"),
                     "process_runnable_wait_fraction": signals.get("process_runnable_wait_fraction"),
                     "run_id": child["run_id"],
                     "parent_manifest_sha256": sha256_file(parent_path),
                     "child_manifest_sha256": sha256_file(run_dir / "model-runs" / child["run_id"] / "manifest.json"),
                     "child_raw_sha256": sha256_file(run_dir / "model-runs" / child["run_id"] / "raw.json")})
    expected = {(b, c) for b in range(1, 6) for c in CONDITIONS}
    if seen != expected:
        raise ValueError("holdout does not contain five complete balanced blocks")
    if model_info is None:
        raise ValueError("combined holdout has no trials")
    return {"cohort_id": summary["cohort_id"], "model": model_info[0],
            "model_revision": model_info[1], "rows": rows,
            "summary_sha256": sha256_file(Path(path) / "cohort-summary.json")}


def _metrics(rows: list[dict], key: str) -> dict:
    tp = sum(r["ground_truth_cpu"] and r["predictions"][key] for r in rows)
    fp = sum(not r["ground_truth_cpu"] and r["predictions"][key] for r in rows)
    tn = sum(not r["ground_truth_cpu"] and not r["predictions"][key] for r in rows)
    fn = sum(r["ground_truth_cpu"] and not r["predictions"][key] for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0}


def _bootstrap(rows: list[dict], key: str, seed: int, draws: int = 2000) -> dict:
    blocks = sorted({r["block"] for r in rows})
    by_block = {b: [r for r in rows if r["block"] == b] for b in blocks}
    rng = random.Random(seed)
    values = {name: [] for name in ("precision", "recall", "f1", "false_positive_rate")}
    for _ in range(draws):
        sample = [row for b in rng.choices(blocks, k=len(blocks)) for row in by_block[b]]
        result = _metrics(sample, key)
        for name in values:
            values[name].append(result[name])
    return {name: [statistics.quantiles(xs, n=100)[1], statistics.quantiles(xs, n=100)[98]]
            for name, xs in values.items()}


def evaluate(development: dict, holdout: dict, *, seed: int = 73031) -> dict:
    if development["cohort_id"] == holdout["cohort_id"]:
        raise ValueError("development and held-out cohorts must be independent")
    if (development["model"], development["model_revision"]) != (
            holdout["model"], holdout["model_revision"]):
        raise ValueError("development and holdout model/revision differ")
    trials = [InferenceTrial(
        {"model_load": row["model_load_s"]},
        {name: Signal(row[name], name, "observed" if row.get(name) is not None else "missing", "fraction")
         for name in ("cpu_psi_some_fraction", "process_runnable_wait_fraction")},
        trial_id=row["run_id"],
    ) for row in development["rows"]]
    bands = fit_baseline(trials)
    phase_band = bands["phase.model_load"]
    wait_band = bands["signal.process_runnable_wait_fraction"]
    psi_band = bands.get("signal.cpu_psi_some_fraction")
    max_healthy_wait = max(r["process_runnable_wait_fraction"] for r in development["rows"])
    holdout_controls = [row for row in holdout["rows"] if row["condition"] == "baseline"]
    calibration_assessment = assess_calibration(bands, [InferenceTrial(
        {"model_load": row["model_load_s"]},
        {name: Signal(row[name], name,
                      "observed" if row.get(name) is not None else "missing", "fraction")
         for name in ("cpu_psi_some_fraction", "process_runnable_wait_fraction")},
        trial_id=row["run_id"],
    ) for row in holdout_controls])
    contemporaneous_trials = [InferenceTrial(
        {"model_load": row["model_load_s"]},
        {name: Signal(row[name], name,
                      "observed" if row.get(name) is not None else "missing", "fraction")
         for name in ("cpu_psi_some_fraction", "process_runnable_wait_fraction")},
        trial_id=row["run_id"],
    ) for row in holdout_controls]
    contemporaneous_bands = fit_baseline(contemporaneous_trials)
    rows = []
    for row in holdout["rows"]:
        trial = InferenceTrial(
            {"model_load": row["model_load_s"]},
            {name: Signal(row[name], name, "observed" if row.get(name) is not None else "missing", "fraction")
             for name in ("cpu_psi_some_fraction", "process_runnable_wait_fraction")},
            trial_id=row["run_id"],
        )
        findings = diagnose(trial, bands)
        gated_findings = diagnose(trial, bands, calibration=calibration_assessment)
        cpu = next((x for x in findings if x.category == "cpu_model_load"), None)
        gated_cpu = next((x for x in gated_findings
                          if x.category in {"cpu_model_load", "calibration_health"}), None)
        rows.append({**row, "ground_truth_cpu": row["cpu_treatment_verified"],
                     "predictions": {
                         "phase_timing_only": phase_band.is_high_outlier(row["model_load_s"]),
                         "independent_scheduler_threshold": row["process_runnable_wait_fraction"] is not None and row["process_runnable_wait_fraction"] > max_healthy_wait,
                         "evidence_engine_cpu_root_candidate": bool(cpu and cpu.classification == "root_cause_candidate"),
                         "evidence_engine_with_drift_gate": bool(
                             gated_cpu and gated_cpu.category == "cpu_model_load"
                             and gated_cpu.classification == "root_cause_candidate"),
                     },
                     "engine_finding": ({"classification": cpu.classification,
                                         "confidence": cpu.confidence,
                                         "evidence": dict(cpu.evidence)} if cpu else None)})
    keys = {"phase_timing_only": "phase_timing_only",
            "independent_scheduler_threshold": "independent_scheduler_threshold",
            "evidence_engine": "evidence_engine_cpu_root_candidate",
            "evidence_engine_with_drift_gate": "evidence_engine_with_drift_gate"}
    methods = {}
    for name, key in keys.items():
        methods[name] = _metrics(rows, key)
        methods[name]["block_bootstrap_95pct"] = _bootstrap(rows, key, seed)
    positives = [r for r in rows if r["ground_truth_cpu"]]
    engine_key = keys["evidence_engine"]
    methods["evidence_engine"]["top_1_localization_accuracy"] = (
        sum(r["predictions"][engine_key] for r in positives) / len(positives) if positives else None)
    methods["evidence_engine"]["abstention_rate"] = (
        sum(not r["predictions"][engine_key] for r in rows) / len(rows) if rows else None)
    methods["evidence_engine"]["positive_abstention_rate"] = (
        sum(not r["predictions"][engine_key] for r in positives) / len(positives) if positives else None)
    gated = methods["evidence_engine_with_drift_gate"]
    gated["top_1_localization_accuracy"] = (
        sum(r["predictions"][keys["evidence_engine_with_drift_gate"]] for r in positives)
        / len(positives) if positives else None)
    gated["abstention_rate"] = (
        sum(not r["predictions"][keys["evidence_engine_with_drift_gate"]] for r in rows)
        / len(rows) if rows else None)
    gated["positive_abstention_rate"] = (
        sum(not r["predictions"][keys["evidence_engine_with_drift_gate"]] for r in positives)
        / len(positives) if positives else None)
    contemporaneous_rows = []
    contemporaneous_phase_band = contemporaneous_bands["phase.model_load"]
    for row in rows:
        if row["condition"] == "baseline":
            continue  # These five known healthy trials fit this calibration.
        trial = InferenceTrial(
            {"model_load": row["model_load_s"]},
            {name: Signal(row[name], name,
                          "observed" if row.get(name) is not None else "missing", "fraction")
             for name in ("cpu_psi_some_fraction", "process_runnable_wait_fraction")},
            trial_id=row["run_id"],
        )
        findings = diagnose(trial, contemporaneous_bands)
        cpu = next((x for x in findings if x.category == "cpu_model_load"), None)
        contemporaneous_rows.append({
            **row,
            "ground_truth_cpu": row["cpu_treatment_verified"],
            "predictions": {
                "frozen_phase_timing_only": row["predictions"]["phase_timing_only"],
                "contemporaneous_phase_timing_only": contemporaneous_phase_band.is_high_outlier(
                    row["model_load_s"]),
                "frozen_scheduler_threshold": row["predictions"]["independent_scheduler_threshold"],
                "contemporaneous_evidence_engine": bool(
                    cpu and cpu.classification == "root_cause_candidate"),
            },
            "engine_finding": ({"classification": cpu.classification,
                                "confidence": cpu.confidence,
                                "evidence": dict(cpu.evidence)} if cpu else None),
        })
    contemp_keys = {
        "frozen_phase_timing_only": "frozen_phase_timing_only",
        "contemporaneous_phase_timing_only": "contemporaneous_phase_timing_only",
        "frozen_scheduler_threshold": "frozen_scheduler_threshold",
        "contemporaneous_evidence_engine": "contemporaneous_evidence_engine",
    }
    contemporaneous_methods = {}
    for name, key in contemp_keys.items():
        contemporaneous_methods[name] = _metrics(contemporaneous_rows, key)
        contemporaneous_methods[name]["block_bootstrap_95pct"] = _bootstrap(
            contemporaneous_rows, key, seed)
    contemp_positives = [r for r in contemporaneous_rows if r["ground_truth_cpu"]]
    contemp_engine = contemporaneous_methods["contemporaneous_evidence_engine"]
    contemp_engine["top_1_localization_accuracy"] = (
        sum(r["predictions"]["contemporaneous_evidence_engine"] for r in contemp_positives)
        / len(contemp_positives) if contemp_positives else None)
    contemp_engine["abstention_rate"] = (
        sum(not r["predictions"]["contemporaneous_evidence_engine"]
            for r in contemporaneous_rows) / len(contemporaneous_rows)
        if contemporaneous_rows else None)
    contemp_engine["positive_abstention_rate"] = (
        sum(not r["predictions"]["contemporaneous_evidence_engine"]
            for r in contemp_positives) / len(contemp_positives)
        if contemp_positives else None)
    classifications = {}
    for condition in CONDITIONS:
        classifications[condition] = {}
        for row in rows:
            if row["condition"] != condition:
                continue
            label = row["engine_finding"]["classification"] if row["engine_finding"] else "no_cpu_finding"
            classifications[condition][label] = classifications[condition].get(label, 0) + 1
    return {"evaluation_type": "held_out_combined_cpu_localization",
            "development_cohort": development["cohort_id"],
            "development_summary_sha256": development["summary_sha256"],
            "heldout_cohort": holdout["cohort_id"],
            "heldout_summary_sha256": holdout["summary_sha256"],
            "model": holdout["model"], "model_revision": holdout["model_revision"],
            "development_baseline_count": len(development["rows"]),
            "heldout_trial_count": len(rows), "cpu_treatment_positive_count": len(positives),
            "calibration": {"model_load_band": vars(phase_band),
                            "process_runnable_wait_band": vars(wait_band),
                            "system_cpu_psi_band": vars(psi_band) if psi_band else None,
                            "independent_scheduler_threshold_max_healthy": max_healthy_wait,
                            "heldout_healthy_control_assessment": {
                                "status": calibration_assessment.status,
                                "shifted_metrics": list(calibration_assessment.shifted_metrics),
                                "probe_count": calibration_assessment.probe_count,
                                "evidence": dict(calibration_assessment.evidence),
                            }},
            "methods": methods, "engine_classifications_by_condition": classifications,
            "contemporaneous_control_evaluation": {
                "calibration_trial_ids": [row["run_id"] for row in holdout_controls],
                "calibration_trial_count": len(holdout_controls),
                "scored_trial_count": len(contemporaneous_rows),
                "treatment_label_usage": "calibration used only randomized baseline controls; fault labels were not used for fitting",
                "phase_model_load_band": vars(contemporaneous_phase_band),
                "methods": contemporaneous_methods,
                "trials": contemporaneous_rows,
            },
            "online_detection_latency_ms": None,
            "limitations": [
                "One Qwen2.5-0.5B startup workload and one A100 guest; five held-out blocks.",
                "Positive labels indicate independently verified CPU-helper delivery, not a claim that every delivered treatment delayed the target.",
                "Storage-only helper delivery is a negative label for CPU localization and is not evaluated as a storage rule here.",
                "Online detection latency and full engine instrumentation overhead are not measured.",
                "The drift-gate comparison uses five known healthy control runs from the held-out cohort; it is a retrospective calibration-health analysis, not an online detector evaluation.",
            ],
            "trials": rows}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development", type=Path, required=True)
    p.add_argument("--holdout", type=Path, required=True)
    p.add_argument("--schema", type=Path, default=Path(__file__).resolve().parent
                   / "experiment-record.schema.json")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    result = evaluate(load_baseline(args.development, args.schema),
                      load_holdout(args.holdout, args.schema))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (args.output.with_suffix(args.output.suffix + ".sha256")).write_text(
        f"{sha256_file(args.output)}  {args.output.name}\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
