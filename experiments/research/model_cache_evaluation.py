"""Held-out evaluation of baseline-calibrated cold-weight-cache localization."""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from datapath_doctor.experiment_evidence import sha256_file, validate_record
from datapath_doctor.inference_diagnostics import (
    InferenceTrial, Signal, diagnose, fit_baseline,
)


def load_cohort(cohort_dir: Path, schema_path: Path) -> dict:
    cohort_dir = Path(cohort_dir)
    summary_path = cohort_dir / "cohort-summary.json"
    summary = json.loads(summary_path.read_text())
    checksum = (cohort_dir / "cohort-summary.sha256").read_text().split()[0]
    if sha256_file(summary_path) != checksum:
        raise ValueError("cohort summary checksum mismatch")
    if not summary.get("complete") or len(summary.get("results", [])) != 10:
        raise ValueError("cache cohort is incomplete")
    if sum(item.get("condition") == "cold" for item in summary["results"]) != 5 or \
            sum(item.get("condition") == "warm" for item in summary["results"]) != 5:
        raise ValueError("cache cohort must contain five cold and five warm trials")
    if sum(f["size_bytes"] for f in summary["model_files"]) != int(summary["model_bytes"]):
        raise ValueError("model inventory byte count is inconsistent")
    schema = json.loads(Path(schema_path).read_text())
    rows = []
    for item in summary["results"]:
        run_dir = Path(item["run_dir"])
        manifest_path = run_dir / "manifest.json"
        raw_path = run_dir / "raw.json"
        manifest = json.loads(manifest_path.read_text())
        validate_record(manifest, schema, run_dir)
        raw = json.loads(raw_path.read_text())
        phase = next((p for p in raw["phases"]
                      if p["phase"] == "model_load" and p["success"]), None)
        if item["status"] != "completed" or phase is None:
            raise ValueError("cache cohort contains an unsuccessful model load")
        signals = raw.get("phase_system_signals", {}).get("model_load", {})
        io_bytes = signals.get("process_io_delta", {}).get("read_bytes")
        if io_bytes is None or int(io_bytes) < 0:
            raise ValueError("process read_bytes is missing or invalid")
        if item["cache_state_before_model_load"] not in {"verified-cold", "verified-warm"}:
            raise ValueError("cache state is not independently verified")
        if item["condition"] not in {"cold", "warm"}:
            raise ValueError("unsupported cache condition")
        if item["cache_state_before_model_load"] != f"verified-{item['condition']}":
            raise ValueError("verified cache state disagrees with assigned condition")
        if item.get("process_io_delta_during_model_load", {}).get("read_bytes") != io_bytes:
            raise ValueError("cohort read_bytes disagrees with child raw record")
        if sha256_file(Path(item["log"])) != item["log_sha256"]:
            raise ValueError("trial log checksum mismatch")
        rows.append({
            "block": int(item["block"]), "condition": item["condition"],
            "cache_state": item["cache_state_before_model_load"],
            "model_load_s": float(phase["total_duration_s"]),
            "model_weight_read_fraction": int(io_bytes) / int(summary["model_bytes"]),
            "model_bytes": int(summary["model_bytes"]),
            "run_id": manifest["run_id"],
            "manifest_sha256": sha256_file(manifest_path),
            "raw_sha256": sha256_file(raw_path),
        })
    return {"cohort_id": summary["cohort_id"], "model": summary["model"],
            "model_revision": summary["model_revision"],
            "source_commit": summary["source_commit"],
            "model_bytes": int(summary["model_bytes"]), "rows": rows,
            "summary_sha256": checksum}


def metrics(rows: list[dict], key: str) -> dict:
    tp = sum(r["ground_truth_cold"] and r["predictions"][key] for r in rows)
    fp = sum(not r["ground_truth_cold"] and r["predictions"][key] for r in rows)
    tn = sum(not r["ground_truth_cold"] and not r["predictions"][key] for r in rows)
    fn = sum(r["ground_truth_cold"] and not r["predictions"][key] for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0}


def bootstrap(rows: list[dict], key: str, seed: int, draws: int = 2000) -> dict:
    blocks = sorted({r["block"] for r in rows})
    by_block = {b: [r for r in rows if r["block"] == b] for b in blocks}
    rng = random.Random(seed)
    values = {name: [] for name in ("precision", "recall", "f1", "false_positive_rate")}
    for _ in range(draws):
        sample = [row for b in rng.choices(blocks, k=len(blocks)) for row in by_block[b]]
        m = metrics(sample, key)
        for name in values:
            values[name].append(m[name])
    return {name: [statistics.quantiles(v, n=100)[1], statistics.quantiles(v, n=100)[98]]
            for name, v in values.items()}


def evaluate(development: dict, holdout: dict, *, bootstrap_seed: int = 73030) -> dict:
    if development["cohort_id"] == holdout["cohort_id"]:
        raise ValueError("development and holdout must be independent cohorts")
    if (development["model"], development["model_revision"], development["model_bytes"]) != (
            holdout["model"], holdout["model_revision"], holdout["model_bytes"]):
        raise ValueError("development and holdout model/checkpoint must match")
    controls = [r for r in development["rows"] if r["cache_state"] == "verified-warm"]
    if len(controls) < 5:
        raise ValueError("at least five verified warm development controls are required")
    baseline_trials = [InferenceTrial(
        {"model_load": row["model_load_s"]},
        {"model_weight_read_fraction": Signal(
            row["model_weight_read_fraction"], "process read_bytes / model weight bytes",
            "observed", "ratio")}, trial_id=row["run_id"],
    ) for row in controls]
    bands = fit_baseline(baseline_trials)
    phase_band = bands["phase.model_load"]
    read_band = bands["signal.model_weight_read_fraction"]
    healthy_read_max = max(r["model_weight_read_fraction"] for r in controls)
    rows = []
    for row in holdout["rows"]:
        trial = InferenceTrial(
            {"model_load": row["model_load_s"]},
            {"model_weight_read_fraction": Signal(
                row["model_weight_read_fraction"], "process read_bytes / model weight bytes",
                "observed", "ratio")}, trial_id=row["run_id"],
        )
        findings = diagnose(trial, bands)
        cache_finding = next((f for f in findings
                              if f.category == "storage_cache_model_load"), None)
        rows.append({
            **row,
            "ground_truth_cold": row["cache_state"] == "verified-cold",
            "predictions": {
                "phase_timing_only": phase_band.is_high_outlier(row["model_load_s"]),
                "independent_read_threshold": row["model_weight_read_fraction"] > healthy_read_max,
                "evidence_engine_cache_root_candidate": bool(
                    cache_finding and cache_finding.classification == "root_cause_candidate"),
            },
            "engine_finding": ({"classification": cache_finding.classification,
                                "confidence": cache_finding.confidence,
                                "evidence": dict(cache_finding.evidence)}
                               if cache_finding else None),
        })
    method_keys = {
        "phase_timing_only": "phase_timing_only",
        "independent_read_threshold": "independent_read_threshold",
        "evidence_engine": "evidence_engine_cache_root_candidate",
    }
    method_metrics = {}
    for method, key in method_keys.items():
        method_metrics[method] = metrics(rows, key)
        method_metrics[method]["block_bootstrap_95pct"] = bootstrap(rows, key, bootstrap_seed)
    positives = [r for r in rows if r["ground_truth_cold"]]
    engine_key = method_keys["evidence_engine"]
    method_metrics["evidence_engine"]["top_1_localization_accuracy"] = (
        sum(r["predictions"][engine_key] for r in positives) / len(positives) if positives else None)
    method_metrics["evidence_engine"]["abstention_rate"] = (
        sum(not r["predictions"][engine_key] for r in rows) / len(rows) if rows else None)
    method_metrics["evidence_engine"]["positive_abstention_rate"] = (
        sum(not r["predictions"][engine_key] for r in positives) / len(positives) if positives else None)
    return {
        "evaluation_type": "held_out_verified_model_weight_cache_localization",
        "development_cohort": development["cohort_id"],
        "development_summary_sha256": development["summary_sha256"],
        "holdout_cohort": holdout["cohort_id"],
        "holdout_summary_sha256": holdout["summary_sha256"],
        "model": holdout["model"], "model_revision": holdout["model_revision"],
        "development_warm_control_count": len(controls),
        "heldout_trial_count": len(rows),
        "heldout_ground_truth_cold_count": len(positives),
        "calibration": {"model_load_band": vars(phase_band),
                        "read_fraction_band": vars(read_band),
                        "independent_read_threshold_max_healthy": healthy_read_max,
                        "engine_rule": "elevated model_load robust outlier AND process read_bytes/model_weight_bytes above the healthy robust band; cache state is never inferred from zero mincore"},
        "methods": method_metrics,
        "online_detection_latency_ms": None,
        "limitations": [
            "One public model revision and one A100 guest; five held-out cold and five warm trials.",
            "The comparison localizes verified guest page-cache reads on ext4 and says nothing about attached virtiofs or physical storage-service latency.",
            "The independent read threshold uses the same process I/O sensor as the engine, so matching results do not show incremental engine value.",
            "Offline evaluation uses completed phase telemetry; online detection latency and full instrumentation overhead are not measured.",
        ],
        "trials": rows,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development", type=Path, required=True)
    p.add_argument("--holdout", type=Path, required=True)
    p.add_argument("--schema", type=Path, default=Path(__file__).resolve().parent
                   / "experiment-record.schema.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bootstrap-seed", type=int, default=73030)
    args = p.parse_args(argv)
    result = evaluate(load_cohort(args.development, args.schema),
                      load_cohort(args.holdout, args.schema),
                      bootstrap_seed=args.bootstrap_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (args.output.with_suffix(args.output.suffix + ".sha256")).write_text(
        f"{sha256_file(args.output)}  {args.output.name}\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
