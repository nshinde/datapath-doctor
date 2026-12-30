"""Evaluate exact-context healthy-probe calibration on balanced CPU/storage cohorts.

The held-out stream is replayed in completion order. A held-out baseline trial
is diagnosed first and can only then enter the online profile after its
independent no-helper condition and helper counters have been validated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for source_path in (ROOT, ROOT / "src"):
    if str(source_path) not in sys.path:
        sys.path.insert(0, str(source_path))

from datapath_doctor.inference_calibration import (
    VerifiedHealthyProbe, WorkloadCalibrationBank, WorkloadContext,
)
from datapath_doctor.inference_diagnostics import InferenceTrial, Signal, diagnose, fit_baseline
from datapath_doctor.experiment_evidence import sha256_file
from experiments.research.combined_inference_evaluation import load_holdout, resolve_run_directory


def _utc_seconds(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def _signals(row: dict) -> dict[str, Signal]:
    return {
        "cpu_psi_some_fraction": Signal(
            row.get("cpu_psi_some_fraction"), "proc_pressure_cpu",
            "observed" if row.get("cpu_psi_some_fraction") is not None else "missing", "fraction"),
        "process_runnable_wait_fraction": Signal(
            row.get("process_runnable_wait_fraction"), "proc_schedstat",
            "observed" if row.get("process_runnable_wait_fraction") is not None else "missing", "fraction"),
    }


def _trial(row: dict) -> InferenceTrial:
    return InferenceTrial({"model_load": float(row["model_load_s"])}, _signals(row), row["run_id"])


def _load_ordered_trials(cohort_dir: Path, schema_path: Path) -> tuple[dict, list[dict]]:
    """Load through the strict cohort validator, then attach manifest time/context."""
    validated = load_holdout(cohort_dir, schema_path)
    summary_path = cohort_dir / "cohort-summary.json"
    summary = json.loads(summary_path.read_text())
    validated_by_id = {row["run_id"]: row for row in validated["rows"]}
    ordered = []
    contexts = []
    for item in summary["trials"]:
        run_dir = resolve_run_directory(cohort_dir, item["run_dir"])
        parent_path = run_dir / "manifest.json"
        parent = json.loads(parent_path.read_text())
        child_paths = list((run_dir / "model-runs").glob("*/manifest.json"))
        if len(child_paths) != 1:
            raise ValueError(f"expected exactly one child manifest under {run_dir}")
        child_path = child_paths[0]
        child = json.loads(child_path.read_text())
        row = validated_by_id.get(child["run_id"])
        if row is None:
            raise ValueError("validated cohort omitted a child trial")
        environment = child["environment"]
        workload = child["workload"]
        parameters = workload.get("parameters", {})
        context = WorkloadContext(
            model_id=workload["model"], model_revision=workload["model_provenance"],
            dtype=parameters.get("dtype", "unknown"), workload_kind=workload["name"],
            workload_signature=json.dumps(parameters, sort_keys=True, separators=(",", ":")),
            host_signature=json.dumps({
                "os": environment.get("os"), "architecture": environment.get("architecture"),
                "hardware": environment.get("hardware", {}),
            }, sort_keys=True, separators=(",", ":")),
            software_signature=json.dumps(environment.get("software", {}),
                                          sort_keys=True, separators=(",", ":")),
        )
        contexts.append(context)
        if parent.get("status") != "completed" or row["condition"] != parent["workload"]["parameters"]["condition"]:
            raise ValueError("parent manifest and validated trial disagree")
        ordered.append({
            **row, "context": context, "observed_at_s": _utc_seconds(parent["ended_at_utc"]),
            "parent_manifest_sha256": sha256_file(parent_path),
            "child_manifest_sha256": sha256_file(child_path),
            "condition": row["condition"],
        })
    if not contexts or any(context.key != contexts[0].key for context in contexts):
        raise ValueError("cohort contains inconsistent workload/host/software contexts")
    ordered.sort(key=lambda item: item["observed_at_s"])
    if len({row["run_id"] for row in ordered}) != len(ordered):
        raise ValueError("duplicate trial IDs")
    return validated, ordered


def _attested_healthy(row: dict) -> bool:
    return (row["condition"] == "baseline" and
            not row["cpu_treatment_verified"] and
            not row["storage_treatment_verified"])


def _add_healthy(bank: WorkloadCalibrationBank, row: dict, sequence: int) -> None:
    if not _attested_healthy(row):
        raise ValueError("only independently verified no-helper baseline trials can update calibration")
    bank.add_verified_healthy_probe(VerifiedHealthyProbe(
        probe_id=row["run_id"], context=row["context"], trial=_trial(row),
        sequence=sequence, observed_at_s=row["observed_at_s"],
        evidence_source="randomized_no_helper_baseline_with_verified_manifest",
        evidence_ref=f"parent={row['parent_manifest_sha256']};child={row['child_manifest_sha256']}",
    ))


def _metrics(rows: list[dict], key: str) -> dict:
    tp = sum(row["ground_truth_cpu"] and row["predictions"][key] for row in rows)
    fp = sum(not row["ground_truth_cpu"] and row["predictions"][key] for row in rows)
    tn = sum(not row["ground_truth_cpu"] and not row["predictions"][key] for row in rows)
    fn = sum(row["ground_truth_cpu"] and not row["predictions"][key] for row in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "cpu_top1_localization_accuracy": recall,
    }


def _bootstrap(rows: list[dict], key: str, *, seed: int, draws: int = 5000) -> dict:
    blocks = sorted({row["block"] for row in rows})
    by_block = {block: [row for row in rows if row["block"] == block] for block in blocks}
    rng = random.Random(seed)
    metrics = {name: [] for name in ("precision", "recall", "f1", "false_positive_rate")}
    for _ in range(draws):
        sample = [row for block in rng.choices(blocks, k=len(blocks)) for row in by_block[block]]
        result = _metrics(sample, key)
        for name in metrics:
            metrics[name].append(result[name])
    return {name: [statistics.quantiles(values, n=100)[1],
                   statistics.quantiles(values, n=100)[98]]
            for name, values in metrics.items()}


def _distribution(values: list[float]) -> dict:
    values = [float(value) for value in values]
    if not values:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None}
    median = statistics.median(values)
    return {"count": len(values), "median": median,
            "mad": statistics.median(abs(value - median) for value in values),
            "min": min(values), "max": max(values)}


def _paired_effect(values: list[float], *, seed: int, draws: int = 5000) -> dict:
    result = _distribution(values)
    if not values:
        result["median_bootstrap_95pct"] = None
        return result
    rng = random.Random(seed)
    medians = [statistics.median(rng.choices(values, k=len(values))) for _ in range(draws)]
    result["median_bootstrap_95pct"] = [
        statistics.quantiles(medians, n=100)[1],
        statistics.quantiles(medians, n=100)[98],
    ]
    return result


def _paired_model_load_effects(rows: list[dict]) -> dict[str, list[float]]:
    by_block: dict[int, dict[str, float]] = {}
    for row in rows:
        by_block.setdefault(int(row["block"]), {})[row["condition"]] = float(row["model_load_s"])
    effects = {}
    for condition in ("cpu", "storage", "combined", "recovery"):
        effects[condition] = [values[condition] - values["baseline"]
                              for values in by_block.values()
                              if "baseline" in values and condition in values]
    return effects


def evaluate(development_dir: Path, heldout_dir: Path, schema_path: Path) -> dict:
    development, development_rows = _load_ordered_trials(development_dir, schema_path)
    heldout, heldout_rows = _load_ordered_trials(heldout_dir, schema_path)
    if development["cohort_id"] == heldout["cohort_id"]:
        raise ValueError("development and held-out cohorts must be independent")
    if development_rows[0]["context"].key != heldout_rows[0]["context"].key:
        raise ValueError("exact model/workload/host/software context mismatch")

    baseline_rows = [row for row in development_rows if _attested_healthy(row)]
    if len(baseline_rows) < 5:
        raise ValueError("development cohort needs at least five independent healthy probes")
    static_bank = WorkloadCalibrationBank()
    online_bank = WorkloadCalibrationBank()
    for sequence, row in enumerate(baseline_rows, start=1):
        _add_healthy(static_bank, row, sequence)
        _add_healthy(online_bank, row, sequence)
    frozen = static_bank.get_profile(development_rows[0]["context"],
                                     now_s=heldout_rows[0]["observed_at_s"])
    if frozen is None:
        raise ValueError("development healthy profile is stale or in the future")
    phase_band = frozen.bands.get("phase.model_load")
    wait_band = frozen.bands.get("signal.process_runnable_wait_fraction")
    if phase_band is None or wait_band is None:
        raise ValueError("development controls lack required phase/scheduler signals")
    healthy_wait = [row["process_runnable_wait_fraction"] for row in baseline_rows
                    if row["process_runnable_wait_fraction"] is not None]
    if len(healthy_wait) < 5:
        raise ValueError("fewer than five independent scheduler-wait controls")

    result_rows = []
    next_sequence = len(baseline_rows) + 1
    for row in heldout_rows:
        trial = _trial(row)
        static_decision = static_bank.diagnose(trial, row["context"], now_s=row["observed_at_s"])
        online_decision = online_bank.diagnose(trial, row["context"], now_s=row["observed_at_s"])
        static_findings = list(static_decision.findings)
        online_findings = list(online_decision.findings)
        static_cpu = any(f.category == "cpu_model_load" and f.classification == "root_cause_candidate"
                         for f in static_findings)
        online_cpu = any(f.category == "cpu_model_load" and f.classification == "root_cause_candidate"
                         for f in online_findings)
        predictions = {
            "development_phase_only": phase_band.is_high_outlier(row["model_load_s"]),
            "development_independent_scheduler_threshold": (
                row["process_runnable_wait_fraction"] is not None and
                row["process_runnable_wait_fraction"] > max(healthy_wait)),
            "frozen_context_engine_cpu": static_cpu,
            "chronological_online_context_engine_cpu": online_cpu,
        }
        result_rows.append({
            **{key: row[key] for key in ("run_id", "block", "condition", "model_load_s",
                                         "cpu_treatment_verified", "storage_treatment_verified")},
            "ground_truth_cpu": bool(row["cpu_treatment_verified"]),
            "predictions": predictions,
            "static_abstained": static_decision.abstained,
            "online_abstained": online_decision.abstained,
            "static_findings": [vars(f) for f in static_findings],
            "online_findings": [vars(f) for f in online_findings],
            "static_profile_version": static_decision.profile_version,
            "online_profile_version": online_decision.profile_version,
            "input_manifest_sha256": row["parent_manifest_sha256"],
        })
        # An independently randomized, helper-free baseline can be admitted
        # only after its own diagnosis. No condition's future observation is used.
        if _attested_healthy(row):
            _add_healthy(online_bank, row, next_sequence)
            next_sequence += 1

    method_keys = {
        "development_phase_only": "development_phase_only",
        "development_independent_scheduler_threshold": "development_independent_scheduler_threshold",
        "frozen_context_engine": "frozen_context_engine_cpu",
        "chronological_online_context_engine": "chronological_online_context_engine_cpu",
    }
    methods = {}
    for name, key in method_keys.items():
        methods[name] = _metrics(result_rows, key)
        methods[name]["block_bootstrap_95pct"] = _bootstrap(result_rows, key, seed=20261230)
        methods[name]["abstention_rate"] = statistics.mean(
            row["static_abstained" if name != "chronological_online_context_engine" else "online_abstained"]
            for row in result_rows)
        methods[name]["decision_coverage"] = 1 - methods[name]["abstention_rate"]
        methods[name]["fault_detection_coverage"] = methods[name]["recall"]
        positives = [row for row in result_rows if row["ground_truth_cpu"]]
        abstain_key = "static_abstained" if name != "chronological_online_context_engine" else "online_abstained"
        methods[name]["positive_abstention_rate"] = (
            sum(row[abstain_key] for row in positives) / len(positives) if positives else None)

    effects = {}
    for condition, differences in _paired_model_load_effects(heldout_rows).items():
        effects[condition] = _paired_effect(differences, seed=20261230 + len(effects))

    return {
        "evaluation_type": "chronological_exact_context_calibration_cpu_localization",
        "development_cohort": development["cohort_id"],
        "development_summary_sha256": sha256_file(development_dir / "cohort-summary.json"),
        "heldout_cohort": heldout["cohort_id"],
        "heldout_summary_sha256": sha256_file(heldout_dir / "cohort-summary.json"),
        "model": development["model"], "model_revision": development["model_revision"],
        "exact_context_key": development_rows[0]["context"].key,
        "development_healthy_probe_count": len(baseline_rows),
        "heldout_trial_count": len(result_rows),
        "heldout_healthy_probes_admitted_chronologically": sum(_attested_healthy(r) for r in heldout_rows),
        "healthy_probe_policy": "independent randomized baseline condition, completed verified parent/child manifests, no CPU or storage helper verified; diagnosis occurs before admission",
        "calibration": {"version_after_development": frozen.version,
                        "phase_model_load_band": vars(phase_band),
                        "process_runnable_wait_band": vars(wait_band),
                        "max_healthy_wait_threshold": max(healthy_wait),
                        "post_phase_latency_measurement": "not measured by this offline evaluator"},
        "methods": methods,
        "paired_model_load_fault_minus_baseline_s": effects,
        "fault_delivery": {
            condition: sum(row["condition"] == condition and row["storage_treatment_verified"]
                           for row in result_rows)
            for condition in ("storage", "combined")
        } | {
            condition + "_cpu": sum(row["condition"] == condition and row["cpu_treatment_verified"]
                                     for row in result_rows)
            for condition in ("cpu", "combined")
        },
        "limitations": [
            "The engine is scored for CPU root-cause localization only; the runner's verified storage helper is treatment delivery, not a diagnostic input.",
            "No storage root-cause metric is reported because direct-read helper counters are independent ground truth and cannot be fed to the engine.",
            "This five-block single-guest cohort does not measure fleet generalization or onset-to-alert latency.",
            "Healthy baseline admission uses the randomized intervention schedule and completed no-helper manifests, not diagnostic predictions or future trials.",
        ],
        "trials": result_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True,
                        help="development cohort directory containing cohort-summary.json")
    parser.add_argument("--heldout", type=Path, required=True,
                        help="independent held-out cohort directory containing cohort-summary.json")
    parser.add_argument("--schema", type=Path,
                        default=Path(__file__).with_name("experiment-record.schema.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = evaluate(args.development, args.heldout, args.schema)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(f"Evaluation: {args.output}")
    print(f"Held-out trials: {result['heldout_trial_count']}")
    for method, metrics in result["methods"].items():
        print(f"{method}: TP={metrics['tp']} FP={metrics['fp']} TN={metrics['tn']} FN={metrics['fn']} F1={metrics['f1']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
