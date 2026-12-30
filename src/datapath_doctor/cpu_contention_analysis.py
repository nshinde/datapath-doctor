"""Validate and summarize a balanced CPU-contention startup cohort."""
from __future__ import annotations

import json
import statistics
import argparse
from pathlib import Path

from datapath_doctor.experiment_evidence import validate_record
from datapath_doctor.inference_diagnostics import InferenceTrial, Signal, diagnose, fit_baseline


def _distribution(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None}
    median = statistics.median(values)
    return {"count": len(values), "median": median,
            "mad": statistics.median(abs(value - median) for value in values),
            "min": min(values), "max": max(values)}


def analyze_cohort(cohort_dir: str | Path, schema: dict) -> dict:
    cohort_dir = Path(cohort_dir).resolve()
    summary = json.loads((cohort_dir / "cohort-summary.json").read_text(encoding="utf-8"))
    results = summary["results"]
    by_block: dict[int, dict[str, dict]] = {}
    helper_fractions = []
    inference_trials = []
    for result in results:
        run_dir = Path(result["run_dir"]).resolve()
        if run_dir.parent != cohort_dir:
            raise ValueError("trial directory escaped the cohort root")
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_record(manifest, schema, run_dir)
        raw = json.loads((run_dir / "raw.json").read_text(encoding="utf-8"))
        child_rel = raw.get("target_child_manifest")
        if not child_rel:
            raise ValueError(f"target manifest missing in {result['run_id']}")
        child_path = (run_dir / child_rel).resolve()
        if run_dir not in child_path.parents:
            raise ValueError("child manifest escaped its supervisor directory")
        child = json.loads(child_path.read_text(encoding="utf-8"))
        validate_record(child, schema, child_path.parent)
        child_raw = json.loads((child_path.parent / "raw.json").read_text(encoding="utf-8"))
        if child["status"] != "completed" or manifest["status"] != "completed":
            raise ValueError(f"incomplete trial {result['run_id']}")
        condition = result["condition"]
        block = int(result["block"])
        by_block.setdefault(block, {})[condition] = result
        if condition == "fault":
            telemetry = raw["fault_telemetry"]
            if not telemetry["verified_active_helper"] or telemetry["helper_cpu_time_s"] <= 0:
                raise ValueError(f"fault ground truth absent in {result['run_id']}")
            helper_fractions.append(telemetry["helper_cpu_fraction_of_one_core"])
        model_load = next((phase["total_duration_s"] for phase in child_raw["phases"]
                           if phase["phase"] == "model_load" and phase["success"]), None)
        system = child_raw.get("phase_system_signals", {}).get("model_load", {})
        psi = system.get("cpu_psi_some_fraction")
        wait_fraction = system.get("process_runnable_wait_fraction")
        signals = {
            "cpu_psi_some_fraction": Signal(
                float(psi) if psi is not None else None, "proc_pressure_cpu",
                "observed" if psi is not None else "unsupported", "fraction"),
            "process_runnable_wait_fraction": Signal(
                float(wait_fraction) if wait_fraction is not None else None,
                "proc_self_task_schedstat", "observed" if wait_fraction is not None else "unsupported",
                "fraction"),
        }
        inference_trials.append((condition, InferenceTrial(
            phase_s={"model_load": float(model_load)} if model_load is not None else {},
            signals=signals, trial_id=result["run_id"],
        )))

    expected_conditions = {"baseline", "fault", "recovery"}
    if any(set(block) != expected_conditions for block in by_block.values()):
        raise ValueError("a balanced block is incomplete")
    if len(helper_fractions) != 5:
        raise ValueError("expected five independently verified fault trials")

    paired = []
    for block, conditions in sorted(by_block.items()):
        baseline = conditions["baseline"]["model_load_s"]
        fault = conditions["fault"]["model_load_s"]
        recovery = conditions["recovery"]["model_load_s"]
        paired.append({"block": block,
                       "fault_minus_baseline_s": fault - baseline,
                       "recovery_minus_baseline_s": recovery - baseline,
                       "fault_to_baseline_ratio": fault / baseline,
                       "recovery_to_baseline_ratio": recovery / baseline})
    by_condition = {
        condition: _distribution(row["model_load_s"] for row in results
                                 if row["condition"] == condition)
        for condition in ("baseline", "fault", "recovery")
    }
    psi_by_condition = {}
    runqueue_wait_by_condition = {}
    for condition in ("baseline", "fault", "recovery"):
        psi_by_condition[condition] = _distribution(
            trial.signals["cpu_psi_some_fraction"].value
            for current_condition, trial in inference_trials
            if current_condition == condition and
            trial.signals["cpu_psi_some_fraction"].status == "observed"
        )
        runqueue_wait_by_condition[condition] = _distribution(
            trial.signals["process_runnable_wait_fraction"].value
            for current_condition, trial in inference_trials
            if current_condition == condition and
            trial.signals["process_runnable_wait_fraction"].status == "observed"
        )
    healthy_trials = [trial for condition, trial in inference_trials if condition == "baseline"]
    baseline_bands = fit_baseline(healthy_trials)
    candidate_summary = {}
    for condition, trial in inference_trials:
        findings = diagnose(trial, baseline_bands)
        candidate_summary.setdefault(condition, []).append({
            "trial_id": trial.trial_id,
            "findings": [{"category": finding.category,
                          "classification": finding.classification,
                          "confidence": finding.confidence}
                         for finding in findings],
        })
    return {
        "cohort_id": summary["cohort_id"], "sample_count_per_condition": 5,
        "complete": bool(summary["complete"]),
        "condition_distributions_model_load_s": by_condition,
        "paired_block_differences": paired,
        "paired_fault_minus_baseline_s": _distribution(
            row["fault_minus_baseline_s"] for row in paired),
        "paired_recovery_minus_baseline_s": _distribution(
            row["recovery_minus_baseline_s"] for row in paired),
        "verified_helper_cpu_fraction_of_one_core": _distribution(helper_fractions),
        "cpu_psi_some_fraction_by_condition": psi_by_condition,
        "process_runnable_wait_fraction_by_condition": runqueue_wait_by_condition,
        "prototype_candidate_outputs": candidate_summary,
        "interpretation_limit": (
            "This pilot verifies an active CPU contender and a model-load timing change. "
            "It does not isolate deserialization from file-read work, establish a universal "
            "threshold, or report held-out diagnostic accuracy."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort_dir", type=Path)
    parser.add_argument("--schema", type=Path, default=Path(
        "experiments/research/experiment-record.schema.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = analyze_cohort(args.cohort_dir, json.loads(args.schema.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(args.output)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
