"""Validate and analyze balanced CPU/storage and combined startup trials."""
from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

from datapath_doctor.experiment_evidence import sha256_file, validate_record
from datapath_doctor.inference_diagnostics import InferenceTrial, Signal, diagnose, fit_baseline

CONDITIONS = ("baseline", "storage", "cpu", "combined", "recovery")


def distribution(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None}
    median = statistics.median(values)
    return {"count": len(values), "median": median,
            "mad": statistics.median(abs(value - median) for value in values),
            "min": min(values), "max": max(values)}


def paired_effects(block_values):
    """Return condition effects and the 2x2 CPU/storage interaction by block."""
    blocks = sorted(block_values)
    expected = set(CONDITIONS)
    if not blocks or any(set(block_values[block]) != expected for block in blocks):
        raise ValueError("paired effects require all five conditions in every block")
    effects = {
        condition + "_minus_baseline": [block_values[block][condition] - block_values[block]["baseline"]
                                         for block in blocks]
        for condition in ("storage", "cpu", "combined", "recovery")
    }
    effects["combined_interaction"] = [
        block_values[block]["combined"] - block_values[block]["cpu"]
        - block_values[block]["storage"] + block_values[block]["baseline"]
        for block in blocks
    ]
    return {name: {"values": values, **distribution(values)} for name, values in effects.items()}


def _cpu_signals(child_raw):
    system = child_raw.get("phase_system_signals", {}).get("model_load", {})
    signals = {}
    if system.get("cpu_psi_some_fraction") is not None:
        signals["cpu_psi_some_fraction"] = Signal(
            float(system["cpu_psi_some_fraction"]), "system-wide CPU PSI", "observed", "fraction")
    if system.get("process_runnable_wait_fraction") is not None:
        signals["process_runnable_wait_fraction"] = Signal(
            float(system["process_runnable_wait_fraction"]),
            "proc_self_task_schedstat", "observed", "fraction")
    return signals


def cohort_limitations(model_name: str) -> list[str]:
    return [
        f"One A100 guest and one {model_name} startup workload; five randomized blocks.",
        "The storage helper reads the guest root ext4 device, not the attached virtiofs path.",
        "CPU helper delivery is verified, but system-wide CPU PSI cannot attribute pressure to the model process.",
        "Same-cohort rule outcomes are exploratory and do not estimate held-out accuracy.",
    ]


def analyze_cohort(cohort_dir: Path):
    cohort_dir = Path(cohort_dir)
    summary_path = cohort_dir / "cohort-summary.json"
    summary_digest_path = cohort_dir / "cohort-summary.sha256"
    expected_digest = summary_digest_path.read_text(encoding="utf-8").split()[0]
    if sha256_file(summary_path) != expected_digest:
        raise ValueError("cohort summary checksum mismatch")
    cohort_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    source_root = Path(__file__).resolve().parents[2]
    schema_path = source_root / "experiments/research/experiment-record.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    manifests = sorted(cohort_dir.glob("*/manifest.json"))
    if len(manifests) != 25:
        raise ValueError("expected five balanced blocks and 25 trial manifests")
    records = []
    for manifest_path in manifests:
        record = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_record(record, schema, manifest_path.parent)
        raw = json.loads((manifest_path.parent / "raw.json").read_text(encoding="utf-8"))
        records.append((record, raw, manifest_path))
    block_values = {}
    target_read_bytes = {}
    cpu_psi_by_condition = {}
    cpu_psi_block_values = {}
    process_wait_by_condition = {}
    process_wait_block_values = {}
    storage_io_records = []
    cpu_time_records = []
    seen = set()
    for record, raw, path in records:
        block = raw["balanced_block"]
        condition = raw["condition"]
        key = (block, condition)
        if key in seen or condition not in CONDITIONS:
            raise ValueError("duplicate or unexpected condition in balanced block")
        seen.add(key)
        if record["status"] != "completed" or raw["target_status"] != "completed":
            raise ValueError(f"trial did not complete: {path.parent}")
        has_storage = condition in ("storage", "combined")
        has_cpu = condition in ("cpu", "combined")
        if raw["storage_helper"]["verified"] != has_storage:
            raise ValueError(f"storage helper delivery mismatch: {path.parent}")
        if raw["cpu_helper"]["verified"] != has_cpu:
            raise ValueError(f"CPU helper delivery mismatch: {path.parent}")
        block_values.setdefault(block, {})[condition] = raw["target_model_load_s"]
        child_raws = sorted((path.parent / "model-runs").glob("*/raw.json"))
        if len(child_raws) != 1:
            raise ValueError(f"expected one target raw record: {path.parent}")
        child_raw = json.loads(child_raws[0].read_text(encoding="utf-8"))
        io_delta = child_raw.get("phase_system_signals", {}).get("model_load", {}).get("process_io_delta", {})
        target_read_bytes.setdefault(condition, []).append(io_delta.get("read_bytes"))
        cpu_psi = child_raw.get("phase_system_signals", {}).get("model_load", {}).get(
            "cpu_psi_some_fraction")
        cpu_psi_by_condition.setdefault(condition, []).append(cpu_psi)
        cpu_psi_block_values.setdefault(block, {})[condition] = cpu_psi
        process_wait = child_raw.get("phase_system_signals", {}).get("model_load", {}).get(
            "process_runnable_wait_fraction")
        process_wait_by_condition.setdefault(condition, []).append(process_wait)
        process_wait_block_values.setdefault(block, {})[condition] = process_wait
        if raw["storage_helper"]["verified"]:
            storage_io_records.append({"helper_bytes": raw["storage_helper"]["bytes_read"],
                                       "process_read_bytes": raw["storage_helper"]["proc_read_bytes"],
                                       "device_sector_delta": raw["storage_helper"]["device_sector_delta"]})
        if raw["cpu_helper"]["verified"]:
            cpu_time_records.append(raw["cpu_helper"]["cpu_time_s"])
    if set(block_values) != {1, 2, 3, 4, 5} or len(seen) != 25:
        raise ValueError("cohort is not five complete balanced blocks")
    effects = paired_effects(block_values)
    workload = records[0][0]["workload"]
    baseline_trials = []
    for record, raw, manifest_path in records:
        if raw["condition"] != "baseline":
            continue
        child_raw_path = next((path for path in (manifest_path.parent / "model-runs").glob("*/raw.json")), None)
        child_raw = json.loads(child_raw_path.read_text(encoding="utf-8")) if child_raw_path else {}
        signals = _cpu_signals(child_raw)
        if signals:
            baseline_trials.append(InferenceTrial(
                {"model_load": raw["target_model_load_s"]},
                signals,
                trial_id=record["run_id"],
            ))
    development_diagnostics = {condition: {} for condition in ("cpu", "combined")}
    if len(baseline_trials) == 5:
        bands = fit_baseline(baseline_trials)
        for record, raw, manifest_path in records:
            condition = raw["condition"]
            if condition not in development_diagnostics:
                continue
            child_path = next((path for path in (manifest_path.parent / "model-runs").glob("*/raw.json")), None)
            child_raw = json.loads(child_path.read_text(encoding="utf-8")) if child_path else {}
            signals = _cpu_signals(child_raw)
            findings = diagnose(InferenceTrial({"model_load": raw["target_model_load_s"]}, signals,
                                               trial_id=record["run_id"]), bands)
            cpu_findings = [finding for finding in findings if finding.category == "cpu_model_load"]
            outcome = cpu_findings[0].classification if cpu_findings else "no_cpu_model_load_finding"
            development_diagnostics[condition][outcome] = development_diagnostics[condition].get(outcome, 0) + 1
    condition_summary = {
        condition: distribution(raw["target_model_load_s"] for record, raw, _ in records
                                if raw["condition"] == condition)
        for condition in CONDITIONS
    }
    verified_counts = {
        "storage": sum(raw["storage_helper"]["verified"] for _, raw, _ in records),
        "cpu": sum(raw["cpu_helper"]["verified"] for _, raw, _ in records),
    }
    if verified_counts != {"storage": 10, "cpu": 10}:
        raise ValueError("expected independent delivery confirmation in all injected trials")
    return {
        "cohort_id": cohort_summary["cohort_id"],
        "model": workload["model"],
        "model_revision": workload["model_provenance"],
        "source_commits": sorted({record["source"]["commit"] for record, _, _ in records}),
        "block_count": 5, "trial_count": len(records), "condition_distributions": condition_summary,
        "paired_block_effects": effects,
        "same_cohort_cpu_rule_outcomes": {
            "baseline_calibration_trials": len(baseline_trials),
            "fault_trial_classifications": development_diagnostics,
            "interpretation": "exploratory same-cohort application of the current global-PSI corroborator; not held-out accuracy",
        },
        "independent_telemetry": {
            "target_model_read_bytes_by_condition": {
                condition: distribution(values) for condition, values in target_read_bytes.items()
            },
            "verified_storage_helper_bytes": distribution(item["helper_bytes"] for item in storage_io_records),
            "verified_storage_helper_process_read_bytes": distribution(
                item["process_read_bytes"] for item in storage_io_records),
            "verified_device_sector_delta": distribution(item["device_sector_delta"]
                                                          for item in storage_io_records),
            "verified_cpu_helper_cpu_time_s": distribution(cpu_time_records),
            "system_cpu_psi_some_fraction_by_condition": {
                condition: distribution(values) for condition, values in cpu_psi_by_condition.items()
            },
            "process_runnable_wait_fraction_by_condition": {
                condition: distribution(values) for condition, values in process_wait_by_condition.items()
            },
            "process_runnable_wait_fraction_paired_cpu_minus_baseline": distribution(
                process_wait_block_values[block]["cpu"] - process_wait_block_values[block]["baseline"]
                for block in sorted(process_wait_block_values)
                if process_wait_block_values[block].get("cpu") is not None
                and process_wait_block_values[block].get("baseline") is not None
            ),
            "cpu_psi_some_fraction_paired_cpu_minus_baseline": distribution(
                cpu_psi_block_values[block]["cpu"] - cpu_psi_block_values[block]["baseline"]
                for block in sorted(cpu_psi_block_values)
                if cpu_psi_block_values[block].get("cpu") is not None
                and cpu_psi_block_values[block].get("baseline") is not None
            ),
        },
        "delivery_validation": {"storage_confirmed_trials": verified_counts["storage"],
                                "cpu_confirmed_trials": verified_counts["cpu"],
                                "all_target_runs_completed": True,
                                "balanced_conditions": True},
        "source_summary_sha256": expected_digest,
        "trial_manifest_sha256": {path.parent.name: sha256_file(path) for _, _, path in records},
        "statistics": "five paired block differences; median, MAD, full range and individual differences; descriptive only",
        "limitations": cohort_limitations(workload["model"]),
    }


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    analysis = analyze_cohort(args.cohort_dir)
    encoded = json.dumps(analysis, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
        digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
        args.output.with_suffix(".sha256").write_text(f"{digest}  {args.output.name}\n", encoding="utf-8")
        print(f"Analysis: {args.output}\nSHA-256: {digest}")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
