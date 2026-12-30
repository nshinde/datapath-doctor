"""Validate and summarize process-bounded memory allocation cohorts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datapath_doctor.experiment_evidence import validate_record
from datapath_doctor.storage_contention_analysis import distribution, paired_differences


def psi_totals(value):
    if isinstance(value, dict):
        return {key: int(total) for key, total in value.items() if total is not None}
    if not isinstance(value, str):
        return {}
    result = {}
    for line in value.splitlines():
        fields = line.split()
        if not fields:
            continue
        total = next((field.split("=", 1)[1] for field in fields[1:]
                      if field.startswith("total=")), None)
        if total is not None:
            result[fields[0]] = int(total)
    return result


def psi_delta(before, after, level="some"):
    left, right = psi_totals(before), psi_totals(after)
    if level not in left or level not in right:
        return None
    return right[level] - left[level]


def analyze_cohort(cohort_dir: Path, schema_path: Path):
    cohort_dir = Path(cohort_dir)
    summary = json.loads((cohort_dir / "cohort-summary.json").read_text(encoding="utf-8"))
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    results = []
    for result in summary.get("results", []):
        run_dir = Path(result["run_dir"])
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        validate_record(manifest, schema, run_dir)
        raw = json.loads((run_dir / "raw.json").read_text(encoding="utf-8"))
        cg_before = raw.get("cgroup_snapshot_before") or {}
        cg_during = raw.get("cgroup_snapshot_during") or {}
        sys_before = raw.get("system_memory_before") or {}
        sys_after = raw.get("system_memory_after") or {}
        cg_psi = {level: psi_delta(cg_before.get("memory_pressure"),
                                   cg_during.get("memory_pressure"), level)
                  for level in ("some", "full")}
        sys_psi = {level: psi_delta(sys_before.get("memory_psi"),
                                    sys_after.get("memory_psi"), level)
                   for level in ("some", "full")}
        before_events = cg_before.get("memory_events") or {}
        during_events = cg_during.get("memory_events") or {}
        events = {key: (during_events.get(key, 0) - before_events.get(key, 0))
                  for key in set(before_events) | set(during_events)}
        pressure_observed = (any(value is not None and value > 0
                                 for value in (*cg_psi.values(), *sys_psi.values()))
                             or any(value > 0 for key, value in events.items()
                                    if key in {"high", "max", "oom", "oom_kill", "oom_group_kill"}))
        model_io = raw.get("model_load_process_io_delta") or {}
        results.append({
            "block": result["block"], "condition": result["condition"],
            "status": result["status"], "model_load_s": result.get("model_load_s"),
            "model_load_read_bytes": model_io.get("read_bytes"),
            "helper_rss_bytes": raw.get("helper_rss_bytes"),
            "cgroup_memory_current_delta_bytes": raw.get("cgroup_memory_current_delta_bytes"),
            "mem_available_delta_bytes": (
                sys_after.get("mem_available_bytes") - sys_before.get("mem_available_bytes")
                if sys_after.get("mem_available_bytes") is not None
                and sys_before.get("mem_available_bytes") is not None else None
            ),
            "cgroup_psi_delta_us": cg_psi, "system_psi_delta_us": sys_psi,
            "memory_events_delta": events,
            "allocation_verified": raw.get("helper_allocation_verified", False),
            "memory_pressure_observed": pressure_observed,
        })
    conditions = {}
    for condition in ("baseline", "fault", "recovery"):
        trials = [trial for trial in results if trial["condition"] == condition]
        conditions[condition] = {
            "model_load_s": distribution(trial["model_load_s"] for trial in trials),
            "model_load_read_bytes": distribution(trial["model_load_read_bytes"] for trial in trials),
            "helper_rss_bytes": distribution(trial["helper_rss_bytes"] for trial in trials),
            "cgroup_memory_current_delta_bytes": distribution(
                trial["cgroup_memory_current_delta_bytes"] for trial in trials),
            "mem_available_delta_bytes": distribution(trial["mem_available_delta_bytes"] for trial in trials),
            "completed_trials": sum(trial["status"] == "completed" for trial in trials),
            "allocation_verified_trials": sum(trial["allocation_verified"] for trial in trials),
            "memory_pressure_observed_trials": sum(trial["memory_pressure_observed"] for trial in trials),
            "cgroup_some_psi_delta_us": distribution(
                trial["cgroup_psi_delta_us"]["some"] for trial in trials),
            "system_some_psi_delta_us": distribution(
                trial["system_psi_delta_us"]["some"] for trial in trials),
        }
    return {
        "cohort_id": summary.get("cohort_id"), "seed": summary.get("seed"),
        "complete": summary.get("complete", False),
        "balanced_blocks": len({trial["block"] for trial in results}),
        "conditions": conditions,
        "paired_fault_minus_baseline_s": distribution(
            paired_differences(results, "fault", "baseline", "model_load_s")),
        "all_fault_allocations_verified": all(
            trial["allocation_verified"] for trial in results if trial["condition"] == "fault"
        ) and any(trial["condition"] == "fault" for trial in results),
        "any_memory_pressure_observed": any(trial["memory_pressure_observed"] for trial in results),
        "trials": results,
        "interpretation_limit": (
            "Allocation and memory pressure are separate outcomes. This summary does not infer pressure from allocated bytes or infer causality from timing."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--schema", type=Path,
                        default=Path(__file__).resolve().parents[2]
                        / "experiments/research/experiment-record.schema.json")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    result = analyze_cohort(args.cohort_dir, args.schema)
    output = args.output or args.cohort_dir / "analysis.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
