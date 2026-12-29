"""Validate and summarize balanced storage-contention experiment cohorts."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from datapath_doctor.experiment_evidence import validate_record


def distribution(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None}
    median = statistics.median(values)
    return {"count": len(values), "median": median,
            "mad": statistics.median(abs(value - median) for value in values),
            "min": min(values), "max": max(values)}


def paired_differences(results, condition_a, condition_b, metric):
    by_block = {}
    for trial in results:
        value = trial.get(metric)
        if trial.get("status") != "completed" or value is None:
            continue
        by_block.setdefault(trial["block"], {})[trial["condition"]] = float(value)
    return [values[condition_a] - values[condition_b]
            for _, values in sorted(by_block.items())
            if condition_a in values and condition_b in values]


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
        io = raw.get("model_load_process_io_delta") or {}
        results.append({
            "block": result["block"], "condition": result["condition"],
            "status": result["status"], "model_load_s": result.get("model_load_s"),
            "model_load_read_bytes": io.get("read_bytes"),
            "helper_read_bytes": raw.get("helper_read_bytes"),
            "block_sector_delta": raw.get("block_device_sector_delta"),
            "fault_delivery_verified": raw.get("fault_delivery_independently_verified", False),
        })
    conditions = {}
    for condition in ("baseline", "fault", "recovery"):
        trials = [trial for trial in results if trial["condition"] == condition]
        conditions[condition] = {
            "model_load_s": distribution(trial["model_load_s"] for trial in trials),
            "model_load_read_bytes": distribution(trial["model_load_read_bytes"] for trial in trials),
            "completed_trials": sum(trial["status"] == "completed" for trial in trials),
            "fault_delivery_verified_trials": sum(trial["fault_delivery_verified"] for trial in trials),
        }
    paired = paired_differences(results, "fault", "baseline", "model_load_s")
    recovery = paired_differences(results, "recovery", "baseline", "model_load_s")
    return {
        "cohort_id": summary.get("cohort_id"), "seed": summary.get("seed"),
        "complete": summary.get("complete", False),
        "balanced_blocks": len({trial["block"] for trial in results}),
        "conditions": conditions,
        "paired_fault_minus_baseline_s": distribution(paired),
        "paired_recovery_minus_baseline_s": distribution(recovery),
        "all_fault_delivery_verified": all(
            trial["fault_delivery_verified"] for trial in results if trial["condition"] == "fault"
        ) and any(trial["condition"] == "fault" for trial in results),
        "trials": results,
        "interpretation_limit": (
            "This summary validates evidence and reports distributions. It does not infer a root cause or generalize beyond this cohort."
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
