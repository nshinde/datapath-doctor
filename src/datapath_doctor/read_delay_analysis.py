"""Verify and summarize balanced application-level read-delay cohorts."""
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


def analyze_cohort(cohort_dir: str | Path, schema: dict) -> dict:
    cohort_dir = Path(cohort_dir).resolve()
    cohort = json.loads((cohort_dir / "cohort-summary.json").read_text(encoding="utf-8"))
    by_block: dict[int, dict[str, dict]] = {}
    trials = []
    for item in cohort["results"]:
        trial_dir = Path(item["trial_dir"]).resolve()
        if trial_dir.parent != cohort_dir:
            raise ValueError("trial directory escaped cohort root")
        if item["status"] != "completed" or not item["manifest"]:
            raise ValueError("cohort has a failed or timed-out run")
        manifest_path = Path(item["manifest"]).resolve()
        if trial_dir not in manifest_path.parents:
            raise ValueError("manifest path escaped trial directory")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_record(manifest, schema, manifest_path.parent)
        raw = json.loads((manifest_path.parent / "raw.json").read_text(encoding="utf-8"))
        delay = raw.get("application_read_delay")
        condition = item["condition"]
        expected_enabled = condition == "fault"
        if manifest["fault_injection"]["enabled"] != expected_enabled:
            raise ValueError("fault label disagrees with the child manifest")
        if delay is None:
            raise ValueError("missing independent delay telemetry")
        if condition == "fault":
            if delay["read_chunks"] != 118 or delay["requested_delay_s"] < 2.9:
                raise ValueError("injected read-delay chunks or request total do not match the plan")
            if abs(delay["realized_delay_s"] - delay["requested_delay_s"]) > 0.05:
                raise ValueError("realized sleep differs from requested injected sleep")
        elif delay["requested_delay_s"] != 0 or delay["realized_delay_s"] != 0:
            raise ValueError("baseline or recovery unexpectedly recorded injected delay")
        row = {**item, "realized_delay_s": delay["realized_delay_s"]}
        trials.append(row)
        by_block.setdefault(int(item["block"]), {})[condition] = row
    if not cohort["complete"] or len(trials) != 15:
        raise ValueError("expected a complete 15-trial cohort")
    if any(set(conditions) != {"baseline", "fault", "recovery"}
           for conditions in by_block.values()) or len(by_block) != 5:
        raise ValueError("balanced blocks are incomplete")

    paired = []
    for block, conditions in sorted(by_block.items()):
        baseline = conditions["baseline"]["storage_read_s"]
        fault = conditions["fault"]["storage_read_s"]
        recovery = conditions["recovery"]["storage_read_s"]
        paired.append({"block": block, "fault_minus_baseline_s": fault - baseline,
                       "recovery_minus_baseline_s": recovery - baseline})
    result = {
        "cohort_id": cohort["cohort_id"], "complete": True,
        "fault_label_validation": "all five fault runs have 118 chunks and independently measured sleep within 50 ms of requested total",
        "storage_read_s_by_condition": {
            condition: distribution(item["storage_read_s"] for item in trials
                                    if item["condition"] == condition)
            for condition in ("baseline", "fault", "recovery")
        },
        "realized_delay_s_by_condition": {
            condition: distribution(item["realized_delay_s"] for item in trials
                                    if item["condition"] == condition)
            for condition in ("baseline", "fault", "recovery")
        },
        "paired_block_differences": paired,
        "fault_minus_baseline_s": distribution(row["fault_minus_baseline_s"] for row in paired),
        "recovery_minus_baseline_s": distribution(row["recovery_minus_baseline_s"] for row in paired),
        "interpretation_limit": cohort["scope"] + "; cache condition is unknown.",
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort_dir", type=Path)
    parser.add_argument("--schema", type=Path,
                        default=Path("experiments/research/experiment-record.schema.json"))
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
