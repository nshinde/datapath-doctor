"""Validate and summarize a two-client inference queue experiment."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from datapath_doctor.experiment_evidence import sha256_file, validate_record

CONDITIONS = ("baseline", "burst", "recovery")
METRICS = ("queue_wait_s", "end_to_end_latency_s", "service_wall_s", "cuda_event_execution_s")


def distribution(values):
    values = [float(v) for v in values]
    if not values:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None}
    median = statistics.median(values)
    return {"count": len(values), "median": median,
            "mad": statistics.median(abs(value - median) for value in values),
            "min": min(values), "max": max(values)}


def analyze_raw(raw):
    trials = raw.get("trials")
    if not isinstance(trials, list) or not trials:
        raise ValueError("queue cohort contains no successful trials")
    by_block_condition = {}
    for trial in trials:
        key = (trial.get("block"), trial.get("condition"))
        if key in by_block_condition or key[1] not in CONDITIONS:
            raise ValueError("duplicate or unknown block/condition")
        requests = trial.get("requests")
        if not isinstance(requests, list) or len(requests) != 2:
            raise ValueError("each trial must contain two requests")
        if any(request.get("output_tokens") != 1 for request in requests):
            raise ValueError("each request must return exactly one token")
        by_block_condition[key] = requests
    blocks = sorted({block for block, _ in by_block_condition})
    if not blocks or len(by_block_condition) != 3 * len(blocks):
        raise ValueError("every block must contain baseline, burst and recovery")
    for block in blocks:
        for condition in CONDITIONS:
            if (block, condition) not in by_block_condition:
                raise ValueError("incomplete balanced block")
    for block in blocks:
        baseline, burst, recovery = (by_block_condition[(block, condition)] for condition in CONDITIONS)
        if any(item["outstanding_requests_ahead_at_enqueue"] != 0 for item in baseline + recovery):
            raise ValueError("baseline or recovery unexpectedly overlapped prior requests")
        if sum(item["outstanding_requests_ahead_at_enqueue"] > 0 for item in burst) != 1:
            raise ValueError("burst did not independently establish one request waiting behind another")

    condition_summary = {}
    block_medians = {}
    for condition in CONDITIONS:
        requests = [request for block in blocks for request in by_block_condition[(block, condition)]]
        condition_summary[condition] = {metric: distribution(r[metric] for r in requests) for metric in METRICS}
        block_medians[condition] = {
            block: {metric: statistics.median(r[metric] for r in by_block_condition[(block, condition)])
                    for metric in METRICS}
            for block in blocks
        }
    paired = {}
    for condition in ("burst", "recovery"):
        paired[condition + "_minus_baseline"] = {
            metric: distribution(block_medians[condition][block][metric] -
                                 block_medians["baseline"][block][metric]
                                 for block in blocks)
            for metric in METRICS
        }
    return {"block_count": len(blocks), "request_count": len(trials) * 2,
            "condition_distributions": condition_summary, "paired_block_differences": paired,
            "validation": {"balanced_blocks": True, "two_requests_per_trial": True,
                           "burst_overlap_verified_in_every_block": True,
                           "baseline_recovery_overlap_absent": True,
                           "one_token_each_request": True},
            "statistics": "median, median absolute deviation, minimum and maximum; paired condition differences use block medians"}


def analyze_run(run_dir: Path):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    schema_path = Path(__file__).resolve().parents[2] / "experiments/research/experiment-record.schema.json"
    validate_record(manifest, json.loads(schema_path.read_text(encoding="utf-8")), run_dir)
    if manifest.get("status") != "completed":
        raise ValueError("queue cohort manifest is not completed")
    raw_path = run_dir / "raw.json"
    summary = analyze_raw(json.loads(raw_path.read_text(encoding="utf-8")))
    summary["run_id"] = manifest["run_id"]
    summary["source_commit"] = manifest["source"]["commit"]
    summary["raw_sha256"] = sha256_file(raw_path)
    return summary


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    summary = analyze_run(args.run_dir)
    encoded = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
        print(args.output)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
