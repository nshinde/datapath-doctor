"""Summarize paired instrumentation overhead with block-bootstrap intervals."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path


def distribution(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None}
    median = statistics.median(values)
    return {"count": len(values), "median": median,
            "mad": statistics.median(abs(x - median) for x in values),
            "min": min(values), "max": max(values)}


def percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def analyze_summary(summary: dict, bootstrap_seed: int = 73027,
                    draws: int = 10000) -> dict:
    if draws < 100:
        raise ValueError("draws must be at least 100")
    metrics = {}
    rng = random.Random(bootstrap_seed)
    for metric in ("model_ready_elapsed_s", "first_token_latency_s"):
        by_block = {}
        for row in summary.get("results", []):
            value = row.get(metric)
            if row.get("status") == "completed" and value is not None:
                by_block.setdefault(int(row["block"]), {})[row["condition"]] = float(value)
        pairs = [(values["instrumented"], values["control"])
                 for _, values in sorted(by_block.items())
                 if set(values) == {"instrumented", "control"}]
        differences = [instrumented - control for instrumented, control in pairs]
        percentages = [(instrumented / control - 1) * 100
                       for instrumented, control in pairs if control != 0]
        boot_diff = []
        boot_pct = []
        if pairs:
            for _ in range(draws):
                sampled = [rng.choice(pairs) for _ in pairs]
                sampled_diff = [a - b for a, b in sampled]
                sampled_pct = [(a / b - 1) * 100 for a, b in sampled if b != 0]
                boot_diff.append(statistics.median(sampled_diff))
                if sampled_pct:
                    boot_pct.append(statistics.median(sampled_pct))
        metrics[metric] = {
            "valid_pairs": len(pairs),
            "instrumented": distribution([a for a, _ in pairs]),
            "control": distribution([b for _, b in pairs]),
            "paired_instrumented_minus_control": distribution(differences),
            "paired_overhead_percent": distribution(percentages),
            "median_difference_bootstrap_95pct": [
                percentile(boot_diff, 0.025), percentile(boot_diff, 0.975),
            ],
            "median_percent_overhead_bootstrap_95pct": [
                percentile(boot_pct, 0.025), percentile(boot_pct, 0.975),
            ],
        }
    return {
        "analysis_type": "paired_instrumentation_overhead_block_bootstrap",
        "cohort_id": summary.get("cohort_id"),
        "model": summary.get("model"),
        "model_revision": summary.get("model_revision"),
        "source_commit": summary.get("source_commit"),
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_draws": draws,
        "metrics": metrics,
        "limitations": [
            "Percentile intervals resample paired blocks and are descriptive with five pairs.",
            "This estimates the startup runner measurement bundle, not all production diagnostic-engine overhead.",
            "Cache state remains unknown; paired differences do not identify a storage cause.",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-seed", type=int, default=73027)
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args(argv)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    result = analyze_summary(summary, args.bootstrap_seed, args.draws)
    result["input_summary_sha256"] = hashlib.sha256(args.summary.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
