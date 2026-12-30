"""Benchmark post-phase inference diagnosis computation on recorded trials.

This measures rule-processing time after phase/signal records exist. It does
not measure fault-onset-to-alert latency or telemetry collection overhead.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datapath_doctor.inference_diagnostics import (
    InferenceTrial, Signal, diagnose, fit_baseline,
)
from experiments.research.memory_pressure_evaluation import load_trials


def summarize(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "median": None, "mad": None, "p95": None,
                "p99": None, "min": None, "max": None}
    median = statistics.median(values)
    ordered = sorted(values)
    def quantile(probability):
        index = (len(ordered) - 1) * probability
        lower = int(index)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)
    return {"count": len(values), "median": median,
            "mad": statistics.median(abs(value - median) for value in values),
            "p95": quantile(0.95), "p99": quantile(0.99),
            "min": min(values), "max": max(values)}


def trial_from_row(row: dict) -> InferenceTrial:
    psi = row.get("cgroup_memory_psi_some_fraction")
    return InferenceTrial(
        phase_s={"model_load": row["model_load_s"]},
        signals={"cgroup_memory_psi_some_fraction": Signal(
            psi, "cgroup memory PSI / model_load duration",
            status="observed" if psi is not None else "missing", unit="fraction",
        )},
        trial_id=row.get("run_id", ""),
    )


def benchmark(rows: list[dict], *, iterations: int = 1000,
              warmup: int = 100, bootstrap_seed: int = 9917,
              bootstrap_draws: int = 5000) -> dict:
    if iterations < 1 or warmup < 0 or bootstrap_draws < 100:
        raise ValueError("iterations must be positive, warmup nonnegative, and bootstrap_draws >= 100")
    controls = [row for row in rows if row.get("condition") == "baseline"
                and row.get("status") == "completed" and row.get("model_load_s") is not None]
    scored = [row for row in rows if row.get("condition") != "baseline"
              and row.get("status") == "completed" and row.get("model_load_s") is not None]
    if len(controls) < 5 or not scored:
        raise ValueError("need at least five completed baseline controls and one scored trial")
    bands = fit_baseline(trial_from_row(row) for row in controls)
    time_band = bands["phase.model_load"]
    psi_band = bands["signal.cgroup_memory_psi_some_fraction"]
    psi_threshold = max(row["cgroup_memory_psi_some_fraction"] for row in controls
                        if row.get("cgroup_memory_psi_some_fraction") is not None)
    methods = {
        "phase_timing_only": lambda trial, row: time_band.is_high_outlier(
            trial.phase_s["model_load"]),
        "independent_psi_threshold": lambda trial, row: row[
            "cgroup_memory_psi_some_fraction"] > psi_threshold,
        "evidence_engine": lambda trial, row: diagnose(trial, bands),
    }
    per_trial = {name: [] for name in methods}
    all_samples = {name: [] for name in methods}
    for row in scored:
        trial = trial_from_row(row)
        for name, operation in methods.items():
            for _ in range(warmup):
                operation(trial, row)
            samples = []
            for _ in range(iterations):
                started = time.perf_counter_ns()
                operation(trial, row)
                samples.append(time.perf_counter_ns() - started)
            all_samples[name].extend(samples)
            per_trial[name].append(statistics.median(samples))
    rng = random.Random(bootstrap_seed)
    result_methods = {}
    for name in methods:
        trial_medians = per_trial[name]
        boot = [statistics.median(rng.choices(trial_medians, k=len(trial_medians)))
                for _ in range(bootstrap_draws)]
        result_methods[name] = {
            "per_call_latency_ns": summarize(all_samples[name]),
            "per_trial_median_latency_ns": summarize(trial_medians),
            "median_per_trial_bootstrap_95pct_ns": [
                sorted(boot)[int(0.025 * (len(boot) - 1))],
                sorted(boot)[int(0.975 * (len(boot) - 1))],
            ],
        }
    return {
        "benchmark_type": "post_phase_diagnostic_computation_latency",
        "calibration_control_count": len(controls),
        "scored_trial_count": len(scored),
        "iterations_per_trial_method": iterations,
        "warmup_iterations_per_trial_method": warmup,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_draws": bootstrap_draws,
        "calibration": {"model_load_band": vars(time_band),
                        "cgroup_memory_psi_band": vars(psi_band),
                        "psi_threshold_max_healthy": psi_threshold},
        "methods": result_methods,
        "limitations": [
            "Measures rule computation only after all phase and subsystem records exist.",
            "Does not measure fault-onset-to-alert latency, collection cost, serialization, or serving integration.",
            "Repeated calls per trial are microbenchmark samples; bootstrap resamples the ten scored trial medians.",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("experiment-record.schema.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--bootstrap-seed", type=int, default=9917)
    parser.add_argument("--bootstrap-draws", type=int, default=5000)
    args = parser.parse_args(argv)
    rows = load_trials(args.cohort, args.schema)
    result = benchmark(rows, iterations=args.iterations, warmup=args.warmup,
                       bootstrap_seed=args.bootstrap_seed,
                       bootstrap_draws=args.bootstrap_draws)
    summary = args.cohort / "cohort-summary.json"
    result["cohort_id"] = json.loads(summary.read_text())["cohort_id"]
    result["input_summary_sha256"] = hashlib.sha256(summary.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
