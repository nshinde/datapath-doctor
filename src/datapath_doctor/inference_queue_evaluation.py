"""Held-out application-queue evaluation against timing and threshold baselines."""
from __future__ import annotations

import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

from datapath_doctor.experiment_evidence import sha256_file, validate_record
from datapath_doctor.inference_diagnostics import InferenceTrial, RobustBand, Signal, diagnose
from datapath_doctor.inference_queue_analysis import CONDITIONS


def _requests(raw):
    result = []
    for trial in raw.get("trials", []):
        for request in trial.get("requests", []):
            result.append({**request, "condition": trial.get("condition"),
                           "block": trial.get("block")})
    return result


def _binary_metrics(labels, predictions):
    tp = sum(label and prediction for label, prediction in zip(labels, predictions))
    fp = sum(not label and prediction for label, prediction in zip(labels, predictions))
    tn = sum(not label and not prediction for label, prediction in zip(labels, predictions))
    fn = sum(label and not prediction for label, prediction in zip(labels, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "false_positive_rate": fpr}


def evaluate_requests(development_raw, heldout_raw, *, bootstrap_samples=20000, seed=611):
    development = _requests(development_raw)
    heldout = _requests(heldout_raw)
    baseline = [request for request in development if request["condition"] == "baseline"]
    if len(baseline) < 5 or len({request["block"] for request in baseline}) < 5:
        raise ValueError("development calibration requires five independent baseline blocks")
    if not heldout or any(request["condition"] not in CONDITIONS for request in heldout):
        raise ValueError("held-out requests are missing or contain unknown conditions")
    heldout_conditions = Counter((request["block"], request["condition"]) for request in heldout)
    heldout_blocks = {request["block"] for request in heldout}
    if len(heldout_blocks) < 5 or any(
        heldout_conditions[(block, condition)] != 2
        for block in heldout_blocks for condition in CONDITIONS
    ):
        raise ValueError("held-out data must contain five balanced blocks with two requests per condition")
    wait_band = RobustBand.fit(request["queue_wait_s"] for request in baseline)
    occupancy_band = RobustBand.fit(request["outstanding_requests_ahead_at_enqueue"] for request in baseline)
    baseline_waits = sorted(request["queue_wait_s"] for request in baseline)
    percentile_index = max(0, math.ceil(0.95 * len(baseline_waits)) - 1)
    independent_wait_threshold = baseline_waits[percentile_index]

    labels, timing_predictions, threshold_predictions, engine_predictions = [], [], [], []
    engine_abstentions = []
    engine_localized = []
    positive_latencies = []
    by_block = {}
    evaluated_rows = []
    for request in heldout:
        occupancy = request["outstanding_requests_ahead_at_enqueue"]
        label = request["condition"] == "burst" and occupancy > 0
        timing = wait_band.is_high_outlier(request["queue_wait_s"])
        independent_threshold = (request["queue_wait_s"] > independent_wait_threshold and
                                 occupancy_band.is_high_outlier(float(occupancy)))
        findings = diagnose(InferenceTrial(
            {"queue_wait": float(request["queue_wait_s"])},
            {"outstanding_requests_ahead": Signal(float(occupancy),
                                                   "enqueue_completion_timestamps",
                                                   "observed", "requests")},
            trial_id=request["request_id"],
        ), {"phase.queue_wait": wait_band,
            "signal.outstanding_requests_ahead": occupancy_band})
        queue_findings = [finding for finding in findings if finding.category == "queueing"]
        engine_prediction = any(item.classification == "root_cause_candidate" for item in queue_findings)
        abstained = not engine_prediction
        localized = engine_prediction and any(item.category == "queueing" for item in queue_findings)
        labels.append(label)
        timing_predictions.append(timing)
        threshold_predictions.append(independent_threshold)
        engine_predictions.append(engine_prediction)
        engine_abstentions.append(abstained)
        engine_localized.append(localized)
        if label and engine_prediction:
            positive_latencies.append(request["queue_wait_s"])
        by_block.setdefault(request["block"], []).append({
            "label": label, "engine": engine_prediction,
            "timing": timing, "threshold": independent_threshold,
        })
        evaluated_rows.append({"request_id": request["request_id"], "block": request["block"],
                               "condition": request["condition"], "ground_truth_queue_wait": label,
                               "queue_wait_s": request["queue_wait_s"],
                               "outstanding_requests_ahead": occupancy,
                               "timing_only_alert": timing,
                               "independent_threshold_alert": independent_threshold,
                               "evidence_engine_queue_candidate": engine_prediction,
                               "no_root_cause_candidate": abstained,
                               "explicit_engine_abstention": any(item.classification == "abstain"
                                                                  for item in queue_findings)})
    metrics = {name: _binary_metrics(labels, predictions) for name, predictions in (
        ("timing_only", timing_predictions),
        ("independent_threshold", threshold_predictions),
        ("evidence_engine", engine_predictions),
    )}
    positives = sum(labels)
    metrics["evidence_engine"]["abstention_rate_on_positive_cases"] = (
        sum(abstain and label for abstain, label in zip(engine_abstentions, labels)) / positives
        if positives else None
    )
    metrics["evidence_engine"]["top1_queue_localization_accuracy"] = (
        sum(label and localized for label, localized in zip(labels, engine_localized)) / positives
        if positives else None
    )

    # Block bootstrap preserves the dependence between two requests in a trial
    # and all six requests within each balanced block.
    blocks = sorted(by_block)
    rng = random.Random(seed)
    bootstrap_values = {name: {metric: [] for metric in
                               ("precision", "recall", "f1", "false_positive_rate")}
                        for name in metrics}
    for _ in range(bootstrap_samples):
        sampled = [rng.choice(blocks) for _ in blocks]
        rows = [row for block in sampled for row in by_block[block]]
        sample_labels = [row["label"] for row in rows]
        for name, key in (("evidence_engine", "engine"), ("timing_only", "timing"),
                          ("independent_threshold", "threshold")):
            sample = _binary_metrics(sample_labels, [row[key] for row in rows])
            for metric in bootstrap_values[name]:
                bootstrap_values[name][metric].append(sample[metric])
    bootstrap_intervals = {}
    for name, metric_samples in bootstrap_values.items():
        bootstrap_intervals[name] = {}
        for metric, samples in metric_samples.items():
            samples.sort()
            bootstrap_intervals[name][metric] = [
                samples[int(0.025 * (len(samples) - 1))],
                samples[int(0.975 * (len(samples) - 1))],
            ]
    latency_distribution = ({"count": len(positive_latencies),
                             "median": statistics.median(positive_latencies),
                             "mad": statistics.median(abs(value - statistics.median(positive_latencies))
                                                      for value in positive_latencies),
                             "min": min(positive_latencies), "max": max(positive_latencies)}
                            if positive_latencies else
                            {"count": 0, "median": None, "mad": None, "min": None, "max": None})
    for name in metrics:
        metrics[name]["block_bootstrap_95"] = bootstrap_intervals[name]
    return {
        "development_baseline_requests": len(baseline),
        "heldout_requests": len(heldout),
        "heldout_positive_queue_requests": positives,
        "frozen_development_thresholds": {
            "robust_multiplier": wait_band.multiplier,
            "queue_wait_median_s": wait_band.median,
            "queue_wait_mad_s": wait_band.mad,
            "independent_queue_wait_p95_s": independent_wait_threshold,
            "outstanding_requests_baseline_median": occupancy_band.median,
        },
        "metrics": metrics,
        "queue_wait_at_detected_positive_s": latency_distribution,
        "per_request": evaluated_rows,
        "uncertainty": "95% percentile block bootstrap intervals for precision, recall, F1 and FPR; resamples independent blocks and preserves within-block request dependence",
        "instrumentation_overhead": None,
        "limitations": [
            "Held-out set varies prompt and randomized block seed on one Qwen2.5-0.5B model and one A100 guest.",
            "Positive labels represent an observed second request queued behind an in-flight request in the controlled FIFO runner.",
            "The experiment does not test other serving schedulers, longer requests, multi-GPU systems or root-cause diversity.",
            "Timing-only and independent-threshold baselines are queue-detection baselines, not general diagnostic systems.",
        ],
    }


def _read_validated_run(run_dir: Path):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    schema = Path(__file__).resolve().parents[2] / "experiments/research/experiment-record.schema.json"
    validate_record(manifest, json.loads(schema.read_text(encoding="utf-8")), run_dir)
    if manifest.get("status") != "completed":
        raise ValueError("queue run is not completed")
    return manifest, json.loads((run_dir / "raw.json").read_text(encoding="utf-8"))


def evaluate_runs(development_dir: Path, heldout_dir: Path):
    dev_manifest, development_raw = _read_validated_run(development_dir)
    test_manifest, heldout_raw = _read_validated_run(heldout_dir)
    dev_revision = dev_manifest["workload"].get("model_provenance")
    test_revision = test_manifest["workload"].get("model_provenance")
    if not dev_revision or dev_revision != test_revision:
        raise ValueError("development and held-out model revisions differ")
    dev_prompt = dev_manifest["workload"].get("parameters", {}).get("prompt_sha256")
    test_prompt = test_manifest["workload"].get("parameters", {}).get("prompt_sha256")
    if not test_prompt or (dev_prompt and dev_prompt == test_prompt):
        raise ValueError("held-out prompt provenance is missing or not distinct")
    result = evaluate_requests(development_raw, heldout_raw)
    result["development_run_id"] = dev_manifest["run_id"]
    result["heldout_run_id"] = test_manifest["run_id"]
    result["model_revision"] = dev_revision
    result["source_commits"] = {"development": dev_manifest["source"]["commit"],
                                "heldout": test_manifest["source"]["commit"]}
    result["raw_sha256"] = {"development": sha256_file(Path(development_dir) / "raw.json"),
                            "heldout": sha256_file(Path(heldout_dir) / "raw.json")}
    return result


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development_run_dir", type=Path)
    parser.add_argument("heldout_run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = evaluate_runs(args.development_run_dir, args.heldout_run_dir)
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
        print(f"Evaluation: {args.output}\nSHA-256: {sha256_file(args.output)}")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
