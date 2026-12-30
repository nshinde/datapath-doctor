"""Held-out CPU model-load diagnosis against timing and threshold baselines."""
from __future__ import annotations

import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

from datapath_doctor.experiment_evidence import sha256_file, validate_record
from datapath_doctor.inference_diagnostics import InferenceTrial, RobustBand, Signal, diagnose


def _binary_metrics(labels, predictions):
    tp = sum(label and pred for label, pred in zip(labels, predictions))
    fp = sum(not label and pred for label, pred in zip(labels, predictions))
    tn = sum(not label and not pred for label, pred in zip(labels, predictions))
    fn = sum(label and not pred for label, pred in zip(labels, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "false_positive_rate": fpr}


def _p95(values):
    ordered = sorted(float(value) for value in values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def _distribution(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None}
    median = statistics.median(values)
    return {"count": len(values), "median": median,
            "mad": statistics.median(abs(value - median) for value in values),
            "min": min(values), "max": max(values)}


def evaluate_trials(development, heldout, *, bootstrap_samples=20000, seed=719):
    baseline = [row for row in development if row["condition"] == "baseline"]
    if len(baseline) < 5 or len({row["block"] for row in baseline}) < 5:
        raise ValueError("development calibration requires five independent baseline blocks")
    blocks = {row["block"] for row in heldout}
    if len(blocks) < 5:
        raise ValueError("held-out CPU cohort requires five independent blocks")
    counts = Counter((row["block"], row["condition"]) for row in heldout)
    if any(counts[(block, condition)] != 1
           for block in blocks for condition in ("baseline", "fault", "recovery")):
        raise ValueError("held-out cohort must contain one baseline, fault and recovery per block")
    if any(not row.get("helper_verified") for row in heldout if row["condition"] == "fault"):
        raise ValueError("held-out CPU fault lacks independent helper ground truth")
    required = baseline + heldout
    if any(row.get("process_runnable_wait_fraction") is None or row.get("model_load_s") is None
           for row in required):
        raise ValueError("scheduler-wait or model-load evidence is unavailable")

    load_band = RobustBand.fit(row["model_load_s"] for row in baseline)
    wait_band = RobustBand.fit(row["process_runnable_wait_fraction"] for row in baseline)
    bands = {"phase.model_load": load_band,
             "signal.process_runnable_wait_fraction": wait_band}
    wait_threshold = _p95(row["process_runnable_wait_fraction"] for row in baseline)
    load_threshold = _p95(row["model_load_s"] for row in baseline)

    labels, timing, threshold, engine = [], [], [], []
    localizations, abstentions, outcomes = [], [], Counter()
    by_block = {}
    rows = []
    for row in heldout:
        label = row["condition"] == "fault" and row.get("helper_verified", False)
        signal = Signal(row.get("process_runnable_wait_fraction"), "proc_self_task_schedstat",
                        "observed" if row.get("process_runnable_wait_fraction") is not None else "unsupported",
                        "fraction")
        findings = diagnose(InferenceTrial(
            {"model_load": float(row["model_load_s"])},
            {"process_runnable_wait_fraction": signal}, trial_id=row["run_id"],
        ), bands)
        cpu = [item for item in findings if item.category == "cpu_model_load"]
        candidate = any(item.classification == "root_cause_candidate" for item in cpu)
        classification = cpu[0].classification if cpu else "no_cpu_model_load_finding"
        outcomes[(row["condition"], classification)] += 1
        timing_alert = load_band.is_high_outlier(float(row["model_load_s"]))
        threshold_alert = (float(row["model_load_s"]) > load_threshold and
                           float(row["process_runnable_wait_fraction"]) > wait_threshold)
        labels.append(label)
        timing.append(timing_alert)
        threshold.append(threshold_alert)
        engine.append(candidate)
        localizations.append(candidate)
        abstentions.append(not candidate)
        by_block.setdefault(row["block"], []).append({
            "label": label, "timing": timing_alert, "threshold": threshold_alert,
            "engine": candidate,
        })
        rows.append({"run_id": row["run_id"], "block": row["block"],
                     "condition": row["condition"], "ground_truth_cpu_contention": label,
                     "model_load_s": row["model_load_s"],
                     "process_runnable_wait_fraction": row["process_runnable_wait_fraction"],
                     "timing_only_alert": timing_alert,
                     "independent_threshold_alert": threshold_alert,
                     "evidence_engine_cpu_candidate": candidate,
                     "engine_classification": classification,
                     "explicit_abstention": classification == "abstain"})

    metrics = {name: _binary_metrics(labels, preds) for name, preds in (
        ("timing_only", timing), ("independent_threshold", threshold),
        ("evidence_engine", engine),
    )}
    positives = sum(labels)
    metrics["evidence_engine"]["abstention_rate_on_positive_cases"] = (
        sum(abstain and label for abstain, label in zip(abstentions, labels)) / positives
        if positives else None)
    metrics["evidence_engine"]["top1_cpu_localization_accuracy"] = (
        sum(label and localized for label, localized in zip(labels, localizations)) / positives
        if positives else None)

    block_names = sorted(by_block)
    rng = random.Random(seed)
    samples = {name: {metric: [] for metric in
                      ("precision", "recall", "f1", "false_positive_rate")}
               for name in metrics}
    for _ in range(bootstrap_samples):
        chosen = [rng.choice(block_names) for _ in block_names]
        observed = [item for block in chosen for item in by_block[block]]
        sample_labels = [item["label"] for item in observed]
        for name, key in (("timing_only", "timing"),
                          ("independent_threshold", "threshold"),
                          ("evidence_engine", "engine")):
            current = _binary_metrics(sample_labels, [item[key] for item in observed])
            for metric in samples[name]:
                samples[name][metric].append(current[metric])
    for name, metric_samples in samples.items():
        metrics[name]["block_bootstrap_95"] = {}
        for metric, values in metric_samples.items():
            values.sort()
            metrics[name]["block_bootstrap_95"][metric] = [
                values[int(0.025 * (len(values) - 1))],
                values[int(0.975 * (len(values) - 1))],
            ]

    condition_distributions = {}
    for condition in ("baseline", "fault", "recovery"):
        selected = [row for row in heldout if row["condition"] == condition]
        condition_distributions[condition] = {
            "model_load_s": _distribution(row["model_load_s"] for row in selected),
            "process_runnable_wait_fraction": _distribution(
                row["process_runnable_wait_fraction"] for row in selected),
        }
    by_pair = {block: {row["condition"]: row for row in heldout if row["block"] == block}
               for block in block_names}
    paired = {}
    for condition in ("fault", "recovery"):
        paired[condition + "_minus_baseline"] = {
            metric: _distribution(by_pair[block][condition][metric] -
                                  by_pair[block]["baseline"][metric] for block in block_names)
            for metric in ("model_load_s", "process_runnable_wait_fraction")
        }

    return {
        "development_baseline_trials": len(baseline),
        "heldout_trials": len(heldout),
        "heldout_positive_cpu_faults": positives,
        "frozen_development_thresholds": {
            "robust_multiplier": load_band.multiplier,
            "model_load_median_s": load_band.median,
            "model_load_mad_s": load_band.mad,
            "independent_model_load_p95_s": load_threshold,
            "process_runnable_wait_median_fraction": wait_band.median,
            "process_runnable_wait_mad_fraction": wait_band.mad,
            "independent_process_runnable_wait_p95": wait_threshold,
        },
        "metrics": metrics,
        "heldout_condition_distributions": condition_distributions,
        "heldout_paired_block_differences": paired,
        "heldout_engine_classifications": {
            condition: {classification: outcomes[(condition, classification)]
                        for classification in ("root_cause_candidate", "contributing_factor",
                                               "symptom", "abstain", "no_cpu_model_load_finding")}
            for condition in ("baseline", "fault", "recovery")
        },
        "detection_latency": None,
        "instrumentation_overhead": None,
        "uncertainty": "95% percentile block bootstrap intervals resample five independent blocks and preserve within-block baseline, fault and recovery dependence",
        "per_trial": rows,
        "limitations": [
            "The treatment is one lower-priority CPU burner during the full model-load phase, which includes file reads and deserialization.",
            "The scheduler-wait signal sums Linux per-thread schedstat wait counters; thread creation during a phase changes the observed task set.",
            "The held-out set is one Qwen model on one A100 guest and has five injected positives.",
            "Timing-only and independent-threshold methods are baselines for this single CPU condition, not general diagnostic systems.",
            "This offline phase-level evaluation does not measure online onset-to-alert latency or paired instrumentation overhead.",
        ],
    }


def _load_cohort(path: Path, schema):
    path = Path(path)
    summary = json.loads((path / "cohort-summary.json").read_text(encoding="utf-8"))
    if not summary.get("complete") or len(summary.get("results", [])) != 15:
        raise ValueError(f"CPU cohort is incomplete: {path}")
    rows = []
    manifests = []
    for result in summary["results"]:
        run_dir = Path(result["run_dir"]).resolve()
        if run_dir.parent != path.resolve():
            raise ValueError("CPU trial escaped cohort directory")
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        validate_record(manifest, schema, run_dir)
        raw = json.loads((run_dir / "raw.json").read_text(encoding="utf-8"))
        child_path = (run_dir / raw["target_child_manifest"]).resolve()
        if run_dir not in child_path.parents:
            raise ValueError("child manifest escaped CPU trial")
        child = json.loads(child_path.read_text(encoding="utf-8"))
        validate_record(child, schema, child_path.parent)
        child_raw = json.loads((child_path.parent / "raw.json").read_text(encoding="utf-8"))
        signal = child_raw.get("phase_system_signals", {}).get("model_load", {})
        rows.append({"run_id": result["run_id"], "block": int(result["block"]),
                     "condition": result["condition"], "model_load_s": result["model_load_s"],
                     "helper_verified": bool(raw["fault_telemetry"]["verified_active_helper"])
                     if result["condition"] == "fault" else True,
                     "process_runnable_wait_fraction": signal.get("process_runnable_wait_fraction")})
        manifests.append(manifest)
    prompt_hashes = {m["workload"].get("parameters", {}).get("prompt_sha256") for m in manifests}
    revisions = {m["workload"].get("model_provenance") for m in manifests}
    if len(prompt_hashes) != 1 or None in prompt_hashes or len(revisions) != 1 or None in revisions:
        raise ValueError("CPU cohort prompt/model provenance is incomplete or inconsistent")
    return summary, rows, next(iter(prompt_hashes)), next(iter(revisions))


def evaluate_runs(development_dir: Path, heldout_dir: Path, schema_path: Path):
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    dev_summary, development, dev_prompt, dev_revision = _load_cohort(development_dir, schema)
    test_summary, heldout, test_prompt, test_revision = _load_cohort(heldout_dir, schema)
    if dev_revision != test_revision:
        raise ValueError("development and held-out model revisions differ")
    if dev_prompt == test_prompt:
        raise ValueError("development and held-out prompts are not distinct")
    result = evaluate_trials(development, heldout)
    result.update({"development_cohort_id": dev_summary["cohort_id"],
                   "heldout_cohort_id": test_summary["cohort_id"],
                   "model_revision": dev_revision,
                   "development_prompt_sha256": dev_prompt,
                   "heldout_prompt_sha256": test_prompt,
                   "raw_summary_sha256": {
                       "development": sha256_file(Path(development_dir) / "cohort-summary.json"),
                       "heldout": sha256_file(Path(heldout_dir) / "cohort-summary.json")}})
    return result


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development_cohort", type=Path)
    parser.add_argument("heldout_cohort", type=Path)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = evaluate_runs(args.development_cohort, args.heldout_cohort, args.schema)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Evaluation: {args.output}\nSHA-256: {sha256_file(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
