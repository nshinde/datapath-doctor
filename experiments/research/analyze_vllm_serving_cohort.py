"""Analyze persisted localhost vLLM serving trials with paired block intervals."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for source_path in (ROOT, ROOT / "src"):
    if str(source_path) not in sys.path:
        sys.path.insert(0, str(source_path))

from datapath_doctor.experiment_evidence import sha256_file, validate_record


def distribution(values: list[float]) -> dict:
    values = sorted(float(value) for value in values if value is not None)
    if not values:
        return {"count": 0, "median": None, "mad": None, "range": None}
    median = statistics.median(values)
    return {"count": len(values), "median": median,
            "mad": statistics.median(abs(value - median) for value in values),
            "range": [values[0], values[-1]]}


def paired_summary(values: list[float], *, seed: int = 964499, draws: int = 5000) -> dict:
    result = distribution(values)
    if not values:
        result["median_bootstrap_95pct"] = None
        return result
    rng = random.Random(seed)
    medians = [statistics.median(rng.choices(values, k=len(values))) for _ in range(draws)]
    intervals = statistics.quantiles(medians, n=100)
    result["median_bootstrap_95pct"] = [intervals[1], intervals[98]]
    return result


def _metric_value(snapshot: dict, name: str) -> float | None:
    lines = snapshot.get(name, [])
    if not lines:
        return None
    try:
        return float(lines[-1].split()[-1])
    except (IndexError, ValueError, TypeError):
        return None


def analyze(raw: dict, *, raw_sha256: str, manifest_sha256: str) -> dict:
    if raw.get("status") != "completed":
        raise ValueError("serving cohort did not complete")
    conditions = {condition: [trial for trial in raw["trials"] if trial["condition"] == condition]
                  for condition in ("single", "burst4")}
    if any(len(rows) < 5 for rows in conditions.values()):
        raise ValueError("each serving condition requires at least five groups")
    blocks = {condition: {int(row["block"]): row for row in rows}
              for condition, rows in conditions.items()}
    if set(blocks["single"]) != set(blocks["burst4"]):
        raise ValueError("single and burst conditions do not have matching randomized blocks")

    condition_summary = {}
    for condition, groups in conditions.items():
        requests = [request for group in groups for request in group["requests"]]
        condition_summary[condition] = {
            "group_count": len(groups),
            "request_count": len(requests),
            "completed_requests": sum(request["status"] == "completed" for request in requests),
            "ttft_s": distribution([request["ttft_s"] for request in requests]),
            "end_to_end_s": distribution([request["end_to_end_s"] for request in requests]),
            "inter_chunk_median_s": distribution([
                request["inter_chunk_median_s"] for request in requests
                if request["inter_chunk_median_s"] is not None]),
            "stream_chunk_count": distribution([request["stream_chunk_count"] for request in requests]),
            "group_throughput_tokens_s": distribution([
                group["throughput_tokens_s"] for group in groups
                if group["throughput_tokens_s"] is not None]),
            "group_requests_s": distribution([group["requests_s"] for group in groups]),
        }

    paired_ttft = []
    paired_chunk_gap = []
    paired_throughput = []
    queue_wait_mean = {"single": [], "burst4": []}
    sampled_waiting = {"single": [], "burst4": []}
    for block in sorted(blocks["single"]):
        single = blocks["single"][block]
        burst = blocks["burst4"][block]
        single_requests = single["requests"]
        burst_requests = burst["requests"]
        single_ttft = statistics.median(r["ttft_s"] for r in single_requests if r["ttft_s"] is not None)
        burst_ttft = statistics.median(r["ttft_s"] for r in burst_requests if r["ttft_s"] is not None)
        paired_ttft.append(burst_ttft - single_ttft)
        single_gaps = [r["inter_chunk_median_s"] for r in single_requests
                       if r["inter_chunk_median_s"] is not None]
        burst_gaps = [r["inter_chunk_median_s"] for r in burst_requests
                      if r["inter_chunk_median_s"] is not None]
        if single_gaps and burst_gaps:
            paired_chunk_gap.append(statistics.median(burst_gaps) - statistics.median(single_gaps))
        if single["throughput_tokens_s"] is not None and burst["throughput_tokens_s"] is not None:
            paired_throughput.append(burst["throughput_tokens_s"] - single["throughput_tokens_s"])
        for condition, group in (("single", single), ("burst4", burst)):
            before_count = _metric_value(group["vllm_metrics_before"], "vllm:request_queue_time_seconds_count")
            after_count = _metric_value(group["vllm_metrics_after"], "vllm:request_queue_time_seconds_count")
            before_sum = _metric_value(group["vllm_metrics_before"], "vllm:request_queue_time_seconds_sum")
            after_sum = _metric_value(group["vllm_metrics_after"], "vllm:request_queue_time_seconds_sum")
            if None not in (before_count, after_count, before_sum, after_sum) and after_count > before_count:
                queue_wait_mean[condition].append((after_sum - before_sum) / (after_count - before_count))
            for snapshot in (group["vllm_metrics_before"], group["vllm_metrics_after"]):
                waiting = _metric_value(snapshot, "vllm:num_requests_waiting")
                if waiting is not None:
                    sampled_waiting[condition].append(waiting)

    return {
        "analysis_type": "vllm_localhost_single_vs_burst4",
        "model": raw["model"], "model_revision": raw["model_revision"],
        "seed": raw["seed"], "repetitions": raw["repetitions"],
        "raw_sha256": raw_sha256, "source_manifest_sha256": manifest_sha256,
        "readiness_s": raw["ready_s"],
        "gpu_memory_mib_before_server": raw["gpu_memory_mib_before_server"],
        "gpu_memory_mib_after_server": raw["gpu_memory_mib_after_server"],
        "server_cpu_time_s": raw["server_process_cpu_time_s"],
        "server_sampled_max_rss_bytes": raw["server_process_sampled_max_rss_bytes"],
        "conditions": condition_summary,
        "paired_burst_minus_single": {
            "median_request_ttft_s": paired_summary(paired_ttft),
            "median_request_inter_chunk_gap_s": paired_summary(paired_chunk_gap, seed=964500),
            "group_throughput_tokens_s": paired_summary(paired_throughput, seed=964501),
        },
        "vllm_queue_metrics": {
            "mean_queue_time_per_request_s_by_group": {
                condition: distribution(values) for condition, values in queue_wait_mean.items()},
            "requests_waiting_samples_at_group_boundaries": {
                condition: distribution(values) for condition, values in sampled_waiting.items()},
            "sampling_limit": "metrics are sampled before and after each request group; transient queue peaks can be missed",
        },
        "interpretation_limits": [
            "SSE chunk gaps are not independently verified exact per-token latency.",
            "The experiment is one localhost guest and does not measure network ingress or production load balancing.",
            "Queue metrics sampled at group boundaries may miss transient waiting-request peaks.",
            "No uninstrumented serving comparison was run; these measurements do not estimate instrumentation overhead.",
        ],
    }


def analyze_directory(run_dir: Path, schema_path: Path) -> Path:
    manifest_path = run_dir / "manifest.json"
    raw_path = run_dir / "raw.json"
    manifest = json.loads(manifest_path.read_text())
    validate_record(manifest, json.loads(schema_path.read_text()), run_dir)
    raw = json.loads(raw_path.read_text())
    output = run_dir / "analysis.json"
    if output.exists():
        raise FileExistsError(output)
    result = analyze(raw, raw_sha256=sha256_file(raw_path),
                     manifest_sha256=sha256_file(manifest_path))
    temp = output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(output)
    manifest["artifacts"].append({"path": output.name, "role": "analysis",
                                  "sha256": sha256_file(output)})
    temp_manifest = manifest_path.with_suffix(".json.tmp")
    temp_manifest.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp_manifest.replace(manifest_path)
    validate_record(manifest, json.loads(schema_path.read_text()), run_dir)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--schema", type=Path,
                        default=Path(__file__).with_name("experiment-record.schema.json"))
    args = parser.parse_args(argv)
    path = analyze_directory(args.run_dir, args.schema)
    print(f"Analysis: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
