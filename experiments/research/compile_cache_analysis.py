"""Validate and summarize cold/warm TorchInductor cache cohorts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datapath_doctor.experiment_evidence import sha256_file, validate_record
from datapath_doctor.storage_contention_analysis import distribution


def analyze_rows(rows: list[dict]) -> dict:
    conditions = {}
    for name in ("baseline", "cold", "warm"):
        trials = [row for row in rows if row["condition"] == name]
        conditions[name] = {
            "completed_trials": sum(row["status"] == "completed" for row in trials),
            "steady_forward_host_s": distribution(row.get("steady_forward_host_s") for row in trials),
            "cuda_event_execution_s": distribution(row.get("cuda_event_execution_s") for row in trials),
            "first_call_s": distribution(row.get("first_call_s") for row in trials),
            "cache_files_after": distribution(
                (row.get("cache_after") or {}).get("file_count") for row in trials),
            "cache_bytes_after": distribution(
                (row.get("cache_after") or {}).get("bytes") for row in trials),
        }
    cold = {row["block"]: row for row in rows if row["condition"] == "cold"}
    warm = {row["block"]: row for row in rows if row["condition"] == "warm"}
    paired_savings = []
    speedups = []
    cache_reuse_complete = []
    for block in sorted(set(cold) & set(warm)):
        c, w = cold[block], warm[block]
        if c.get("first_call_s") is not None and w.get("first_call_s") is not None:
            paired_savings.append(c["first_call_s"] - w["first_call_s"])
            if w["first_call_s"] > 0:
                speedups.append(c["first_call_s"] / w["first_call_s"])
        cache = w.get("cache_before") or {}
        cache_reuse_complete.append({
            "block": block,
            "files_before": cache.get("file_count"),
            "files_reused_by_hash": w.get("cache_reused_files"),
            "files_new_during_warm": len(w.get("cache_new_files") or []),
            "all_existing_files_reused": (
                cache.get("file_count") is not None and
                w.get("cache_reused_files") == cache.get("file_count") and
                not w.get("cache_new_files")
            ),
        })
    return {
        "conditions": conditions,
        "paired_cold_minus_warm_first_call_s": distribution(paired_savings),
        "paired_cold_over_warm_first_call_ratio": distribution(speedups),
        "warm_cache_reuse": cache_reuse_complete,
        "all_warm_trials_reused_existing_cache": bool(cache_reuse_complete) and
            all(item["all_existing_files_reused"] for item in cache_reuse_complete),
        "interpretation_limit": (
            "The cold first call includes compilation and execution; the warm first call includes cache loading and graph setup. "
            "Steady CUDA-event intervals measure only a later forward and do not include host compilation work."
        ),
    }


def analyze_cohort(cohort_dir: Path, schema_path: Path) -> dict:
    cohort_dir = Path(cohort_dir)
    summary_path = cohort_dir / "cohort-summary.json"
    summary = json.loads(summary_path.read_text())
    schema = json.loads(Path(schema_path).read_text())
    rows = []
    for result in summary["results"]:
        run_dir = Path(result["run_dir"])
        manifest = json.loads((run_dir / "manifest.json").read_text())
        validate_record(manifest, schema, run_dir)
        raw_path = run_dir / "raw.json"
        raw = json.loads(raw_path.read_text())
        rows.append({**result,
                     "raw_sha256": sha256_file(raw_path),
                     "manifest_sha256": sha256_file(run_dir / "manifest.json"),
                     "cache_before": raw.get("cache_before"),
                     "cache_after": raw.get("cache_after"),
                     "cache_reused_files": raw.get("cache_reused_files"),
                     "cache_new_files": raw.get("cache_new_files", [])})
    return {
        "cohort_id": summary.get("cohort_id"), "seed": summary.get("seed"),
        "complete": summary.get("complete", False), "trial_count": len(rows),
        "source_commit": next((json.loads((Path(row["run_dir"]) / "manifest.json").read_text())
                                ["source"]["commit"] for row in rows), None),
        "summary_sha256": sha256_file(summary_path),
        "analysis": analyze_rows(rows), "trials": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=Path(__file__).resolve().parents[2]
                        / "experiments/research/experiment-record.schema.json")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    result = analyze_cohort(args.cohort_dir, args.schema)
    output = args.output or args.cohort_dir / "analysis.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
