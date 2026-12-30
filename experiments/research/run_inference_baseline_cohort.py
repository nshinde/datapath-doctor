"""Collect isolated no-fault startup baselines under fixed CPU affinity."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

from datapath_doctor.experiment_evidence import sha256_file, validate_record

ROOT = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).with_name("run_model_startup.py")
SCHEMA = Path(__file__).with_name("experiment-record.schema.json")


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def write_json(path: Path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def distribution(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None}
    med = statistics.median(values)
    return {"count": len(values), "median": med,
            "mad": statistics.median(abs(x - med) for x in values),
            "min": min(values), "max": max(values)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--model-revision", required=True)
    p.add_argument("--repetitions", type=int, default=10)
    p.add_argument("--target-cpus", type=int, nargs=2, default=(0, 1))
    p.add_argument("--trial-timeout-s", type=float, default=120)
    p.add_argument("--budget-authorization", required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args(argv)
    if not 5 <= args.repetitions <= 20 or args.trial_timeout_s <= 0:
        p.error("repetitions must be 5–20 and timeout must be positive")
    cpus = set(args.target_cpus)
    if len(cpus) != 2 or not cpus.issubset(os.sched_getaffinity(0)):
        p.error("target-cpus must name two distinct CPUs allowed to this process")
    if git("status", "--porcelain"):
        p.error("commit source changes before running the cohort")
    model_dir = args.model_dir.resolve()
    if not (model_dir / "config.json").is_file():
        p.error("model-dir must contain local pinned model configuration")
    cohort_id = uuid.uuid4().hex
    cohort = args.output_root.resolve() / cohort_id
    cohort.mkdir(parents=True, exist_ok=False)
    summary = {"cohort_id": cohort_id, "source_commit": git("rev-parse", "HEAD"),
               "model": args.model, "model_revision": args.model_revision,
               "target_cpus": sorted(cpus), "requested_trials": args.repetitions,
               "complete": False, "results": []}
    write_json(cohort / "cohort-progress.json", summary)
    schema = json.loads(SCHEMA.read_text())
    for block in range(1, args.repetitions + 1):
        trial_id = uuid.uuid4().hex
        trial_root = cohort / "trials" / trial_id
        trial_root.mkdir(parents=True)
        command = [sys.executable, str(RUNNER), "--model-dir", str(model_dir),
                   "--model", args.model, "--model-revision", args.model_revision,
                   "--budget-authorization", args.budget_authorization,
                   "--output-root", str(trial_root)]
        log_path = trial_root / "trial.log"
        started = time.perf_counter()
        timed_out = False
        with log_path.open("w", encoding="utf-8") as log:
            try:
                proc = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                      timeout=args.trial_timeout_s,
                                      preexec_fn=lambda: os.sched_setaffinity(0, cpus))
                returncode = proc.returncode
            except subprocess.TimeoutExpired:
                returncode, timed_out = 124, True
        run_dirs = [d for d in trial_root.iterdir() if d.is_dir()]
        run_dir = run_dirs[0] if len(run_dirs) == 1 else None
        manifest = raw = None
        if run_dir and (run_dir / "manifest.json").is_file() and (run_dir / "raw.json").is_file():
            manifest = json.loads((run_dir / "manifest.json").read_text())
            raw = json.loads((run_dir / "raw.json").read_text())
            validate_record(manifest, schema, run_dir)
        phase = next((x for x in (raw or {}).get("phases", [])
                      if x["phase"] == "model_load" and x["success"]), None)
        signals = (raw or {}).get("phase_system_signals", {}).get("model_load", {})
        item = {"block": block, "trial_id": trial_id,
                "status": "completed" if returncode == 0 and manifest and manifest.get("status") == "completed" else "failed",
                "returncode": returncode, "timed_out": timed_out,
                "duration_s": time.perf_counter() - started,
                "model_load_s": phase["total_duration_s"] if phase else None,
                "model_ready_elapsed_s": (raw or {}).get("lifecycle", {}).get("model_ready_elapsed_s"),
                "cpu_psi_some_fraction": signals.get("cpu_psi_some_fraction"),
                "process_runnable_wait_fraction": signals.get("process_runnable_wait_fraction"),
                "process_read_bytes": signals.get("process_io_delta", {}).get("read_bytes"),
                "run_dir": str(run_dir) if run_dir else None,
                "log": str(log_path), "log_sha256": sha256_file(log_path)}
        summary["results"].append(item)
        write_json(cohort / "cohort-progress.json", summary)
        print(f"block={block} status={item['status']} run={run_dir}", flush=True)
    summary["complete"] = (len(summary["results"]) == args.repetitions and
                            all(r["status"] == "completed" for r in summary["results"]))
    for metric in ("model_load_s", "cpu_psi_some_fraction", "process_runnable_wait_fraction"):
        summary.setdefault("distributions", {})[metric] = distribution(
            r[metric] for r in summary["results"] if r["status"] == "completed")
    write_json(cohort / "cohort-summary.json", summary)
    (cohort / "cohort-summary.sha256").write_text(
        f"{sha256_file(cohort / 'cohort-summary.json')}  cohort-summary.json\n", encoding="utf-8")
    print(f"Cohort summary: {cohort / 'cohort-summary.json'}", flush=True)
    return 0 if summary["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
