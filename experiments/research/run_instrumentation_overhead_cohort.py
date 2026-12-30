"""Run paired instrumented/control model-startup trials on one GPU host."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

from datapath_doctor.experiment_evidence import sha256_file

ROOT = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).with_name("run_model_startup.py")


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def write_json(path: Path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def distribution(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None}
    median = statistics.median(values)
    return {"count": len(values), "median": median,
            "mad": statistics.median(abs(x - median) for x in values),
            "min": min(values), "max": max(values)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--model-revision", required=True)
    p.add_argument("--repetitions", type=int, default=5)
    p.add_argument("--seed", type=int, default=73026)
    p.add_argument("--trial-timeout-s", type=float, default=180)
    p.add_argument("--budget-authorization", required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args(argv)
    if args.repetitions < 1 or args.trial_timeout_s <= 0:
        p.error("repetitions and trial timeout must be positive")
    if git("status", "--porcelain"):
        p.error("commit source changes before running the cohort")
    model_dir = args.model_dir.resolve()
    if not (model_dir / "config.json").is_file():
        p.error("model-dir must contain the pinned local model configuration")
    cohort_id = uuid.uuid4().hex
    cohort = args.output_root.resolve() / cohort_id
    cohort.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.seed)
    schedule = []
    for block in range(1, args.repetitions + 1):
        order = ["instrumented", "control"]
        rng.shuffle(order)
        schedule.extend((block, mode) for mode in order)
    summary = {"cohort_id": cohort_id, "source_commit": git("rev-parse", "HEAD"),
               "model": args.model, "model_revision": args.model_revision,
               "seed": args.seed, "complete": False, "results": []}
    write_json(cohort / "cohort-progress.json", summary)
    for block, mode in schedule:
        trial_id = uuid.uuid4().hex
        trial_root = cohort / "trials" / trial_id
        trial_root.mkdir(parents=True)
        command = [sys.executable, str(RUNNER), "--model-dir", str(model_dir),
                   "--model", args.model, "--model-revision", args.model_revision,
                   "--instrumentation-mode", mode, "--budget-authorization",
                   args.budget_authorization, "--output-root", str(trial_root)]
        started = time.perf_counter()
        timed_out = False
        try:
            completed = subprocess.run(command, cwd=ROOT, text=True,
                                       capture_output=True, timeout=args.trial_timeout_s)
            returncode = completed.returncode
            output = completed.stdout + completed.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            returncode = 124
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", errors="replace")
            output = stdout + stderr + "\ntrial timeout\n"
        duration_s = time.perf_counter() - started
        (trial_root / "trial.log").write_text(output, encoding="utf-8")
        run_dirs = [d for d in trial_root.iterdir() if d.is_dir()]
        run_dir = run_dirs[0] if len(run_dirs) == 1 else None
        raw = manifest = None
        if run_dir and (run_dir / "manifest.json").is_file() and (run_dir / "raw.json").is_file():
            manifest = json.loads((run_dir / "manifest.json").read_text())
            raw = json.loads((run_dir / "raw.json").read_text())
        item = {"trial_id": trial_id, "block": block, "condition": mode,
                "status": "completed" if returncode == 0 and manifest and manifest.get("status") == "completed" else "failed",
                "returncode": returncode, "timed_out": timed_out,
                "duration_s": duration_s, "run_dir": str(run_dir) if run_dir else None,
                "log": str(trial_root / "trial.log"),
                "log_sha256": sha256_file(trial_root / "trial.log"),
                "model_ready_elapsed_s": (raw or {}).get("lifecycle", {}).get("model_ready_elapsed_s"),
                "first_token_latency_s": (raw or {}).get("first_token_latency_s"),
                "peak_allocated_bytes": (raw or {}).get("gpu_allocated_peak_bytes")}
        summary["results"].append(item)
        write_json(cohort / "cohort-progress.json", summary)
        print(f"block={block} condition={mode} status={item['status']} "
              f"run={run_dir}", flush=True)
    paired = {}
    for metric in ("model_ready_elapsed_s", "first_token_latency_s"):
        by_block = {}
        for row in summary["results"]:
            if row["status"] == "completed" and row[metric] is not None:
                by_block.setdefault(row["block"], {})[row["condition"]] = row[metric]
        pairs = [(v["instrumented"], v["control"]) for v in by_block.values()
                 if set(v) == {"instrumented", "control"}]
        diffs = [a - b for a, b in pairs]
        pct = [(a / b - 1) * 100 for a, b in pairs if b]
        paired[metric] = {"valid_pairs": len(pairs),
                          "instrumented": distribution([a for a, _ in pairs]),
                          "control": distribution([b for _, b in pairs]),
                          "paired_instrumented_minus_control": distribution(diffs),
                          "paired_overhead_percent": distribution(pct)}
    summary.update(complete=(len(summary["results"]) == len(schedule) and
                             all(r["status"] == "completed" for r in summary["results"])),
                   requested_trials=len(schedule), paired=paired)
    write_json(cohort / "cohort-summary.json", summary)
    (cohort / "cohort-summary.sha256").write_text(
        f"{sha256_file(cohort / 'cohort-summary.json')}  cohort-summary.json\n",
        encoding="utf-8")
    print(f"Cohort summary: {cohort / 'cohort-summary.json'}", flush=True)
    return 0 if summary["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
