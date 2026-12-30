"""Measure model startup after per-file verified cold/warm local-ext4 setup."""
from __future__ import annotations

import argparse
import json
import mmap
import os
import random
import signal
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from datapath_doctor.experiment_evidence import sha256_file
from experiments.research.cache_calibration import file_residency, mount_info

RUNNER = Path(__file__).with_name("run_model_startup.py")


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def write_json(path: Path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def weight_files(model_dir):
    files = sorted(Path(model_dir).glob("*.safetensors"))
    if not files:
        raise ValueError("model directory has no safetensors weights")
    return files


def advise_file_cold(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def warm_file(path):
    total = 0
    with Path(path).open("rb", buffering=0) as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            total += len(chunk)
    return total


def residency_snapshot(files):
    return [{"path": p.name, "size_bytes": p.stat().st_size,
             **file_residency(p)} for p in files]


def condition_verified(condition, before):
    fractions = [x["fraction"] for x in before]
    if condition == "cold":
        return bool(fractions) and max(fractions) <= 0.01
    if condition == "warm":
        return bool(fractions) and min(fractions) >= 0.99
    return False


def distribution(values):
    values = [float(x) for x in values if x is not None]
    if not values:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None}
    med = statistics.median(values)
    return {"count": len(values), "median": med,
            "mad": statistics.median(abs(x - med) for x in values),
            "min": min(values), "max": max(values)}


def stop_child(proc):
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=3)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=3)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--model-revision", required=True)
    p.add_argument("--repetitions", type=int, default=5)
    p.add_argument("--seed", type=int, default=73028)
    p.add_argument("--ready-timeout-s", type=float, default=120)
    p.add_argument("--trial-timeout-s", type=float, default=240)
    p.add_argument("--budget-authorization", required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args(argv)
    if args.repetitions < 1 or min(args.ready_timeout_s, args.trial_timeout_s) <= 0:
        p.error("repetitions and timeouts must be positive")
    if git("status", "--porcelain"):
        p.error("commit source changes before running the cohort")
    model_dir = args.model_dir.resolve()
    if not (model_dir / "config.json").is_file():
        p.error("model-dir must contain the pinned local model configuration")
    files = weight_files(model_dir)
    mount = mount_info(model_dir)
    if mount["filesystem_type"] != "ext4":
        p.error(f"model weights must be on local ext4, found {mount['filesystem_type']}")
    inventory = [{"name": f.name, "size_bytes": f.stat().st_size,
                  "sha256": sha256_file(f)} for f in files]
    model_bytes = sum(x["size_bytes"] for x in inventory)
    cohort_id = uuid.uuid4().hex
    cohort = args.output_root.resolve() / cohort_id
    cohort.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.seed)
    schedule = []
    for block in range(1, args.repetitions + 1):
        conditions = ["cold", "warm"]
        rng.shuffle(conditions)
        schedule.extend((block, condition) for condition in conditions)
    summary = {"cohort_id": cohort_id, "source_commit": git("rev-parse", "HEAD"),
               "model": args.model, "model_revision": args.model_revision,
               "model_files": inventory, "model_bytes": model_bytes,
               "mount": mount, "seed": args.seed, "complete": False, "results": []}
    write_json(cohort / "cohort-progress.json", summary)
    for block, condition in schedule:
        trial_id = uuid.uuid4().hex
        trial_root = cohort / "trials" / trial_id
        trial_root.mkdir(parents=True)
        start_marker, release_marker = trial_root / "load-start", trial_root / "load-release"
        command = [sys.executable, str(RUNNER), "--model-dir", str(model_dir),
                   "--model", args.model, "--model-revision", args.model_revision,
                   "--instrumentation-mode", "instrumented",
                   "--model-load-start-marker", str(start_marker),
                   "--model-load-release-marker", str(release_marker),
                   "--model-load-sync-timeout-s", str(args.ready_timeout_s),
                   "--budget-authorization", args.budget_authorization,
                   "--output-root", str(trial_root)]
        log_path = trial_root / "trial.log"
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, text=True)
            deadline = time.monotonic() + args.ready_timeout_s
            while not start_marker.is_file() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            timed_out = not start_marker.is_file()
            before = []
            setup_bytes = 0
            setup_error = None
            if not timed_out:
                try:
                    if condition == "cold":
                        for path in files:
                            advise_file_cold(path)
                    else:
                        for path in files:
                            setup_bytes += warm_file(path)
                    before = residency_snapshot(files)
                    verified_before = condition_verified(condition, before)
                    release_marker.write_text("release\n", encoding="utf-8")
                except Exception as exc:
                    setup_error = type(exc).__name__
                    verified_before = False
                    stop_child(proc)
            else:
                verified_before = False
                stop_child(proc)
            if setup_error is None and not timed_out:
                try:
                    proc.wait(timeout=args.trial_timeout_s)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    stop_child(proc)
        run_dirs = [d for d in trial_root.iterdir() if d.is_dir()]
        run_dir = run_dirs[0] if len(run_dirs) == 1 else None
        manifest = raw = None
        if run_dir and (run_dir / "manifest.json").is_file() and (run_dir / "raw.json").is_file():
            manifest = json.loads((run_dir / "manifest.json").read_text())
            raw = json.loads((run_dir / "raw.json").read_text())
        signals = (raw or {}).get("phase_system_signals", {}).get("model_load", {})
        io_delta = signals.get("process_io_delta", {})
        after = residency_snapshot(files) if run_dir and manifest and manifest.get("status") == "completed" else []
        state_label = f"verified-{condition}" if verified_before else "unknown"
        item = {"trial_id": trial_id, "block": block, "condition": condition,
                "status": "completed" if proc.returncode == 0 and manifest and manifest.get("status") == "completed" else "failed",
                "timed_out": timed_out, "returncode": proc.returncode,
                "cache_setup_error": setup_error,
                "cache_state_before_model_load": state_label,
                "preload_residency": before, "postload_residency": after,
                "cache_setup_bytes_read": setup_bytes,
                "process_io_delta_during_model_load": io_delta,
                "model_load_s": next((x["total_duration_s"] for x in (raw or {}).get("phases", [])
                                       if x["phase"] == "model_load"), None),
                "model_ready_elapsed_s": (raw or {}).get("lifecycle", {}).get("model_ready_elapsed_s"),
                "first_token_latency_s": (raw or {}).get("first_token_latency_s"),
                "run_dir": str(run_dir) if run_dir else None,
                "log": str(log_path), "log_sha256": sha256_file(log_path)}
        summary["results"].append(item)
        write_json(cohort / "cohort-progress.json", summary)
        print(f"block={block} condition={condition} state={state_label} "
              f"status={item['status']} run={run_dir}", flush=True)
    complete = len(summary["results"]) == len(schedule) and all(
        x["status"] == "completed" for x in summary["results"])
    paired = {}
    for metric in ("model_load_s", "model_ready_elapsed_s", "first_token_latency_s"):
        by_block = {}
        for row in summary["results"]:
            if row["status"] == "completed" and row["cache_state_before_model_load"] == f"verified-{row['condition']}" and row[metric] is not None:
                by_block.setdefault(row["block"], {})[row["condition"]] = row[metric]
        pairs = [(x["cold"], x["warm"]) for x in by_block.values() if set(x) == {"cold", "warm"}]
        paired[metric] = {"valid_pairs": len(pairs),
                          "cold": distribution([a for a, _ in pairs]),
                          "warm": distribution([b for _, b in pairs]),
                          "cold_minus_warm": distribution([a - b for a, b in pairs])}
    summary.update(complete=complete, paired=paired)
    write_json(cohort / "cohort-summary.json", summary)
    (cohort / "cohort-summary.sha256").write_text(
        f"{sha256_file(cohort / 'cohort-summary.json')}  cohort-summary.json\n", encoding="utf-8")
    print(f"Cohort summary: {cohort / 'cohort-summary.json'}", flush=True)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
