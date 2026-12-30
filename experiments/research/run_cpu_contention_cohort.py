"""Run balanced, process-isolated CPU contention trials during model startup.

The target process is pinned to two guest CPUs for every condition. The fault
condition adds one lower-priority single-core burner on one of those CPUs for
at most 30 seconds. It uses no machine-wide affinity, cache, cgroup, or
resource-setting changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from datapath_doctor.experiment_evidence import sha256_file, validate_record

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = Path(__file__).with_name("experiment-record.schema.json")
CONDITIONS = ("baseline", "fault", "recovery")
MAX_SECONDS = 30


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def write_json(path: Path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def balanced_order(repetitions: int, seed: int) -> list[tuple[int, str]]:
    """Return randomized within-block condition order with equal allocation."""
    rng = random.Random(seed)
    result = []
    for block in range(repetitions):
        conditions = list(CONDITIONS)
        rng.shuffle(conditions)
        result.extend((block + 1, condition) for condition in conditions)
    return result


def distribution(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None}
    median = statistics.median(values)
    return {"count": len(values), "median": median,
            "mad": statistics.median(abs(value - median) for value in values),
            "min": min(values), "max": max(values)}


def summarize_results(results):
    return {
        condition: {
            "model_load_s": distribution(item["model_load_s"] for item in results
                                          if item["condition"] == condition),
            "helper_cpu_fraction_of_one_core": distribution(
                item["helper_cpu_fraction_of_one_core"] for item in results
                if item["condition"] == condition),
            "completed_trials": sum(item["status"] == "completed" for item in results
                                    if item["condition"] == condition),
        }
        for condition in CONDITIONS
    }


def fault_record(condition, cpus):
    enabled = condition == "fault"
    return {"enabled": enabled,
            "kind": "single_cpu_contention_during_model_startup" if enabled else None,
            "parameters": {"helper_cpu_affinity": [cpus[0]], "helper_nice": 10,
                           "maximum_seconds": MAX_SECONDS} if enabled else {},
            "authorization": "user explicitly authorized bounded fault experiments" if enabled else "not_applicable",
            "isolation": "target and helper are child process groups with process-local CPU affinity",
            "rollback": "terminate only recorded child process groups; no system settings changed"}


def set_affinity(cpus):
    os.sched_setaffinity(0, set(cpus))


def proc_cpu_seconds(pid: int) -> float | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().split()
        ticks = int(fields[13]) + int(fields[14])
        return ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=2)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=2)


def run_trial(condition, block, model_args, output_root, cpus):
    run_id = uuid.uuid4().hex
    run = output_root / f"{block:02d}-{condition}-{run_id}"
    run.mkdir(parents=True, exist_ok=False)
    model_root = run / "model-runs"
    model_root.mkdir()
    stdout_path, stderr_path = run / "stdout.log", run / "stderr.log"
    command = [sys.executable, str(ROOT / "experiments/research/run_model_startup.py"),
               *model_args, "--output-root", str(model_root)]
    started = utc_now()
    clock_start = time.monotonic()
    burner = None
    burner_cpu_start = None
    child = None
    status = "running"
    child_returncode = None
    try:
        if condition == "fault":
            burner = subprocess.Popen(
                [sys.executable, "-c",
                 "import time\nend=time.monotonic()+35\nx=1\n"
                 "while time.monotonic()<end:\n x=(x*1664525+1013904223)&0xffffffff\n"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                preexec_fn=lambda: (set_affinity([cpus[0]]), os.nice(10)),
                start_new_session=True,
            )
            # Give the helper a short, bounded head start so its CPU-time
            # counter is measurable when the target begins.
            time.sleep(0.15)
            burner_cpu_start = proc_cpu_seconds(burner.pid)
        child = subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, preexec_fn=lambda: set_affinity(cpus), start_new_session=True,
        )
        try:
            out, err = child.communicate(timeout=MAX_SECONDS)
            child_returncode = child.returncode
            stdout_path.write_text(out, encoding="utf-8")
            stderr_path.write_text(err, encoding="utf-8")
            status = "completed" if child_returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            stop_process(child)
            stdout_path.write_text("runner exceeded 30-second cap\n", encoding="utf-8")
            stderr_path.write_text("runner process group terminated at cap\n", encoding="utf-8")
            status = "timeout"
    except BaseException:
        status = "failed"
        raise
    finally:
        duration = time.monotonic() - clock_start
        burner_cpu_end = proc_cpu_seconds(burner.pid) if burner else None
        stop_process(burner)

    child_manifests = list(model_root.glob("*/manifest.json"))
    child_manifest = child_manifests[0] if len(child_manifests) == 1 else None
    child_record = json.loads(child_manifest.read_text()) if child_manifest else None
    child_raw_path = child_manifest.parent / "raw.json" if child_manifest else None
    child_raw = json.loads(child_raw_path.read_text()) if child_raw_path and child_raw_path.is_file() else None
    model_load_s = next((sample["total_duration_s"] for sample in child_raw["phases"]
                         if sample["phase"] == "model_load" and sample["success"]), None) if child_raw else None
    helper_cpu_s = ((burner_cpu_end - burner_cpu_start)
                    if burner_cpu_end is not None and burner_cpu_start is not None else None)

    raw = {
        "condition": condition, "balanced_block": block, "cpu_affinity": cpus,
        "target_model_load_s": model_load_s,
        "target_child_manifest": (str(child_manifest.relative_to(run)) if child_manifest else None),
        "target_child_status": child_record.get("status") if child_record else None,
        "fault_telemetry": {
            "helper_pid": burner.pid if burner else None,
            "helper_affinity": [cpus[0]] if burner else [],
            "helper_nice": 10 if burner else None,
            "helper_cpu_time_s": helper_cpu_s,
            "helper_cpu_fraction_of_one_core": (helper_cpu_s / duration
                                                   if helper_cpu_s is not None and duration > 0 else None),
            "verified_active_helper": bool(condition == "fault" and helper_cpu_s and helper_cpu_s > 0.1),
            "scope": "one lower-priority process pinned to one target CPU; stopped after target exits",
        },
        "runner_returncode": child_returncode,
        "runner_elapsed_s": duration,
    }
    write_json(run / "raw.json", raw)
    manifest = {
        "schema_version": "1.0", "run_id": run_id,
        "status": status if status in {"completed", "failed", "aborted"} else "failed",
        "experiment_type": "fault_injection" if condition == "fault" else "performance",
        "started_at_utc": started, "ended_at_utc": utc_now(),
        "source": {"repository": "nshinde/datapath-doctor", "commit": git("rev-parse", "HEAD"),
                   "dirty": False},
        "environment": {"os": platform.system(), "architecture": platform.machine(),
                        "hardware": {"cpu_logical_count": os.cpu_count()},
                        "software": {"python": platform.python_version(), "kernel": platform.release()}},
        "workload": {"name": "qwen_model_startup_cpu_contention",
                     "command": command, "model": model_args[model_args.index("--model") + 1],
                     "model_provenance": model_args[model_args.index("--model-revision") + 1],
                     "parameters": {"condition": condition, "balanced_block": block,
                                    "target_cpu_affinity": cpus,
                                    "prompt_sha256": hashlib.sha256(
                                        model_args[model_args.index("--prompt") + 1].encode()).hexdigest(),
                                    "prompt_characters": len(model_args[model_args.index("--prompt") + 1]),
                                    "storage_cache_condition": "unknown"}},
        "fault_injection": fault_record(condition, cpus),
        "artifacts": [],
        "resource_use": {"budget_authorization": model_args[model_args.index("--budget-authorization") + 1],
                         "duration_seconds": duration, "cpu_hours": None, "gpu_hours": None,
                         "memory_peak_bytes": child_record.get("resource_use", {}).get("memory_peak_bytes") if child_record else None},
        "limitations": [
            "CPU contention is injected during the full CPU model-load phase, which includes file reads and deserialization.",
            "The model is on local ext4, but its guest-cache condition is not forced or claimed; condition order is balanced.",
            "Helper CPU time and affinity verify the injected process condition but do not prove how much of the target phase was deserialization.",
            "The target is pinned to two guest CPUs in every condition; results apply only to this affinity and model.",
        ],
    }
    for name, role in (("raw.json", "raw_output"), ("stdout.log", "log"), ("stderr.log", "log")):
        path = run / name
        manifest["artifacts"].append({"path": name, "role": role, "sha256": sha256_file(path)})
    if child_manifest:
        relative = str(child_manifest.relative_to(run))
        manifest["artifacts"].append({"path": relative, "role": "other", "sha256": sha256_file(child_manifest)})
    write_json(run / "manifest.json", manifest)
    validate_record(manifest, json.loads(SCHEMA.read_text()), run)
    return {"run_id": run_id, "condition": condition, "block": block,
            "status": status, "run_dir": str(run), "model_load_s": model_load_s,
            "helper_cpu_time_s": helper_cpu_s,
            "helper_cpu_fraction_of_one_core": (helper_cpu_s / duration
                                                   if helper_cpu_s is not None and duration > 0 else None)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--prompt", default="Datapath diagnostics begin with")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--budget-authorization", required=True)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=4601)
    parser.add_argument("--cpus", type=int, nargs=2, default=None)
    args = parser.parse_args(argv)
    if not 1 <= args.repetitions <= 10:
        parser.error("repetitions must be between 1 and 10")
    if not args.budget_authorization.strip():
        parser.error("budget authorization is required")
    if git("status", "--porcelain"):
        parser.error("commit or stash source changes before running the cohort")
    available = sorted(os.sched_getaffinity(0))
    cpus = args.cpus or available[:2]
    if len(cpus) != 2 or len(set(cpus)) != 2 or not set(cpus) <= set(available):
        parser.error("cpus must name two distinct CPUs in the current affinity")
    if args.model_dir.resolve() == ROOT or ROOT in args.model_dir.resolve().parents:
        parser.error("model directory must be outside the checkout")
    output_root = args.output_root.resolve()
    if output_root == ROOT or ROOT in output_root.parents:
        parser.error("output root must be outside the checkout")
    cohort_id = uuid.uuid4().hex
    cohort_dir = output_root / cohort_id
    cohort_dir.mkdir(parents=True, exist_ok=False)
    model_args = ["--model-dir", str(args.model_dir.resolve()),
                  "--model", args.model, "--model-revision", args.model_revision,
                  "--prompt", args.prompt,
                  "--device", "cuda:0", "--dtype", "float16",
                  "--budget-authorization", args.budget_authorization]
    plan = balanced_order(args.repetitions, args.seed)
    results = []
    print(f"Cohort: {cohort_dir}", flush=True)
    for block, condition in plan:
        print(f"Trial {len(results)+1}/{len(plan)}: block={block} condition={condition}", flush=True)
        result = run_trial(condition, block, model_args, cohort_dir, cpus)
        results.append(result)
        write_json(cohort_dir / "cohort-progress.json", {
            "cohort_id": cohort_id, "seed": args.seed, "cpus": cpus,
            "plan": plan, "results": results,
        })
        if result["status"] != "completed":
            print(f"Trial failed or timed out; stopping cohort: {result['run_dir']}", flush=True)
            break
    write_json(cohort_dir / "cohort-summary.json", {
        "cohort_id": cohort_id, "model": args.model,
        "model_revision": args.model_revision, "seed": args.seed,
        "target_cpus": cpus, "order": plan, "results": results,
        "distribution_summary": summarize_results(results),
        "complete": len(results) == len(plan) and all(r["status"] == "completed" for r in results),
    })
    return 0 if len(results) == len(plan) and all(r["status"] == "completed" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
