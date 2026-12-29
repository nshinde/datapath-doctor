"""Bounded local-ext4 direct-read contention trials during model startup."""
from __future__ import annotations

import argparse
import json
import mmap
import os
import platform
import random
import signal
import statistics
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
MAX_SECONDS = 60
MAX_FAULT_BYTES = 512 * 1024 * 1024


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def set_affinity(cpus):
    os.sched_setaffinity(0, set(cpus))


def block_reads(dev):
    try:
        fields = Path(f"/sys/dev/block/{dev[0]}:{dev[1]}/stat").read_text().split()
        return {"reads_completed": int(fields[0]), "sectors_read": int(fields[2])}
    except (OSError, ValueError, IndexError):
        return None


def proc_io(pid):
    try:
        result = {}
        for line in Path(f"/proc/{pid}/io").read_text().splitlines():
            key, value = line.split(":", 1)
            result[key] = int(value.strip())
        return result
    except (OSError, ValueError):
        return None


def advise_model_weights_cold(model_dir):
    """Issue file-scoped DONTNEED advice for local model weight files only."""
    advised = []
    for path in sorted(Path(model_dir).glob("*.safetensors")):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        advised.append({"path": str(path), "size_bytes": path.stat().st_size,
                        "advice": "POSIX_FADV_DONTNEED", "scope": "one model file"})
    if not advised:
        raise RuntimeError("no safetensors weight file found for scoped cache advice")
    return advised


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


def distribution(values):
    values = [float(x) for x in values if x is not None]
    if not values:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None}
    med = statistics.median(values)
    return {"count": len(values), "median": med,
            "mad": statistics.median(abs(x - med) for x in values),
            "min": min(values), "max": max(values)}


def balanced_order(repetitions, seed):
    rng = random.Random(seed)
    order = []
    for block in range(1, repetitions + 1):
        conditions = list(CONDITIONS)
        rng.shuffle(conditions)
        order.extend((block, condition) for condition in conditions)
    return order


def direct_read_helper_script():
    """Return the finite two-pass, aligned O_DIRECT helper body."""
    return ("import json,mmap,os,sys,time\n"
            "path,out=sys.argv[1:]\n"
            "fd=os.open(path,os.O_RDONLY|os.O_DIRECT)\n"
            "buf=mmap.mmap(-1,4194304)\n"
            "total=0\n"
            "for i in range(128):\n"
            " if i==64: os.lseek(fd,0,os.SEEK_SET)\n"
            " n=os.readv(fd,[buf])\n"
            " if n!=4194304: raise RuntimeError(f'short direct read: {n}')\n"
            " total+=n; time.sleep(0.04)\n"
            "io={}\n"
            "for line in open('/proc/self/io'):\n"
            " k,v=line.split(':',1); io[k]=int(v)\n"
            "open(out,'w').write(json.dumps({'bytes_read':total,'proc_io':io}))\n"
            "os.close(fd)\n")


def run_trial(condition, block, model_args, output_root, target_cpus,
              helper_cpu, payload, dev, authorization, model_python):
    run_id = uuid.uuid4().hex
    run = output_root / f"{block:02d}-{condition}-{run_id}"
    run.mkdir(parents=True, exist_ok=False)
    model_root = run / "model-runs"
    model_root.mkdir()
    command = [str(model_python), str(ROOT / "experiments/research/run_model_startup.py"),
               *model_args, "--output-root", str(model_root)]
    helper = target = None
    helper_record_path = run / "helper-telemetry.json"
    block_before = block_reads(dev)
    started = utc_now()
    t0 = time.monotonic()
    status = "failed"
    out = err = ""
    cache_advice = []
    cache_advice_error = None
    try:
        cache_advice = advise_model_weights_cold(model_args[model_args.index("--model-dir") + 1])
        if condition == "fault":
            # Exactly 512 MiB of aligned O_DIRECT reads, paced over about five
            # seconds so the helper overlaps model loading. No cache is dropped.
            script = direct_read_helper_script()
            helper = subprocess.Popen(
                [sys.executable, "-c", script, str(payload), str(helper_record_path)],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                preexec_fn=lambda: (set_affinity([helper_cpu]), os.nice(10)),
                start_new_session=True)
        target = subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, preexec_fn=lambda: set_affinity(target_cpus), start_new_session=True)
        try:
            out, err = target.communicate(timeout=MAX_SECONDS)
            status = "completed" if target.returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            stop_process(target)
            out, err, status = "", "target exceeded 60-second cap\n", "timeout"
    except BaseException as exc:
        status = "failed"
        cache_advice_error = f"{type(exc).__name__}: {exc}"
        err = (err or "") + f"supervisor failure: {cache_advice_error}\n"
    finally:
        # Let the finite-count helper finish its remaining direct reads, but
        # bound post-target work. If it exceeds 1.5 seconds, stop only its
        # process group and preserve the partial/unverified record.
        if helper and helper.poll() is None:
            try:
                helper.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                pass
        stop_process(helper)
        stop_process(target)
    helper_stderr = ""
    if helper and helper.stderr:
        helper_stderr = helper.stderr.read().decode("utf-8", errors="replace")[-4000:]
    elapsed = time.monotonic() - t0
    block_after = block_reads(dev)
    (run / "stdout.log").write_text(out, encoding="utf-8")
    (run / "stderr.log").write_text(err, encoding="utf-8")
    child_manifests = list(model_root.glob("*/manifest.json"))
    child_manifest = child_manifests[0] if len(child_manifests) == 1 else None
    child = json.loads(child_manifest.read_text()) if child_manifest else None
    child_raw_path = child_manifest.parent / "raw.json" if child_manifest else None
    child_raw = json.loads(child_raw_path.read_text()) if child_raw_path and child_raw_path.exists() else None
    model_load = next((p["total_duration_s"] for p in child_raw["phases"]
                       if p["phase"] == "model_load" and p["success"]), None) if child_raw else None
    model_io = (child_raw.get("phase_system_signals", {}).get("model_load", {})
                .get("process_io_delta") if child_raw else None)
    helper_record = json.loads(helper_record_path.read_text()) if helper_record_path.exists() else None
    helper_read_delta = helper_record.get("proc_io", {}).get("read_bytes") if helper_record else None
    sector_delta = (block_after["sectors_read"] - block_before["sectors_read"]
                    if block_before and block_after else None)
    delivered = bool(condition == "fault" and helper_record is not None
                     and helper_record.get("bytes_read") == MAX_FAULT_BYTES
                     and helper_read_delta is not None and helper_read_delta >= MAX_FAULT_BYTES
                     and sector_delta is not None and sector_delta >= MAX_FAULT_BYTES // 512)
    if condition == "fault" and not delivered:
        status = "failed"
    raw = {"condition": condition, "balanced_block": block,
           "target_cpu_affinity": target_cpus, "helper_cpu": helper_cpu,
           "model_load_s": model_load,
           "file_scoped_cache_advice": cache_advice,
           "cache_advice_error": cache_advice_error,
           "model_load_process_io_delta": model_io,
           "helper_read_bytes_delta": helper_read_delta,
           "helper_bytes_read": helper_record.get("bytes_read") if helper_record else None,
           "helper_returncode": helper.returncode if helper else None,
           "helper_stderr_tail": helper_stderr,
           "block_device_before": block_before, "block_device_after": block_after,
           "block_device_sector_delta": sector_delta,
           "fault_delivery_independently_verified": delivered,
           "target_child_manifest": str(child_manifest.relative_to(run)) if child_manifest else None,
           "target_child_status": child.get("status") if child else None,
           "runner_elapsed_s": elapsed}
    write_json(run / "raw.json", raw)
    manifest = {
        "schema_version": "1.0", "run_id": run_id,
        "status": status if status in {"completed", "failed", "aborted"} else "failed",
        "experiment_type": "fault_injection" if condition == "fault" else "performance",
        "started_at_utc": started, "ended_at_utc": utc_now(),
        "source": {"repository": "nshinde/datapath-doctor", "commit": git("rev-parse", "HEAD"), "dirty": False},
        "environment": {"os": platform.system(), "architecture": platform.machine(),
                        "hardware": {"cpu_logical_count": os.cpu_count()},
                        "software": {"python": platform.python_version(), "kernel": platform.release()}},
        "workload": {"name": "qwen_0.5b_startup_storage_read_contention",
                     "command": command, "model": "Qwen/Qwen2.5-0.5B",
                     "model_provenance": model_args[model_args.index("--model-revision") + 1],
                     "parameters": {"condition": condition, "balanced_block": block,
                                    "target_cpu_affinity": target_cpus, "helper_cpu": helper_cpu,
                                    "payload_bytes_max": MAX_FAULT_BYTES,
                                    "target_timeout_seconds": MAX_SECONDS,
                                    "filesystem": "local ext4",
                                    "cache_control": "file-scoped POSIX_FADV_DONTNEED requested before each trial; task read_bytes independently recorded"}},
        "fault_injection": {"enabled": condition == "fault",
                            "kind": "bounded_o_direct_read_contention" if condition == "fault" else None,
                            "parameters": {"maximum_bytes": MAX_FAULT_BYTES, "helper_nice": 10,
                                           "helper_cpu": helper_cpu} if condition == "fault" else {},
                            "authorization": authorization if condition == "fault" else "not_applicable",
                            "isolation": "one finite-count child helper on a separate CPU; model process affinity fixed",
                            "rollback": "terminate only recorded child process groups; no host settings changed"},
        "artifacts": [],
        "resource_use": {"budget_authorization": authorization,
                         "duration_seconds": elapsed, "cpu_hours": None, "gpu_hours": None,
                         "memory_peak_bytes": child.get("resource_use", {}).get("memory_peak_bytes") if child else None},
        "limitations": ["File-scoped cache advice is not proof of full eviction; model-load process read_bytes and block counters are reported as independent observations.",
                        "The fault is guest-visible local ext4 direct-read contention, not attached storage latency.",
                        "Storage attribution requires independent helper read_bytes and block-device sector evidence."]}
    for name, role in (("raw.json", "raw_output"), ("stdout.log", "log"), ("stderr.log", "log")):
        manifest["artifacts"].append({"path": name, "role": role, "sha256": sha256_file(run / name)})
    if child_manifest:
        rel = str(child_manifest.relative_to(run))
        manifest["artifacts"].append({"path": rel, "role": "other", "sha256": sha256_file(child_manifest)})
    write_json(run / "manifest.json", manifest)
    validate_record(manifest, json.loads(SCHEMA.read_text()), run)
    return {"run_id": run_id, "condition": condition, "block": block,
            "status": status, "run_dir": str(run), "model_load_s": model_load,
            "helper_read_bytes": helper_read_delta, "block_sector_delta": sector_delta,
            "fault_delivery_verified": delivered}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--model-revision", required=True)
    p.add_argument("--payload", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--budget-authorization", required=True)
    p.add_argument("--model-python", type=Path, default=Path(sys.executable),
                   help="interpreter for the model child; defaults to supervisor interpreter")
    p.add_argument("--repetitions", type=int, default=5)
    p.add_argument("--seed", type=int, default=7301)
    p.add_argument("--cpus", type=int, nargs=2, default=None)
    args = p.parse_args(argv)
    if not 1 <= args.repetitions <= 5:
        p.error("repetitions must be between 1 and 5 (512 MiB maximum per fault trial)")
    if not args.budget_authorization.strip():
        p.error("budget authorization is required")
    if not args.model_python.is_file() or not os.access(args.model_python, os.X_OK):
        p.error("--model-python must be an executable file")
    if git("status", "--porcelain"):
        p.error("commit source changes before running the cohort")
    if args.payload.stat().st_size != 256 * 1024 * 1024:
        p.error("payload must be the dedicated 256 MiB research file")
    payload_dev = os.stat(args.payload).st_dev
    model_dev = os.stat(args.model_dir).st_dev
    if payload_dev != model_dev:
        p.error("model and payload must reside on the same guest filesystem")
    available = sorted(os.sched_getaffinity(0))
    target_cpus = args.cpus or available[:2]
    helpers = [cpu for cpu in available if cpu not in target_cpus]
    if len(target_cpus) != 2 or not set(target_cpus) <= set(available) or not helpers:
        p.error("need two valid model CPUs and one separate helper CPU")
    output_root = args.output_root.resolve()
    if output_root == ROOT or ROOT in output_root.parents:
        p.error("output root must be outside the checkout")
    cohort_id = uuid.uuid4().hex
    cohort = output_root / cohort_id
    cohort.mkdir(parents=True, exist_ok=False)
    model_args = ["--model-dir", str(args.model_dir.resolve()), "--model", "Qwen/Qwen2.5-0.5B",
                  "--model-revision", args.model_revision, "--device", "cuda:0", "--dtype", "float16",
                  "--budget-authorization", args.budget_authorization]
    dev = (os.major(payload_dev), os.minor(payload_dev))
    order = balanced_order(args.repetitions, args.seed)
    results = []
    print(f"Cohort: {cohort}", flush=True)
    for block, condition in order:
        result = run_trial(condition, block, model_args, cohort, target_cpus,
                           helpers[0], args.payload.resolve(), dev,
                           args.budget_authorization, args.model_python.absolute())
        results.append(result)
        write_json(cohort / "cohort-progress.json", {"cohort_id": cohort_id, "seed": args.seed,
                    "order": order, "results": results, "payload_bytes_cap_per_fault": MAX_FAULT_BYTES})
        print(f"{condition} block {block}: {result['status']} model_load={result['model_load_s']} "
              f"fault_verified={result['fault_delivery_verified']}", flush=True)
        if result["status"] != "completed":
            break
    summary = {"cohort_id": cohort_id, "seed": args.seed, "order": order,
               "results": results, "complete": len(results) == len(order)
               and all(x["status"] == "completed" for x in results),
               "fault_delivery_verified_trials": sum(x["fault_delivery_verified"] for x in results)}
    write_json(cohort / "cohort-summary.json", summary)
    return 0 if summary["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
