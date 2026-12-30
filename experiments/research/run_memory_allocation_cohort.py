"""Measure bounded process-local memory allocation during model startup."""
from __future__ import annotations

import argparse
import json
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datapath_doctor.experiment_evidence import sha256_file, validate_record
from experiments.research.run_storage_contention_cohort import advise_model_weights_cold

SCHEMA = Path(__file__).with_name("experiment-record.schema.json")
CONDITIONS = ("baseline", "fault", "recovery")
MAX_SECONDS = 60
MAX_ALLOCATION_BYTES = 5 * 1024**3
HELPER_MAX_SECONDS = 30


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


def balanced_order(repetitions, seed):
    rng = random.Random(seed)
    order = []
    for block in range(1, repetitions + 1):
        conditions = list(CONDITIONS)
        rng.shuffle(conditions)
        order.extend((block, condition) for condition in conditions)
    return order


def distribution(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None}
    med = statistics.median(values)
    return {"count": len(values), "median": med,
            "mad": statistics.median(abs(value - med) for value in values),
            "min": min(values), "max": max(values)}


def psi_snapshot(path):
    try:
        result = {}
        for line in Path(path).read_text().splitlines():
            fields = line.split()
            if not fields:
                continue
            total = next((int(field.split("=", 1)[1]) for field in fields[1:]
                          if field.startswith("total=")), None)
            if total is not None:
                result[fields[0]] = total
        return result
    except (OSError, ValueError):
        return None


def cgroup_path_for(pid=None):
    path = Path(f"/proc/{pid}/cgroup") if pid is not None else Path("/proc/self/cgroup")
    try:
        entry = next(line for line in path.read_text().splitlines() if line.startswith("0::"))
        relative = entry.split("::", 1)[1].lstrip("/")
        return Path("/sys/fs/cgroup") / relative
    except (OSError, StopIteration):
        return None


def cgroup_snapshot(cgroup):
    if cgroup is None:
        return None
    result = {"path": str(cgroup)}
    for name in ("memory.current", "memory.high", "memory.max", "memory.swap.max", "memory.pressure"):
        try:
            value = (cgroup / name).read_text().strip()
            result[name.replace(".", "_")] = int(value) if value.isdigit() else value
        except OSError:
            result[name.replace(".", "_")] = None
    result["memory_high_writeable"] = os.access(cgroup / "memory.high", os.W_OK)
    result["memory_max_writeable"] = os.access(cgroup / "memory.max", os.W_OK)
    try:
        result["memory_events"] = {
            key: int(value) for key, value in
            (line.split() for line in (cgroup / "memory.events").read_text().splitlines())
        }
    except (OSError, ValueError):
        result["memory_events"] = None
    return result


def system_snapshot():
    available = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
                break
    except OSError:
        pass
    return {"mem_available_bytes": available,
            "memory_psi": psi_snapshot("/proc/pressure/memory")}


def model_cli_args(model_dir, model_id, revision, authorization):
    return ["--model-dir", str(Path(model_dir).resolve()), "--model", model_id,
            "--model-revision", revision, "--device", "cuda:0", "--dtype", "float16",
            "--budget-authorization", authorization]


def process_rss_bytes(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def verified_helper_rss(process_rss, helper_record, condition):
    measured = process_rss
    if measured is None and helper_record:
        measured = helper_record.get("vmrss_bytes")
    verified = bool(condition == "fault" and helper_record and measured is not None
                    and measured >= MAX_ALLOCATION_BYTES * 0.90)
    return measured, verified


def memory_helper_script():
    size_gib = MAX_ALLOCATION_BYTES // 1024**3
    return ("import json,mmap,os,sys,time\n"
            f"out=sys.argv[1]; size={size_gib}*1024**3; chunk=4*1024**2; deadline=time.monotonic()+{HELPER_MAX_SECONDS}\n"
            "buf=mmap.mmap(-1,size); page=b'\\x01'*chunk\n"
            "for offset in range(0,size,chunk):\n"
            " if time.monotonic()>=deadline: raise SystemExit('allocation exceeded helper deadline')\n"
            " buf[offset:offset+chunk]=page\n"
            "rss=None\n"
            "for line in open('/proc/self/status'):\n"
            " if line.startswith('VmRSS:'): rss=int(line.split()[1])*1024; break\n"
            "cg=next(x.split('::',1)[1].strip() for x in open('/proc/self/cgroup') if x.startswith('0::'))\n"
            "root='/sys/fs/cgroup'+cg\n"
            "cur=int(open(root+'/memory.current').read().strip())\n"
            "open(out,'w').write(json.dumps({'allocation_bytes':size,'vmrss_bytes':rss,'cgroup_path':root,'cgroup_memory_current_bytes':cur}))\n"
            "time.sleep(max(0,deadline-time.monotonic()))\n")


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


def run_trial(condition, block, model_args, output_root, target_cpus, helper_cpu,
              model_python, authorization):
    run_id = uuid.uuid4().hex
    run = output_root / f"{block:02d}-{condition}-{run_id}"
    run.mkdir(parents=True, exist_ok=False)
    model_root = run / "model-runs"
    model_root.mkdir()
    command = [str(model_python), str(ROOT / "experiments/research/run_model_startup.py"),
               *model_args, "--output-root", str(model_root)]
    helper = target = None
    helper_record_path = run / "helper-telemetry.json"
    target_cgroup = cgroup_path_for()
    cgroup_before = cgroup_snapshot(target_cgroup)
    system_before = system_snapshot()
    cache_advice = []
    status = "failed"
    out = err = ""
    started = utc_now()
    t0 = time.monotonic()
    try:
        cache_advice = advise_model_weights_cold(model_args[model_args.index("--model-dir") + 1])
        marker_path = run / "model-load-started.marker"
        release_path = run / "model-load-release.marker"
        if condition == "fault":
            command.extend(["--model-load-start-marker", str(marker_path),
                            "--model-load-release-marker", str(release_path),
                            "--model-load-sync-timeout-s", str(HELPER_MAX_SECONDS)])
        target = subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, preexec_fn=lambda: set_affinity(target_cpus), start_new_session=True)
        if condition == "fault":
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and not marker_path.exists():
                if target.poll() is not None:
                    break
                time.sleep(0.01)
            if not marker_path.exists():
                raise RuntimeError("target did not reach model_load before synchronization cap")
            helper = subprocess.Popen(
                [sys.executable, "-c", memory_helper_script(), str(helper_record_path)],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                preexec_fn=lambda: (set_affinity([helper_cpu]), os.nice(10)),
                start_new_session=True)
            deadline = time.monotonic() + HELPER_MAX_SECONDS
            while time.monotonic() < deadline and not helper_record_path.exists():
                if helper.poll() is not None:
                    break
                time.sleep(0.05)
            if not helper_record_path.exists():
                raise RuntimeError("memory helper did not reach its bounded allocation")
            release_path.write_text("allocation_ready\n", encoding="utf-8")
        try:
            out, err = target.communicate(timeout=MAX_SECONDS)
            status = "completed" if target.returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            stop_process(target)
            status = "timeout"
            err = "target exceeded 60-second cap\n"
    except BaseException as exc:
        err += f"supervisor failure: {type(exc).__name__}: {exc}\n"
        status = "failed"
    helper_record = json.loads(helper_record_path.read_text()) if helper_record_path.exists() else None
    helper_process_rss = process_rss_bytes(helper.pid) if helper else None
    helper_rss, helper_rss_verified = verified_helper_rss(helper_process_rss, helper_record, condition)
    cgroup_during = cgroup_snapshot(target_cgroup)
    system_after = system_snapshot()
    if helper and helper.poll() is None:
        try:
            helper.wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            pass
    stop_process(helper)
    stop_process(target)
    (run / "model-load-started.marker").unlink(missing_ok=True)
    helper_stderr = (helper.stderr.read().decode("utf-8", errors="replace")[-4000:]
                     if helper and helper.stderr else "")
    elapsed = time.monotonic() - t0
    child_manifests = list(model_root.glob("*/manifest.json"))
    child_manifest = child_manifests[0] if len(child_manifests) == 1 else None
    child = json.loads(child_manifest.read_text()) if child_manifest else None
    child_raw_path = child_manifest.parent / "raw.json" if child_manifest else None
    child_raw = json.loads(child_raw_path.read_text()) if child_raw_path and child_raw_path.exists() else None
    model_load = next((p["total_duration_s"] for p in child_raw["phases"]
                       if p["phase"] == "model_load" and p["success"]), None) if child_raw else None
    model_io = (child_raw.get("phase_system_signals", {}).get("model_load", {})
                .get("process_io_delta") if child_raw else None)
    cgroup_delta = None
    if cgroup_before and cgroup_during:
        before, during = cgroup_before.get("memory_current"), cgroup_during.get("memory_current")
        if before is not None and during is not None:
            cgroup_delta = during - before
    if condition == "fault" and not helper_rss_verified:
        status = "failed"
    (run / "stdout.log").write_text(out, encoding="utf-8")
    (run / "stderr.log").write_text(err, encoding="utf-8")
    raw = {"condition": condition, "balanced_block": block,
           "target_cpu_affinity": target_cpus, "helper_cpu": helper_cpu,
           "model_load_s": model_load, "model_load_process_io_delta": model_io,
           "file_scoped_cache_advice": cache_advice,
           "memory_helper_record": helper_record, "helper_rss_bytes": helper_rss,
           "helper_allocation_verified": helper_rss_verified,
           "cgroup_snapshot_before": cgroup_before, "cgroup_snapshot_during": cgroup_during,
           "cgroup_memory_current_delta_bytes": cgroup_delta,
           "system_memory_before": system_before, "system_memory_after": system_after,
           "helper_pid": helper.pid if helper else None,
           "helper_returncode": helper.returncode if helper else None,
           "helper_stderr_tail": helper_stderr,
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
        "workload": {"name": "qwen_0.5b_startup_cgroup_memory_pressure",
                     "command": command, "model": "Qwen/Qwen2.5-0.5B",
                     "model_provenance": model_args[model_args.index("--model-revision") + 1],
                     "parameters": {"condition": condition, "balanced_block": block,
                                    "target_cpu_affinity": target_cpus,
                                    "helper_cpu": helper_cpu,
                                    "maximum_allocation_bytes": MAX_ALLOCATION_BYTES,
                                    "helper_maximum_seconds": HELPER_MAX_SECONDS,
                                    "target_timeout_seconds": MAX_SECONDS,
                                    "memory_scope": "isolated user systemd scope; target and helper share configured memory limits",
                                    "cgroup_memory_high_bytes": cgroup_before.get("memory_high") if cgroup_before else None,
                                    "cgroup_memory_max_bytes": cgroup_before.get("memory_max") if cgroup_before else None}},
        "fault_injection": {"enabled": condition == "fault",
                            "kind": "bounded_process_memory_allocation" if condition == "fault" else None,
                            "parameters": {"maximum_bytes": MAX_ALLOCATION_BYTES,
                                           "maximum_seconds": HELPER_MAX_SECONDS,
                                           "helper_cpu": helper_cpu,
                                           "cgroup_memory_high_bytes": cgroup_before.get("memory_high") if cgroup_before else None,
                                           "cgroup_memory_max_bytes": cgroup_before.get("memory_max") if cgroup_before else None,
                                           "cgroup_memory_swap_max_bytes": 0} if condition == "fault" else {},
                            "authorization": authorization if condition == "fault" else "not_applicable",
                            "isolation": "one child helper pinned away from the fixed model CPUs; target and helper share a temporary user systemd scope with recorded memory.high/max and zero swap",
                            "rollback": "terminate only recorded helper and target process groups; systemd removes the temporary scope at cohort exit; no host-wide setting changed"},
        "artifacts": [],
        "resource_use": {"budget_authorization": authorization,
                         "duration_seconds": elapsed, "cpu_hours": None, "gpu_hours": None,
                         "memory_peak_bytes": child.get("resource_use", {}).get("memory_peak_bytes") if child else None},
        "limitations": ["A 5 GiB resident allocation is not assumed to create system-wide memory pressure on a 216 GiB guest.",
                        "Memory pressure is judged from cgroup/system PSI and memory events, not allocation size alone.",
                        "Memory.high/max and swap limits apply only inside the temporary systemd user scope.",
                        "File-scoped cache advice is not proof of full eviction; target read_bytes is recorded independently."]}
    for name, role in (("raw.json", "raw_output"), ("stdout.log", "log"), ("stderr.log", "log")):
        manifest["artifacts"].append({"path": name, "role": role, "sha256": sha256_file(run / name)})
    if child_manifest:
        rel = str(child_manifest.relative_to(run))
        manifest["artifacts"].append({"path": rel, "role": "other", "sha256": sha256_file(child_manifest)})
    write_json(run / "manifest.json", manifest)
    validate_record(manifest, json.loads(SCHEMA.read_text()), run)
    return {"run_id": run_id, "condition": condition, "block": block,
            "status": status, "run_dir": str(run), "model_load_s": model_load,
            "helper_rss_bytes": helper_rss, "cgroup_memory_current_delta_bytes": cgroup_delta,
            "fault_allocation_verified": helper_rss_verified}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--model-revision", required=True)
    p.add_argument("--model-python", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--budget-authorization", required=True)
    p.add_argument("--repetitions", type=int, default=5)
    p.add_argument("--seed", type=int, default=8103)
    p.add_argument("--cpus", type=int, nargs=2, default=None)
    p.add_argument("--memory-high-bytes", type=int)
    p.add_argument("--memory-max-bytes", type=int)
    p.add_argument("--memory-swap-max-bytes", type=int)
    args = p.parse_args(argv)
    if not 1 <= args.repetitions <= 5:
        p.error("repetitions must be between 1 and 5")
    if git("status", "--porcelain"):
        p.error("commit source changes before running the cohort")
    if not os.path.isfile(args.model_python) or not os.access(args.model_python, os.X_OK):
        p.error("model-python must be executable")
    limits = (args.memory_high_bytes, args.memory_max_bytes, args.memory_swap_max_bytes)
    if any(value is not None for value in limits):
        if any(value is None for value in limits):
            p.error("all three cgroup memory limit values must be provided together")
        active_cgroup = cgroup_snapshot(cgroup_path_for())
        observed = (active_cgroup.get("memory_high"), active_cgroup.get("memory_max"),
                    active_cgroup.get("memory_swap_max")) if active_cgroup else (None, None, None)
        if observed != limits:
            p.error(f"active systemd scope limits differ: expected={limits}, observed={observed}")
    if os.stat(args.model_dir).st_dev != os.stat("/home/ubuntu").st_dev:
        p.error("model directory must be on the local guest filesystem with /home/ubuntu")
    available = sorted(os.sched_getaffinity(0))
    target_cpus = args.cpus or available[:2]
    helpers = [cpu for cpu in available if cpu not in target_cpus]
    if len(target_cpus) != 2 or not set(target_cpus) <= set(available) or not helpers:
        p.error("need two valid model CPUs and one separate helper CPU")
    if system_snapshot()["mem_available_bytes"] is None or system_snapshot()["mem_available_bytes"] < 8 * 1024**3:
        p.error("at least 8 GiB MemAvailable is required for the bounded 4 GiB allocation")
    output_root = args.output_root.resolve()
    if output_root == ROOT or ROOT in output_root.parents:
        p.error("output root must be outside the checkout")
    cohort_id = uuid.uuid4().hex
    cohort = output_root / cohort_id
    cohort.mkdir(parents=True, exist_ok=False)
    model_args = model_cli_args(args.model_dir, args.model, args.model_revision,
                                args.budget_authorization)
    order = balanced_order(args.repetitions, args.seed)
    results = []
    print(f"Cohort: {cohort}", flush=True)
    for block, condition in order:
        result = run_trial(condition, block, model_args, cohort, target_cpus,
                           helpers[0], args.model_python.absolute(), args.budget_authorization)
        results.append(result)
        write_json(cohort / "cohort-progress.json", {"cohort_id": cohort_id, "seed": args.seed,
                    "order": order, "results": results,
                    "allocation_bytes_max": MAX_ALLOCATION_BYTES})
        print(f"{condition} block {block}: {result['status']} model_load={result['model_load_s']} "
              f"allocation_verified={result['fault_allocation_verified']}", flush=True)
    complete = len(results) == len(order) and all(r["status"] == "completed" for r in results)
    write_json(cohort / "cohort-summary.json", {"cohort_id": cohort_id, "seed": args.seed,
                "order": order, "results": results, "complete": complete,
                "fault_allocation_verified_trials": sum(r["fault_allocation_verified"] for r in results)})
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
