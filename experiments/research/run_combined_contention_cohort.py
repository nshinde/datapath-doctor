"""Run balanced storage-only, CPU-only, and combined startup contention trials."""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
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
from experiments.research.run_storage_contention_cohort import (
    MAX_FAULT_BYTES,
    SCHEMA,
    advise_model_weights_cold,
    block_reads,
    direct_read_helper_script,
    proc_io,
    set_affinity,
    stop_process,
)

CONDITIONS = ("baseline", "storage", "cpu", "combined", "recovery")
MAX_SECONDS = 60
CPU_HELPER_SECONDS = 35


def balanced_order(repetitions: int, seed: int):
    rng = random.Random(seed)
    result = []
    for block in range(1, repetitions + 1):
        block_conditions = list(CONDITIONS)
        rng.shuffle(block_conditions)
        result.extend((block, condition) for condition in block_conditions)
    return result


def distribution(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None}
    median = statistics.median(values)
    return {"count": len(values), "median": median,
            "mad": statistics.median(abs(v - median) for v in values),
            "min": min(values), "max": max(values)}


def same_filesystem(first: Path, second: Path) -> bool:
    return os.stat(first).st_dev == os.stat(second).st_dev


def workload_name(model: str) -> str:
    model_slug = model.rsplit("/", 1)[-1].lower().replace(".", "_").replace("-", "_")
    return f"{model_slug}_combined_cpu_storage_startup"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def write_json(path: Path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def cpu_seconds(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().split()
        return (int(fields[13]) + int(fields[14])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None


def trial_fault_metadata(condition, cpus, storage_cpu):
    has_storage = condition in ("storage", "combined")
    has_cpu = condition in ("cpu", "combined")
    return {
        "enabled": has_storage or has_cpu,
        "kind": "+".join(kind for kind, active in (("paced_local_ext4_direct_read", has_storage),
                                                     ("single_cpu_contention", has_cpu)) if active) or None,
        "parameters": {
            "storage_bytes_max": MAX_FAULT_BYTES if has_storage else 0,
            "storage_helper_cpu": storage_cpu if has_storage else None,
            "cpu_helper_affinity": [cpus[0]] if has_cpu else [],
            "cpu_helper_nice": 10 if has_cpu else None,
            "cpu_helper_max_seconds": CPU_HELPER_SECONDS if has_cpu else 0,
            "target_cpus": list(cpus),
        } if has_storage or has_cpu else {},
        "authorization": "user explicitly authorized bounded fault experiments" if has_storage or has_cpu else "not_applicable",
        "isolation": "single target model process; helpers have separate process groups; storage helper CPU is outside target affinity",
        "rollback": "terminate only recorded helper and target process groups; no host-wide or cgroup settings changed",
    }


def run_trial(condition, block, cohort_dir, args, model_args, cpus, storage_cpu, device):
    trial_id = uuid.uuid4().hex
    run = cohort_dir / f"{block:02d}-{condition}-{trial_id}"
    run.mkdir(parents=True, exist_ok=False)
    child_root = run / "model-runs"
    child_root.mkdir()
    helper_path = run / "storage-helper.json"
    target_command = [str(args.model_python), str(ROOT / "experiments/research/run_model_startup.py"),
                      *model_args, "--output-root", str(child_root)]
    has_storage = condition in ("storage", "combined")
    has_cpu = condition in ("cpu", "combined")
    helpers = []
    target = None
    cpu_start = None
    cpu_end = None
    before = block_reads(device)
    started = datetime.now(timezone.utc).isoformat()
    begin = time.monotonic()
    out = err = ""
    status = "failed"
    return_code = None
    advice = []
    try:
        advice = advise_model_weights_cold(args.model_dir)
        if has_cpu:
            burner_script = (
                "import time\nend=time.monotonic()+" + str(CPU_HELPER_SECONDS) + "\n"
                "x=1\nwhile time.monotonic()<end:\n x=(x*1664525+1013904223)&0xffffffff\n"
            )
            burner = subprocess.Popen(
                [sys.executable, "-c", burner_script], stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                preexec_fn=lambda: (set_affinity([cpus[0]]), os.nice(10)), start_new_session=True,
            )
            helpers.append(("cpu", burner))
            time.sleep(0.15)
            cpu_start = cpu_seconds(burner.pid)
        if has_storage:
            storage = subprocess.Popen(
                [sys.executable, "-c", direct_read_helper_script(), str(args.payload), str(helper_path)],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                preexec_fn=lambda: set_affinity([storage_cpu]), start_new_session=True,
            )
            helpers.append(("storage", storage))
        target = subprocess.Popen(
            target_command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, preexec_fn=lambda: set_affinity(cpus), start_new_session=True,
        )
        try:
            out, err = target.communicate(timeout=MAX_SECONDS)
            return_code = target.returncode
            status = "completed" if return_code == 0 else "failed"
        except subprocess.TimeoutExpired:
            stop_process(target)
            status = "failed"
            err = (err or "") + f"target exceeded {MAX_SECONDS}-second cap\n"
    except BaseException as exc:
        status = "failed"
        err += f"supervisor error: {type(exc).__name__}: {exc}\n"
    finally:
        # The paced storage helper is allowed to finish its fixed 512 MiB. Both
        # helpers are bounded and only their own process groups are cleaned up.
        for helper_kind, process in helpers:
            if helper_kind == "cpu":
                cpu_end = cpu_seconds(process.pid)
            if process.poll() is None:
                try:
                    process.wait(timeout=6 if helper_kind == "storage" else 1)
                except subprocess.TimeoutExpired:
                    pass
            stop_process(process)
    elapsed = time.monotonic() - begin
    after = block_reads(device)
    (run / "stdout.log").write_text(out, encoding="utf-8")
    (run / "stderr.log").write_text(err, encoding="utf-8")
    cpu_delta = cpu_end - cpu_start if cpu_end is not None and cpu_start is not None else None
    storage_record = json.loads(helper_path.read_text()) if helper_path.is_file() else None
    storage_bytes = storage_record.get("bytes_read") if storage_record else None
    storage_io = storage_record.get("proc_io") if storage_record else None
    sector_delta = after["sectors_read"] - before["sectors_read"] if after and before else None
    storage_verified = bool(has_storage and storage_bytes == MAX_FAULT_BYTES and storage_io
                            and storage_io.get("read_bytes", 0) >= MAX_FAULT_BYTES
                            and sector_delta is not None and sector_delta >= MAX_FAULT_BYTES // 512)
    cpu_verified = bool(has_cpu and cpu_delta is not None and cpu_delta > 0.1)
    if (has_storage and not storage_verified) or (has_cpu and not cpu_verified):
        status = "failed"
    children = list(child_root.glob("*/manifest.json"))
    child_manifest = children[0] if len(children) == 1 else None
    child = json.loads(child_manifest.read_text()) if child_manifest else None
    child_raw_path = child_manifest.parent / "raw.json" if child_manifest else None
    child_raw = json.loads(child_raw_path.read_text()) if child_raw_path and child_raw_path.is_file() else None
    load_s = next((phase["total_duration_s"] for phase in child_raw["phases"]
                   if phase["phase"] == "model_load" and phase["success"]), None) if child_raw else None
    raw = {
        "condition": condition, "balanced_block": block, "target_model_load_s": load_s,
        "target_status": child.get("status") if child else None,
        "storage_helper": {"expected_bytes": MAX_FAULT_BYTES if has_storage else 0,
                           "bytes_read": storage_bytes, "proc_read_bytes": storage_io.get("read_bytes") if storage_io else None,
                           "device_sector_delta": sector_delta, "verified": storage_verified,
                           "cpu_affinity": storage_cpu if has_storage else None},
        "cpu_helper": {"cpu_time_s": cpu_delta, "verified": cpu_verified,
                       "cpu_affinity": [cpus[0]] if has_cpu else [], "nice": 10 if has_cpu else None},
        "file_scoped_cache_advice": advice, "elapsed_s": elapsed, "runner_returncode": return_code,
    }
    write_json(run / "raw.json", raw)
    record = {
        "schema_version": "1.0", "run_id": trial_id, "status": status,
        "experiment_type": "fault_injection" if has_storage or has_cpu else "performance",
        "started_at_utc": started, "ended_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {"repository": "nshinde/datapath-doctor", "commit": git("rev-parse", "HEAD"), "dirty": False},
        "environment": {"os": platform.system(), "architecture": platform.machine(),
                        "hardware": {"cpu_logical_count": os.cpu_count()},
                        "software": {"python": platform.python_version(), "kernel": platform.release()}},
        "workload": {"name": workload_name(args.model), "model": args.model,
                     "model_provenance": args.model_revision,
                     "command": ["python", "experiments/research/run_combined_contention_cohort.py",
                                 "--model-dir", "<local-model-directory>", "--model", args.model,
                                 "--model-revision", args.model_revision, "--condition", condition,
                                 "--block", str(block), "--output-root", "<artifact-directory>"],
                     "parameters": {"condition": condition, "block": block,
                                    "target_cpus": list(cpus), "storage_cpu": storage_cpu,
                                    "max_trial_seconds": MAX_SECONDS}},
        "fault_injection": trial_fault_metadata(condition, cpus, storage_cpu),
        "artifacts": [],
        "resource_use": {"budget_authorization": args.budget_authorization, "duration_seconds": elapsed,
                         "cpu_hours": None, "gpu_hours": None,
                         "memory_peak_bytes": child_raw.get("gpu_allocated_peak_bytes") if child_raw else None},
        "limitations": [
            "The target is a public Qwen2.5-0.5B single-process startup workload on guest ext4.",
            "O_DIRECT contention is guest-device-visible on /dev/vda1; it does not represent virtiofs or network storage.",
            "CPU helper use is independently measured, but system-wide CPU PSI is not process attribution.",
            "Baseline and recovery are time-separated controls, not a proof of absence of all background load.",
        ],
    }
    for path, role in ((run / "raw.json", "raw_output"), (run / "stdout.log", "log"),
                       (run / "stderr.log", "log")):
        record["artifacts"].append({"path": path.name, "role": role, "sha256": sha256_file(path)})
    if helper_path.is_file():
        record["artifacts"].append({"path": helper_path.name, "role": "other", "sha256": sha256_file(helper_path)})
    if child_manifest:
        for child_path, role in ((child_manifest, "other"), (child_raw_path, "raw_output")):
            if child_path and child_path.is_file():
                record["artifacts"].append({"path": child_path.relative_to(run).as_posix(),
                                            "role": role, "sha256": sha256_file(child_path)})
    write_json(run / "manifest.json", record)
    validate_record(record, json.loads(SCHEMA.read_text(encoding="utf-8")), run)
    return {"run_id": trial_id, "condition": condition, "block": block, "status": status,
            "model_load_s": load_s, "storage_verified": storage_verified,
            "cpu_verified": cpu_verified, "run_dir": str(run)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--model-python", type=Path, required=True)
    parser.add_argument("--target-cpus", type=int, nargs=2, default=(0, 1))
    parser.add_argument("--storage-cpu", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=4481)
    parser.add_argument("--budget-authorization", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    allowed = os.sched_getaffinity(0)
    cpus = tuple(args.target_cpus)
    if len(set(cpus)) != 2 or any(cpu not in allowed for cpu in (*cpus, args.storage_cpu)):
        parser.error("target and storage CPUs must be distinct allowed CPUs")
    if args.storage_cpu in cpus:
        parser.error("storage helper CPU must be outside target affinity")
    if not 1 <= args.repetitions <= 10 or not args.budget_authorization.strip():
        parser.error("repetitions must be 1–10 and authorization must be nonempty")
    if not args.model_dir.is_dir() or not (args.model_dir / "config.json").is_file():
        parser.error("model-dir must contain local pinned model configuration")
    if not args.payload.is_file() or args.payload.stat().st_size < 256 * 1024**2:
        parser.error("payload must contain at least 256 MiB")
    if not same_filesystem(args.model_dir, args.payload):
        parser.error("model and contention payload must be on the same guest block filesystem")
    if not args.model_python.is_file():
        parser.error("model-python must be an executable file")
    output_root = args.output_root.resolve()
    if output_root == ROOT or ROOT in output_root.parents:
        parser.error("output root must be outside the source checkout")
    if git("status", "--porcelain"):
        parser.error("commit source changes before running the cohort")
    cohort_id = uuid.uuid4().hex
    cohort_dir = output_root / cohort_id
    cohort_dir.mkdir(parents=True, exist_ok=False)
    device = (os.major(os.stat(args.model_dir).st_dev), os.minor(os.stat(args.model_dir).st_dev))
    order = balanced_order(args.repetitions, args.seed)
    model_args = ["--model-dir", str(args.model_dir), "--model", args.model,
                  "--model-revision", args.model_revision, "--device", "cuda:0",
                  "--dtype", "float16", "--budget-authorization", args.budget_authorization]
    results = []
    for block, condition in order:
        result = run_trial(condition, block, cohort_dir, args, model_args, cpus,
                           args.storage_cpu, device)
        results.append(result)
        print(json.dumps(result), flush=True)
    summary = {
        "cohort_id": cohort_id, "source_commit": git("rev-parse", "HEAD"),
        "seed": args.seed, "blocks": args.repetitions,
        "storage_traffic_max_bytes": args.repetitions * 2 * MAX_FAULT_BYTES,
        "condition_distributions": {
            condition: {
                "model_load_s": distribution(item["model_load_s"] for item in results if item["condition"] == condition),
                "completed": sum(item["status"] == "completed" for item in results if item["condition"] == condition),
                "storage_verified": sum(item["storage_verified"] for item in results if item["condition"] == condition),
                "cpu_verified": sum(item["cpu_verified"] for item in results if item["condition"] == condition),
            } for condition in CONDITIONS
        },
        "trials": results,
        "limitations": ["Development cohort only; no held-out diagnostic metrics.",
                        "The observed guest block device is root ext4, not the attached virtiofs path.",
                        "A 4 GiB allocation did not create pressure; this cohort does not test memory pressure."],
    }
    write_json(cohort_dir / "cohort-summary.json", summary)
    (cohort_dir / "cohort-summary.sha256").write_text(
        f"{sha256_file(cohort_dir / 'cohort-summary.json')}  cohort-summary.json\n", encoding="utf-8")
    print(f"Cohort summary: {cohort_dir / 'cohort-summary.json'}", flush=True)
    return 0 if all(item["status"] == "completed" for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
