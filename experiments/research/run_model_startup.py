"""Measure public local model startup and a synchronized first-token request.

The model and tokenizer must already exist at the pinned local revision. This
runner performs no download, cache eviction, fault injection, compilation or
snapshot operation. Run one process per trial on an isolated authorized host.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from datapath_doctor.collectors.model_load_phases import ModelLoadPhaseProfiler
from datapath_doctor.experiment_evidence import sha256_file, validate_record

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = Path(__file__).with_name("experiment-record.schema.json")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def model_inventory(model_dir):
    return [
        {"path": p.name, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
        for p in sorted(model_dir.iterdir()) if p.is_file()
        and p.name != "SHA256SUMS" and not p.name.startswith(".")
    ]


def proc_io_snapshot(path=Path("/proc/self/io")):
    try:
        values = {}
        for line in Path(path).read_text().splitlines():
            key, value = line.split(":", 1)
            values[key.strip()] = int(value.strip())
        return values
    except OSError:
        return None


def psi_total_snapshot(path=Path("/proc/pressure/cpu")):
    try:
        for line in Path(path).read_text().splitlines():
            fields = line.split()
            if fields and fields[0] == "some":
                return int(next(value.split("=", 1)[1] for value in fields[1:]
                                if value.startswith("total=")))
    except (OSError, StopIteration, ValueError):
        return None
    return None


def process_schedstat_snapshot(task_root=Path("/proc/self/task")):
    """Sum Linux scheduler runtime/wait counters across current process threads."""
    total_wait_ns = 0
    count = 0
    try:
        paths = list(Path(task_root).glob("*/schedstat"))
    except OSError:
        return None
    for path in paths:
        try:
            fields = path.read_text(encoding="ascii").split()
            if len(fields) < 2:
                continue
            total_wait_ns += int(fields[1])
            count += 1
        except (OSError, ValueError):
            continue
    return {"task_count": count, "runnable_wait_ns": total_wait_ns} if count else None


def cgroup_memory_snapshot():
    try:
        entry = next(line for line in Path("/proc/self/cgroup").read_text().splitlines()
                     if line.startswith("0::"))
        cgroup = Path("/sys/fs/cgroup") / entry.split("::", 1)[1].lstrip("/")
        pressure = psi_total_snapshot(cgroup / "memory.pressure")
        events = {}
        for line in (cgroup / "memory.events").read_text().splitlines():
            key, value = line.split()
            events[key] = int(value)
        return {"path": str(cgroup), "memory_pressure_some_total_us": pressure,
                "memory_events": events}
    except (OSError, StopIteration, ValueError):
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Public model identifier")
    parser.add_argument("--model-revision", required=True, help="Exact public repository revision")
    parser.add_argument("--device", choices=["cuda:0"], default="cuda:0")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--instrumentation-mode", choices=["instrumented", "control"],
                        default="instrumented",
                        help="control omits phase profiler, system snapshots and CUDA events")
    parser.add_argument("--prompt", default="Datapath diagnostics begin with")
    parser.add_argument("--model-load-start-marker", type=Path,
                        help="Write a synchronization marker immediately before model loading")
    parser.add_argument("--model-load-release-marker", type=Path,
                        help="Wait for this marker after the start marker and before model loading")
    parser.add_argument("--model-load-sync-timeout-s", type=float, default=45.0,
                        help="Maximum wait for the model-load release marker")
    parser.add_argument("--budget-authorization", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    model_dir = args.model_dir.resolve()
    if not model_dir.is_dir() or not (model_dir / "config.json").is_file():
        parser.error("model-dir must contain the pinned local model configuration")
    if not args.prompt or len(args.prompt) > 4096:
        parser.error("prompt must contain 1–4096 characters")
    if not args.budget_authorization.strip() or not args.model_revision.strip():
        parser.error("model revision and budget authorization must be nonempty")
    if args.model_load_sync_timeout_s <= 0:
        parser.error("model-load synchronization timeout must be positive")
    output_root = args.output_root.resolve()
    if output_root == ROOT or ROOT in output_root.parents:
        parser.error("output-root must be outside the source checkout")
    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain"):
        parser.error("commit or stash source changes before benchmarking")

    run_id = uuid.uuid4().hex
    run = output_root / run_id
    run.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {run}", flush=True)
    started = utc_now()
    start = time.perf_counter()
    profiler = ModelLoadPhaseProfiler()
    hardware = {"cpu_logical_count": os.cpu_count()}
    software = {"python": platform.python_version(), "kernel": platform.release()}
    record = {
        "schema_version": "1.0", "run_id": run_id, "status": "running",
        "experiment_type": "performance", "started_at_utc": started,
        "source": {"repository": "nshinde/datapath-doctor", "commit": commit, "dirty": False},
        "environment": {"os": platform.system(), "architecture": platform.machine(),
                        "hardware": hardware, "software": software},
        "workload": {
            "name": "public_model_startup_first_token",
            "command": ["python", "experiments/research/run_model_startup.py",
                        "--model-dir", "<local-model-directory>", "--model", args.model,
                        "--model-revision", args.model_revision, "--device", args.device,
                        "--dtype", args.dtype, "--prompt", "<prompt-redacted>",
                        "--budget-authorization", args.budget_authorization,
                        "--output-root", "<artifact-directory>"],
            "model": args.model, "model_provenance": args.model_revision,
            "parameters": {"device": args.device, "dtype": args.dtype,
                           "prompt_sha256": hashlib.sha256(args.prompt.encode()).hexdigest(),
                           "prompt_characters": len(args.prompt), "warmup_new_tokens": 1,
                           "measured_new_tokens": 1, "cache_condition": "unknown",
                           "instrumentation_mode": args.instrumentation_mode},
        },
        "fault_injection": {"enabled": False, "kind": None, "parameters": {},
                            "authorization": "not_applicable", "isolation": "caller_authorized",
                            "rollback": "not_applicable"},
        "artifacts": [],
        "resource_use": {"budget_authorization": args.budget_authorization,
                         "duration_seconds": None, "cpu_hours": None,
                         "gpu_hours": None, "memory_peak_bytes": None},
        "limitations": [
            "Loads one local model revision with Transformers; not a serving scheduler or concurrent session workload.",
            "First-token timing follows one warmup request and includes tokenization, generation and CUDA completion wait.",
            "Cache residency is unknown; no cache state was changed or independently measured.",
            "Software wall-clock phases are not hardware counters or causal diagnoses.",
            "Compile, snapshot restore and pageable/pinned controls are not measured by this runner.",
        ],
    }
    write_json(run / "manifest.json", record)
    raw = {"error_type": None, "phases": [], "model_files": [],
           "input_tokens": None, "output_tokens": None,
           "first_token_latency_s": None, "gpu_allocated_peak_bytes": None,
           "cuda_event_durations": [],
           "phase_system_signals": {},
           "instrumentation_mode": args.instrumentation_mode,
           "model_load_start_marker_written": False,
           "model_load_release_wait_s": None,
           "lifecycle": {"model_ready_elapsed_s": None,
                         "request_start_elapsed_s": None}}
    exit_code = 0
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        software.update(torch=torch.__version__, cuda_runtime=torch.version.cuda,
                        transformers=transformers.__version__)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        try:
            driver = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True, stderr=subprocess.DEVNULL,
            ).strip().splitlines()[0]
            software["nvidia_driver"] = driver
        except (OSError, subprocess.SubprocessError, IndexError):
            software["nvidia_driver"] = "unavailable"

        dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
        instrument = args.instrumentation_mode == "instrumented"

        def measure(phase, operation, *, wait_for_completion=None):
            if instrument:
                return profiler.measure(phase, operation,
                                        wait_for_completion=wait_for_completion)
            result = operation()
            if wait_for_completion is not None:
                wait_for_completion()
            return result

        tokenizer = measure(
            "tokenizer_load",
            lambda: AutoTokenizer.from_pretrained(model_dir, local_files_only=True),
        )
        if args.model_load_start_marker:
            marker = args.model_load_start_marker.resolve()
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("model_load_start\n", encoding="utf-8")
            raw["model_load_start_marker_written"] = True
        if args.model_load_release_marker:
            release_marker = args.model_load_release_marker.resolve()
            wait_started = time.perf_counter()
            deadline = wait_started + args.model_load_sync_timeout_s
            while not release_marker.is_file() and time.perf_counter() < deadline:
                time.sleep(0.01)
            raw["model_load_release_wait_s"] = time.perf_counter() - wait_started
            if not release_marker.is_file():
                raise TimeoutError("model-load release marker was not created before timeout")
        io_before = proc_io_snapshot() if instrument else None
        cpu_psi_before = psi_total_snapshot() if instrument else None
        schedstat_before = process_schedstat_snapshot() if instrument else None
        cgroup_memory_before = cgroup_memory_snapshot() if instrument else None
        model_load_started = time.perf_counter()
        model = measure(
            "model_load",
            lambda: AutoModelForCausalLM.from_pretrained(
                model_dir, local_files_only=True, torch_dtype=dtype,
                trust_remote_code=False,
            ),
        )
        phase_duration = time.perf_counter() - model_load_started
        io_after = proc_io_snapshot() if instrument else None
        cpu_psi_after = psi_total_snapshot() if instrument else None
        schedstat_after = process_schedstat_snapshot() if instrument else None
        cgroup_memory_after = cgroup_memory_snapshot() if instrument else None
        model_load_signals = {}
        if io_before is not None and io_after is not None:
            model_load_signals["process_io_delta"] = {
                key: io_after.get(key, 0) - io_before.get(key, 0)
                for key in ("rchar", "read_bytes")
            }
        if cpu_psi_before is not None and cpu_psi_after is not None:
            psi_delta = cpu_psi_after - cpu_psi_before
            model_load_signals.update({
                "cpu_psi_some_total_delta_us": psi_delta,
                "cpu_psi_some_fraction": (psi_delta / (phase_duration * 1e6)
                                           if phase_duration > 0 else None),
                "cpu_psi_scope": "system-wide cumulative PSI some time over model_load phase",
            })
        if schedstat_before is not None and schedstat_after is not None:
            wait_delta_ns = schedstat_after["runnable_wait_ns"] - schedstat_before["runnable_wait_ns"]
            model_load_signals.update({
                "process_runnable_wait_s": max(0, wait_delta_ns) / 1e9,
                "process_runnable_wait_fraction": (max(0, wait_delta_ns) / (phase_duration * 1e9)
                                                    if phase_duration > 0 else None),
                "process_schedstat_tasks_before": schedstat_before["task_count"],
                "process_schedstat_tasks_after": schedstat_after["task_count"],
                "process_schedstat_scope": "sum of /proc/self/task/*/schedstat wait_ns for observed threads; threads created during phase can add cumulative wait",
            })
        if (cgroup_memory_before is not None and cgroup_memory_after is not None and
                cgroup_memory_before.get("memory_pressure_some_total_us") is not None and
                cgroup_memory_after.get("memory_pressure_some_total_us") is not None):
            psi_delta = (cgroup_memory_after["memory_pressure_some_total_us"] -
                         cgroup_memory_before["memory_pressure_some_total_us"])
            high_before = cgroup_memory_before["memory_events"].get("high", 0)
            high_after = cgroup_memory_after["memory_events"].get("high", 0)
            model_load_signals.update({
                "cgroup_memory_psi_some_total_delta_us": psi_delta,
                "cgroup_memory_psi_some_fraction": (psi_delta / (phase_duration * 1e6)
                                                     if phase_duration > 0 else None),
                "cgroup_memory_high_events_delta": high_after - high_before,
                "cgroup_memory_scope": cgroup_memory_before["path"],
            })
        if model_load_signals:
            raw["phase_system_signals"]["model_load"] = model_load_signals
        model.eval()
        measure("initialize", torch.cuda.init)
        props = torch.cuda.get_device_properties(0)
        hardware.update(gpu_model=torch.cuda.get_device_name(0),
                        gpu_visible_count=torch.cuda.device_count(),
                        gpu_memory_bytes=props.total_memory)
        torch.cuda.reset_peak_memory_stats(0)

        def cuda_event_window(name, operation):
            if not instrument:
                def complete_without_event():
                    torch.cuda.synchronize(0)
                return operation, complete_without_event
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            def invoke():
                start_event.record()
                result = operation()
                end_event.record()
                return result

            def complete():
                torch.cuda.synchronize(0)
                raw["cuda_event_durations"].append({
                    "phase": name,
                    "device_execution_s": start_event.elapsed_time(end_event) / 1000.0,
                    "scope": "recorded CUDA stream event interval after completion sync",
                })
            return invoke, complete

        transfer_operation, transfer_complete = cuda_event_window(
            "host_to_device", lambda: model.to("cuda:0"),
        )
        model = measure(
            "host_to_device", transfer_operation,
            wait_for_completion=transfer_complete,
        )

        inputs = measure("input_prepare", lambda: tokenizer(args.prompt, return_tensors="pt"))
        raw["input_tokens"] = int(inputs["input_ids"].shape[-1])
        device_inputs = {name: tensor.to("cuda:0") for name, tensor in inputs.items()}

        def generate_one():
            with torch.inference_mode():
                return model.generate(**device_inputs, max_new_tokens=1, do_sample=False,
                                      use_cache=True, pad_token_id=tokenizer.eos_token_id)

        warmup_operation, warmup_complete = cuda_event_window("warmup", generate_one)
        measure("warmup", warmup_operation, wait_for_completion=warmup_complete)
        raw["lifecycle"]["model_ready_elapsed_s"] = time.perf_counter() - start
        request_start = time.perf_counter()
        raw["lifecycle"]["request_start_elapsed_s"] = request_start - start
        measured_inputs = measure(
            "input_prepare", lambda: tokenizer(args.prompt, return_tensors="pt"),
        )
        raw["input_tokens"] = int(measured_inputs["input_ids"].shape[-1])
        device_inputs = {name: tensor.to("cuda:0") for name, tensor in measured_inputs.items()}
        token_operation, token_complete = cuda_event_window("first_token", generate_one)
        output = measure("first_token", token_operation,
                         wait_for_completion=token_complete)
        raw["first_token_latency_s"] = time.perf_counter() - request_start
        raw["output_tokens"] = int(output.shape[-1] - measured_inputs["input_ids"].shape[-1])
        if instrument:
            raw["gpu_allocated_peak_bytes"] = int(torch.cuda.max_memory_allocated(0))
        if raw["output_tokens"] != 1:
            raise RuntimeError("model did not return exactly one generated token")
        raw["model_files"] = model_inventory(model_dir)
        record["status"] = "completed"
    except BaseException as exc:
        raw["error_type"] = type(exc).__name__
        record["status"] = "aborted" if isinstance(exc, KeyboardInterrupt) else "failed"
        print(f"Run {record['status']}: {type(exc).__name__}", flush=True)
        exit_code = 130 if isinstance(exc, KeyboardInterrupt) else 1
    finally:
        raw["phases"] = [sample.to_dict() for sample in profiler.samples]
        raw["dropped_samples"] = profiler.dropped_samples
        record["ended_at_utc"] = utc_now()
        record["resource_use"]["duration_seconds"] = time.perf_counter() - start
        if raw["gpu_allocated_peak_bytes"] is not None:
            record["resource_use"]["memory_peak_bytes"] = raw["gpu_allocated_peak_bytes"]
        if record["status"] == "completed":
            record["metrics"] = [
                {"name": sample.phase + "_wall_time", "value": sample.total_duration_s,
                 "unit": "s", "measurement_kind": "software_measurement", "sample_count": 1}
                for sample in profiler.samples if sample.success
            ] + [{"name": "cuda_event_" + event["phase"],
                 "value": event["device_execution_s"], "unit": "s",
                 "measurement_kind": "software_measurement", "sample_count": 1}
                for event in raw["cuda_event_durations"]] + [{"name": "first_token_latency", "value": raw["first_token_latency_s"],
                 "unit": "s", "measurement_kind": "software_measurement", "sample_count": 1}]
        write_json(run / "raw.json", raw)
        record["artifacts"].append({"path": "raw.json", "role": "raw_output",
                                    "sha256": sha256_file(run / "raw.json")})
        write_json(run / "manifest.json", record)
        validate_record(record, json.loads(SCHEMA.read_text(encoding="utf-8")), run)
    print(f"Manifest: {run / 'manifest.json'}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
