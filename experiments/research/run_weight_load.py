"""Single-trial, explicit-read safetensors checkpoint loading benchmark.

Uses a local authorized checkpoint. No model download, cache eviction, fault
injection, cloud provisioning, or forward pass. Run in a fresh process per
trial, outside production infrastructure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
    return subprocess.check_output(
        ["git", "-C", str(ROOT), *args], text=True,
    ).strip()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_weights(path, limit, *, chunk_bytes=None, delay_ms=0, telemetry=None):
    # A file growing after the initial stat must not bypass the size ceiling.
    telemetry = telemetry if telemetry is not None else {}
    telemetry.update(read_chunks=0, requested_delay_s=0.0, realized_delay_s=0.0)
    with path.open("rb") as stream:
        if chunk_bytes is None:
            data = stream.read(limit + 1)
            telemetry["read_chunks"] = 1
            if len(data) > limit:
                raise ValueError("checkpoint exceeds authorized byte limit")
            return data
        expected_size = path.stat().st_size
        contents = bytearray()
        while len(contents) < expected_size:
            requested = min(chunk_bytes, expected_size - len(contents))
            if delay_ms:
                sleep_start = time.perf_counter()
                time.sleep(delay_ms / 1000.0)
                telemetry["realized_delay_s"] += time.perf_counter() - sleep_start
                telemetry["requested_delay_s"] += delay_ms / 1000.0
            chunk = stream.read(requested)
            if not chunk:
                break
            contents.extend(chunk)
            telemetry["read_chunks"] += 1
        if stream.read(1):
            raise ValueError("checkpoint exceeds authorized byte limit")
        if len(contents) > limit:
            raise ValueError("checkpoint exceeds authorized byte limit")
        return bytes(contents)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Public model identifier")
    parser.add_argument("--model-revision", required=True, help="Exact public checkpoint revision")
    parser.add_argument("--expected-sha256", required=True,
                        help="SHA-256 of the authorized local checkpoint")
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    parser.add_argument("--cache-condition", choices=["unknown", "warm_intended", "cold_intended"],
                        default="unknown")
    parser.add_argument("--max-bytes", type=int, default=1024**3)
    parser.add_argument("--read-chunk-bytes", type=int, default=None,
                        help="Optional bounded chunking for application-level delay experiments")
    parser.add_argument("--application-read-delay-ms", type=float, default=0.0,
                        help="Sleep before each chunk read; software injection only, at most 25 ms")
    parser.add_argument("--budget-authorization", required=True,
                        help="Non-sensitive reference to explicit approved resource scope")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="Existing or new directory outside the source checkout")
    args = parser.parse_args(argv)
    expected = args.expected_sha256.lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        parser.error("expected-sha256 must be a 64-character hexadecimal digest")
    if not all(x.strip() for x in (args.model, args.model_revision, args.budget_authorization)):
        parser.error("model, revision and budget authorization must be nonempty")
    if args.max_bytes < 1 or not args.weights.is_file() or args.weights.stat().st_size > args.max_bytes:
        parser.error("local regular checkpoint required within max-bytes")
    if args.read_chunk_bytes is not None and not 4096 <= args.read_chunk_bytes <= 64 * 1024**2:
        parser.error("read-chunk-bytes must be between 4096 bytes and 64 MiB")
    if not 0 <= args.application_read_delay_ms <= 25:
        parser.error("application-read-delay-ms must be between 0 and 25 ms")
    if args.application_read_delay_ms and args.read_chunk_bytes is None:
        parser.error("a nonzero application read delay requires chunked reads")
    requested_total_delay = ((args.weights.stat().st_size + args.read_chunk_bytes - 1)
                             // args.read_chunk_bytes * args.application_read_delay_ms / 1000.0
                             if args.application_read_delay_ms and args.read_chunk_bytes else 0.0)
    if requested_total_delay > 25.0:
        parser.error("total requested application read delay must not exceed 25 seconds")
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
    hardware = {}
    software = {"python": platform.python_version(), "kernel": platform.release()}
    recorded_command = ["python", "experiments/research/run_weight_load.py",
                        "--weights", "<local-checkpoint>", "--model", args.model,
                        "--model-revision", args.model_revision, "--expected-sha256", expected,
                        "--device", args.device, "--cache-condition", args.cache_condition,
                        "--max-bytes", str(args.max_bytes), "--budget-authorization",
                        args.budget_authorization, "--output-root", "<artifact-directory>"]
    if args.read_chunk_bytes is not None:
        recorded_command.extend(["--read-chunk-bytes", str(args.read_chunk_bytes)])
    if args.application_read_delay_ms:
        recorded_command.extend(["--application-read-delay-ms", str(args.application_read_delay_ms)])
    record = {
        "schema_version": "1.0", "run_id": run_id,
        "status": "running",
        "experiment_type": "fault_injection" if args.application_read_delay_ms else "performance",
        "started_at_utc": started,
        "source": {"repository": "nshinde/datapath-doctor", "commit": commit, "dirty": False},
        "environment": {"os": platform.system(), "architecture": platform.machine(),
                        "hardware": hardware, "software": software},
        "workload": {
            "name": "explicit_read_safetensors_checkpoint",
            "command": recorded_command,
            "model": args.model, "model_provenance": args.model_revision,
            "parameters": {"device": args.device, "cache_condition": args.cache_condition,
                           "expected_sha256": expected, "max_bytes": args.max_bytes,
                           "read_chunk_bytes": args.read_chunk_bytes,
                           "application_read_delay_ms": args.application_read_delay_ms},
        },
        "fault_injection": {
            "enabled": bool(args.application_read_delay_ms),
            "kind": "application_level_read_delay" if args.application_read_delay_ms else None,
            "parameters": {"delay_ms_per_chunk": args.application_read_delay_ms,
                           "chunk_bytes": args.read_chunk_bytes,
                           "maximum_requested_delay_s": 25.0} if args.application_read_delay_ms else {},
            "authorization": "user explicitly authorized bounded fault experiments" if args.application_read_delay_ms else "not_applicable",
            "isolation": "sleep injection is confined to the benchmark process" if args.application_read_delay_ms else "caller_authorized",
            "rollback": "process exits; no system settings changed" if args.application_read_delay_ms else "not_applicable"},
        "artifacts": [],
        "resource_use": {"budget_authorization": args.budget_authorization,
                         "duration_seconds": None, "cpu_hours": None,
                         "gpu_hours": None, "memory_peak_bytes": None},
        "limitations": [
            "Single checkpoint shard, not full model initialization or inference.",
            "Explicit read into memory; not a representative mmap or streaming loader.",
            "Cache condition is caller intent, not independently verified.",
            "Host timings include Python/framework overhead; no CUDA-event timing.",
            "Checkpoint and output paths redacted from command; content hash identifies input.",
            "No paid-resource usage or energy metering; resource ceiling is input bytes only.",
            "Checkpoint digest checked before deserialization; hashing excluded from phase timings.",
            "Application-level delay is synthetic software sleep before chunk reads, not a network or remote-storage measurement.",
        ],
    }
    write_json(run / "manifest.json", record)
    raw = {"checkpoint_sha256": None, "checkpoint_bytes": None, "tensor_count": None,
           "tensor_bytes": None, "gpu_allocated_peak_bytes": None, "error_type": None,
           "application_read_delay": None}
    exit_code = 0
    try:
        import os
        import psutil
        import safetensors
        import torch
        from safetensors.torch import load

        hardware.update(cpu_logical_count=os.cpu_count(), memory_bytes=psutil.virtual_memory().total)
        software.update(torch=torch.__version__, safetensors=safetensors.__version__,
                        cuda_runtime=torch.version.cuda)
        if args.device == "cuda:0":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")

        read_telemetry = {}
        data = profiler.measure(
            "storage_read",
            lambda: read_weights(args.weights, args.max_bytes,
                                 chunk_bytes=args.read_chunk_bytes,
                                 delay_ms=args.application_read_delay_ms,
                                 telemetry=read_telemetry),
        )
        raw["application_read_delay"] = read_telemetry
        raw["checkpoint_bytes"] = len(data)
        raw["checkpoint_sha256"] = hashlib.sha256(data).hexdigest()
        if raw["checkpoint_sha256"] != expected:
            raise ValueError("checkpoint checksum mismatch")
        weights = profiler.measure("deserialize", lambda: load(data), payload_bytes=len(data))
        raw["tensor_count"] = len(weights)
        raw["tensor_bytes"] = sum(t.numel() * t.element_size() for t in weights.values())
        if args.device == "cuda:0":
            # Device setup is distinct from transfer. The explicit sync drains
            # earlier work outside the timed transfer. Blocking copies are used.
            profiler.measure("initialize", torch.cuda.init)
            hardware.update(gpu_model=torch.cuda.get_device_name(0),
                            gpu_visible_count=torch.cuda.device_count(),
                            gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
            torch.cuda.synchronize(0)
            torch.cuda.reset_peak_memory_stats(0)
            gpu_weights = profiler.measure(
                "host_to_device",
                lambda: {name: tensor.to("cuda:0", non_blocking=False)
                         for name, tensor in weights.items()},
                payload_bytes=raw["tensor_bytes"],
                wait_for_completion=lambda: torch.cuda.synchronize(0),
            )
            raw["gpu_allocated_peak_bytes"] = torch.cuda.max_memory_allocated(0)
            assert len(gpu_weights) == len(weights)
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
        if record["status"] == "completed":
            record["metrics"] = [
                {"name": sample.phase + "_wall_time", "value": sample.total_duration_s,
                 "unit": "s", "measurement_kind": "software_measurement", "sample_count": 1}
                for sample in profiler.samples if sample.success
            ]
        write_json(run / "raw.json", raw)
        record["artifacts"].append({"path": "raw.json", "role": "raw_output",
                                    "sha256": sha256_file(run / "raw.json")})
        write_json(run / "manifest.json", record)
        validate_record(record, json.loads(SCHEMA.read_text(encoding="utf-8")), run)
    print(f"Manifest: {run / 'manifest.json'}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
