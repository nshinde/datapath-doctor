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


def read_weights(path, limit):
    # A file growing after the initial stat must not bypass the size ceiling.
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("checkpoint exceeds authorized byte limit")
    return data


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
    record = {
        "schema_version": "1.0", "run_id": run_id,
        "status": "running", "experiment_type": "baseline",
        "started_at_utc": started,
        "source": {"repository": "nshinde/datapath-doctor", "commit": commit, "dirty": False},
        "environment": {"os": platform.system(), "architecture": platform.machine(),
                        "hardware": hardware, "software": software},
        "workload": {
            "name": "explicit_read_safetensors_checkpoint",
            "command": ["python", "experiments/research/run_weight_load.py",
                        "--weights", "<local-checkpoint>", "--model", args.model,
                        "--model-revision", args.model_revision, "--expected-sha256", expected,
                        "--device", args.device, "--cache-condition", args.cache_condition,
                        "--max-bytes", str(args.max_bytes), "--budget-authorization",
                        args.budget_authorization, "--output-root", "<artifact-directory>"],
            "model": args.model, "model_provenance": args.model_revision,
            "parameters": {"device": args.device, "cache_condition": args.cache_condition,
                           "expected_sha256": expected, "max_bytes": args.max_bytes},
        },
        "fault_injection": {"enabled": False, "kind": None, "parameters": {},
                            "authorization": "not_applicable", "isolation": "caller_authorized",
                            "rollback": "not_applicable"},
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
        ],
    }
    write_json(run / "manifest.json", record)
    raw = {"checkpoint_sha256": None, "checkpoint_bytes": None, "tensor_count": None,
           "tensor_bytes": None, "gpu_allocated_peak_bytes": None, "error_type": None}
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
            hardware.update(gpu_model=torch.cuda.get_device_name(0),
                            gpu_visible_count=torch.cuda.device_count(),
                            gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory)

        data = profiler.measure("storage_read", lambda: read_weights(args.weights, args.max_bytes))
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
