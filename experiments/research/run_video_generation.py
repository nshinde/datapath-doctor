"""Run one pinned local text-to-video generation with phase evidence."""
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
    result = []
    for path in sorted(model_dir.rglob("*")):
        if not path.is_file() or ".cache" in path.relative_to(model_dir).parts:
            continue
        result.append({"path": path.relative_to(model_dir).as_posix(),
                       "size_bytes": path.stat().st_size,
                       "sha256": sha256_file(path)})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--device", choices=["cuda:0"], default="cuda:0")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--frames", type=int, default=49)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default="A paper boat drifting slowly across a sunlit pond.")
    parser.add_argument("--budget-authorization", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    model_dir = args.model_dir.resolve()
    if not model_dir.is_dir() or not (model_dir / "model_index.json").is_file():
        parser.error("model-dir must contain a local Diffusers model_index.json")
    if not 1 <= args.steps <= 50:
        parser.error("steps must be between 1 and 50")
    if not 13 <= args.frames <= 49 or (args.frames - 1) % 4:
        parser.error("frames must be 13, 17, ..., 49")
    if not args.prompt.strip() or len(args.prompt) > 4096:
        parser.error("prompt must contain 1–4096 non-whitespace characters")
    if not args.model_revision.strip() or not args.budget_authorization.strip():
        parser.error("model revision and budget authorization must be nonempty")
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
            "name": "public_video_generation",
            "command": ["python", "experiments/research/run_video_generation.py",
                        "--model-dir", "<local-model-directory>", "--model", args.model,
                        "--model-revision", args.model_revision, "--device", args.device,
                        "--steps", str(args.steps), "--frames", str(args.frames),
                        "--seed", str(args.seed), "--prompt", "<prompt-redacted>",
                        "--budget-authorization", args.budget_authorization,
                        "--output-root", "<artifact-directory>"],
            "model": args.model, "model_provenance": args.model_revision,
            "parameters": {"device": args.device, "dtype": "float16",
                           "steps": args.steps, "frames": args.frames, "seed": args.seed,
                           "prompt_sha256": hashlib.sha256(args.prompt.encode()).hexdigest(),
                           "prompt_characters": len(args.prompt), "cache_condition": "unknown"},
        },
        "fault_injection": {"enabled": False, "kind": None, "parameters": {},
                            "authorization": "not_applicable", "isolation": "caller_authorized",
                            "rollback": "not_applicable"},
        "artifacts": [],
        "resource_use": {"budget_authorization": args.budget_authorization,
                         "duration_seconds": None, "cpu_hours": None,
                         "gpu_hours": None, "memory_peak_bytes": None},
        "limitations": [
            "One text-to-video generation, not a repeated performance cohort or serving workload.",
            "Diffusers pipeline load and GPU transfer are separate software intervals.",
            "Generation includes all requested diffusion steps and a completion synchronization.",
            "Cache state is unknown and no cache or fault condition was changed.",
            "Wall-clock phases are not physical storage/GPU counters or causal diagnoses.",
        ],
    }
    write_json(run / "manifest.json", record)
    raw = {"error_type": None, "phases": [], "model_files": [],
           "frame_count": None, "video_bytes": None, "video_sha256": None,
           "gpu_allocated_peak_bytes": None, "cuda_event_durations": [],
           "lifecycle": {"model_ready_elapsed_s": None,
                         "generation_start_elapsed_s": None}}
    exit_code = 0
    try:
        import torch
        import diffusers
        from diffusers import CogVideoXPipeline
        from diffusers.utils import export_to_video

        software.update(torch=torch.__version__, cuda_runtime=torch.version.cuda,
                        diffusers=diffusers.__version__)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        dtype = torch.float16
        pipe = profiler.measure(
            "model_load",
            lambda: CogVideoXPipeline.from_pretrained(
                model_dir, torch_dtype=dtype, local_files_only=True,
            ),
        )
        profiler.measure("initialize", torch.cuda.init)
        props = torch.cuda.get_device_properties(0)
        hardware.update(gpu_model=torch.cuda.get_device_name(0),
                        gpu_visible_count=torch.cuda.device_count(),
                        gpu_memory_bytes=props.total_memory)
        try:
            software["nvidia_driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True, stderr=subprocess.DEVNULL,
            ).strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError, IndexError):
            software["nvidia_driver"] = "unavailable"
        torch.cuda.reset_peak_memory_stats(0)

        def cuda_event_window(name, operation):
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
            "host_to_device", lambda: pipe.to("cuda:0"),
        )
        pipe = profiler.measure(
            "host_to_device", transfer_operation,
            wait_for_completion=transfer_complete,
        )
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()
        raw["lifecycle"]["model_ready_elapsed_s"] = time.perf_counter() - start
        generator = torch.Generator(device="cuda").manual_seed(args.seed)
        with torch.inference_mode():
            generation_operation, generation_complete = cuda_event_window(
                "video_generation",
                lambda: pipe(prompt=args.prompt, num_videos_per_prompt=1,
                             num_inference_steps=args.steps, num_frames=args.frames,
                             guidance_scale=6, generator=generator),
            )
            raw["lifecycle"]["generation_start_elapsed_s"] = time.perf_counter() - start
            result = profiler.measure(
                "video_generation",
                generation_operation,
                wait_for_completion=generation_complete,
            )
        frames = result.frames[0]
        if len(frames) != args.frames:
            raise RuntimeError("generated frame count does not match request")
        raw["frame_count"] = len(frames)
        raw["gpu_allocated_peak_bytes"] = int(torch.cuda.max_memory_allocated(0))
        video_path = run / "generated.mp4"
        profiler.measure("artifact_encode", lambda: export_to_video(frames, str(video_path), fps=8))
        raw["video_bytes"] = video_path.stat().st_size
        raw["video_sha256"] = sha256_file(video_path)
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
                for event in raw["cuda_event_durations"]]
        write_json(run / "raw.json", raw)
        record["artifacts"].append({"path": "raw.json", "role": "raw_output",
                                    "sha256": sha256_file(run / "raw.json")})
        if (run / "generated.mp4").is_file():
            record["artifacts"].append({"path": "generated.mp4", "role": "other",
                                        "sha256": sha256_file(run / "generated.mp4")})
        write_json(run / "manifest.json", record)
        validate_record(record, json.loads(SCHEMA.read_text(encoding="utf-8")), run)
    print(f"Manifest: {run / 'manifest.json'}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
