"""Measure bounded pageable/pinned H2D copies and a host-side delay control."""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import statistics
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from datapath_doctor.experiment_evidence import sha256_file, validate_record

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = Path(__file__).with_name("experiment-record.schema.json")
CONDITIONS = ("pageable", "pinned", "pinned_delay", "pinned_recovery")
DELAY_MS = 25
MAX_SIZE_BYTES = 128 * 1024**2
MAX_TRIAL_SECONDS = 30


def balanced_order(repetitions, seed):
    rng = random.Random(seed)
    result = []
    for block in range(1, repetitions + 1):
        conditions = list(CONDITIONS)
        rng.shuffle(conditions)
        result.extend((block, condition) for condition in conditions)
    return result


def distribution(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None}
    med = statistics.median(values)
    return {"count": len(values), "median": med,
            "mad": statistics.median(abs(value - med) for value in values),
            "min": min(values), "max": max(values)}


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _raise_trial_timeout(signum, frame):
    raise TimeoutError(f"trial exceeded {MAX_TRIAL_SECONDS}-second cap")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size-bytes", type=int, default=64 * 1024**2)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=8237)
    parser.add_argument("--budget-authorization", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 4 * 1024**2 <= args.size_bytes <= MAX_SIZE_BYTES:
        parser.error("size-bytes must be between 4 MiB and 128 MiB")
    if not 1 <= args.repetitions <= 10 or not args.budget_authorization.strip():
        parser.error("repetitions must be 1–10 and authorization must be nonempty")
    output_root = args.output_root.resolve()
    if output_root == ROOT or ROOT in output_root.parents:
        parser.error("output root must be outside the source checkout")
    if git("status", "--porcelain"):
        parser.error("commit or stash source changes before running the cohort")
    cohort_id = uuid.uuid4().hex
    run = output_root / cohort_id
    run.mkdir(parents=True, exist_ok=False)
    start_utc = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    record = {
        "schema_version": "1.0", "run_id": cohort_id, "status": "running",
        "experiment_type": "fault_injection", "started_at_utc": start_utc,
        "source": {"repository": "nshinde/datapath-doctor", "commit": git("rev-parse", "HEAD"),
                   "dirty": False},
        "environment": {"os": "Linux", "architecture": os.uname().machine,
                        "hardware": {"cpu_logical_count": os.cpu_count()},
                        "software": {"python": os.sys.version.split()[0]}},
        "workload": {"name": "pageable_pinned_h2d_and_host_delay_control",
                     "command": ["python", "experiments/research/run_h2d_transfer_cohort.py",
                                 "--size-bytes", str(args.size_bytes), "--repetitions", str(args.repetitions),
                                 "--seed", str(args.seed), "--budget-authorization", args.budget_authorization,
                                 "--output-root", "<artifact-directory>"],
                     "parameters": {"size_bytes": args.size_bytes, "delay_ms": DELAY_MS,
                                    "conditions": list(CONDITIONS),
                                    "randomization": "seeded permutation within balanced blocks"}},
        "fault_injection": {"enabled": True, "kind": "25ms host-side delay before pinned H2D copy",
                            "parameters": {"maximum_delay_ms": DELAY_MS,
                                           "scope": "benchmark process only", "copy_streams": 1},
                            "authorization": "user explicitly authorized bounded fault experiments",
                            "isolation": "one benchmark process, at most 128 MiB host tensor and one transfer stream",
                            "rollback": "process exits; no host or GPU settings changed"},
        "artifacts": [],
        "resource_use": {"budget_authorization": args.budget_authorization,
                         "duration_seconds": None, "cpu_hours": None,
                         "gpu_hours": None, "memory_peak_bytes": None},
        "limitations": [
            "The injected delay is host-side software sleep before copy submission, not a slower PCIe or GPU transfer.",
            "The cohort compares host buffer pinning; it is not a serving workload.",
            "CUDA events cover the recorded stream interval and do not prove physical link throughput independently.",
        ],
    }
    write_json(run / "manifest.json", record)
    raw = {"error_type": None, "trials": [], "dropped_trials": []}
    try:
        import torch

        signal.signal(signal.SIGALRM, _raise_trial_timeout)

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        record["environment"]["hardware"].update(
            gpu_model=torch.cuda.get_device_name(0),
            gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
        )
        record["environment"]["software"].update(
            torch=torch.__version__, cuda_runtime=torch.version.cuda,
        )
        order = balanced_order(args.repetitions, args.seed)
        # Warm CUDA context and stream once; exclude this setup from trials.
        warm = torch.empty(1024**2, dtype=torch.uint8, pin_memory=True)
        warm.fill_(0x5A)
        warm.to("cuda:0", non_blocking=True)
        torch.cuda.synchronize(0)
        del warm
        for index, (block, condition) in enumerate(order, 1):
            pinned = condition != "pageable"
            delay = DELAY_MS if condition == "pinned_delay" else 0
            trial = {"trial": index, "block": block, "condition": condition,
                     "pinned": pinned, "requested_host_delay_ms": delay}
            trial_start = time.perf_counter()
            try:
                signal.alarm(MAX_TRIAL_SECONDS)
                host = torch.full((args.size_bytes,), 0x5A, dtype=torch.uint8,
                                  device="cpu", pin_memory=pinned)
                device = torch.empty((args.size_bytes,), dtype=torch.uint8, device="cuda:0")
                torch.cuda.synchronize(0)
                if delay:
                    delay_start = time.perf_counter()
                    time.sleep(delay / 1000.0)
                    trial["realized_host_delay_s"] = time.perf_counter() - delay_start
                else:
                    trial["realized_host_delay_s"] = 0.0
                begin = time.perf_counter()
                event_start = torch.cuda.Event(enable_timing=True)
                event_end = torch.cuda.Event(enable_timing=True)
                event_start.record()
                device.copy_(host, non_blocking=pinned)
                submit_end = time.perf_counter()
                event_end.record()
                wait_start = time.perf_counter()
                torch.cuda.synchronize(0)
                completion_end = time.perf_counter()
                trial.update(
                    host_submit_s=submit_end - begin,
                    host_completion_wait_s=completion_end - wait_start,
                    cuda_event_interval_s=event_start.elapsed_time(event_end) / 1000.0,
                    bytes_copied=args.size_bytes,
                    copy_verified=(int(device[0].item()) == 0x5A and
                                   int(device[-1].item()) == 0x5A),
                    gpu_allocated_peak_bytes=int(torch.cuda.max_memory_allocated(0)),
                    elapsed_s=time.perf_counter() - trial_start,
                )
                del host, device
                torch.cuda.reset_peak_memory_stats(0)
                raw["trials"].append(trial)
                write_json(run / f"trial-{index:02d}.json", trial)
            except BaseException as exc:
                signal.alarm(0)
                trial.update(status="failed", error_type=type(exc).__name__,
                             elapsed_s=time.perf_counter() - trial_start)
                raw["dropped_trials"].append(trial)
                write_json(run / f"trial-{index:02d}-failed.json", trial)
                raise
            finally:
                signal.alarm(0)
        record["status"] = "completed"
        summaries = {}
        for condition in CONDITIONS:
            selected = [trial for trial in raw["trials"] if trial["condition"] == condition]
            summaries[condition] = {
                metric: distribution(trial.get(metric) for trial in selected)
                for metric in ("host_submit_s", "host_completion_wait_s", "cuda_event_interval_s",
                               "realized_host_delay_s", "gpu_allocated_peak_bytes")
            }
        raw["condition_distributions"] = summaries
        record["metrics"] = [
            {"name": f"{condition}_{metric}", "value": summary["median"],
             "unit": "s" if metric.endswith("_s") else "bytes",
             "measurement_kind": "software_measurement", "sample_count": summary["count"]}
            for condition, metrics in summaries.items()
            for metric, summary in metrics.items() if summary["median"] is not None
        ]
    except BaseException as exc:
        raw["error_type"] = type(exc).__name__
        record["status"] = "failed"
    finally:
        record["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        record["resource_use"]["duration_seconds"] = time.perf_counter() - start
        write_json(run / "raw.json", raw)
        record["artifacts"].append({"path": "raw.json", "role": "raw_output",
                                    "sha256": sha256_file(run / "raw.json")})
        for path in sorted(run.glob("trial-*.json")):
            record["artifacts"].append({"path": path.name, "role": "other",
                                        "sha256": sha256_file(path)})
        write_json(run / "manifest.json", record)
        validate_record(record, json.loads(SCHEMA.read_text(encoding="utf-8")), run)
    print(f"Manifest: {run / 'manifest.json'}", flush=True)
    return 0 if record["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
