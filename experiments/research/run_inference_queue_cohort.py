"""Measure application queueing for a bounded two-client Qwen inference worker.

The worker owns one model and one FIFO queue. Baseline and recovery send two
requests 300 ms apart; burst sends both from a barrier. This is an explicit
application-level queue experiment, not a vLLM or production scheduler test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import queue
import random
import statistics
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from datapath_doctor.experiment_evidence import sha256_file, validate_record

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = Path(__file__).with_name("experiment-record.schema.json")
CONDITIONS = ("baseline", "burst", "recovery")
SPACED_ARRIVAL_S = 0.300
MAX_REPETITIONS = 10


def balanced_order(repetitions: int, seed: int):
    rng = random.Random(seed)
    result = []
    for block in range(1, repetitions + 1):
        order = list(CONDITIONS)
        rng.shuffle(order)
        result.extend((block, condition) for condition in order)
    return result


def distribution(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None}
    med = statistics.median(values)
    return {"count": len(values), "median": med,
            "mad": statistics.median(abs(v - med) for v in values),
            "min": min(values), "max": max(values)}


def outstanding_requests_ahead(records):
    """Count prior accepted requests not completed at each enqueue timestamp."""
    ordered = sorted(records, key=lambda item: item["enqueued_ns"])
    return [sum(previous["completed_ns"] > item["enqueued_ns"] for previous in ordered[:index])
            for index, item in enumerate(ordered)]


def prompt_fingerprint(prompt: str):
    return {"prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt_characters": len(prompt)}


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def write_json(path: Path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def serve_trial(torch, model, tokenizer, inputs, condition, block, trial_id):
    requests = queue.Queue(maxsize=2)
    responses = {}
    client_errors = []
    ready = threading.Barrier(3)

    def client(request_id, delay):
        try:
            ready.wait(timeout=5)
            if delay:
                time.sleep(delay)
            item = {"request_id": request_id, "enqueued_ns": time.perf_counter_ns(),
                    "done": threading.Event()}
            requests.put(item, timeout=5)
            item["done"].wait(timeout=20)
            if "error" in item:
                raise RuntimeError(item["error"])
            responses[request_id] = item
        except BaseException as exc:
            client_errors.append(f"{request_id}:{type(exc).__name__}:{exc}")

    delayed = SPACED_ARRIVAL_S if condition in ("baseline", "recovery") else 0.0
    clients = [threading.Thread(target=client, args=(f"{trial_id}-r{i}", delayed if i else 0.0),
                                daemon=True) for i in range(2)]
    for thread in clients:
        thread.start()

    records = []
    worker_errors = []

    def worker():
        for _ in range(2):
            item = requests.get()
            dequeued_ns = time.perf_counter_ns()
            event_start = torch.cuda.Event(enable_timing=True)
            event_end = torch.cuda.Event(enable_timing=True)
            try:
                with torch.inference_mode():
                    event_start.record()
                    output = model.generate(**inputs, max_new_tokens=1, do_sample=False,
                                            use_cache=True, pad_token_id=tokenizer.eos_token_id)
                    event_end.record()
                    torch.cuda.synchronize(0)
                completed_ns = time.perf_counter_ns()
                item.update(dequeued_ns=dequeued_ns, completed_ns=completed_ns,
                            device_execution_s=event_start.elapsed_time(event_end) / 1000.0,
                            output_tokens=int(output.shape[-1] - inputs["input_ids"].shape[-1]))
                records.append(item)
            except BaseException as exc:
                item["error"] = f"{type(exc).__name__}: {exc}"
                worker_errors.append(f"{type(exc).__name__}:{exc}")
            finally:
                requests.task_done()
                item["done"].set()

    server = threading.Thread(target=worker, daemon=True)
    server.start()
    ready.wait(timeout=5)

    for thread in clients:
        thread.join(timeout=2)
    server.join(timeout=20)
    if client_errors or worker_errors or len(records) != 2 or server.is_alive():
        raise RuntimeError(f"queue trial incomplete: records={len(records)}, clients={client_errors}, worker={worker_errors}")
    records.sort(key=lambda value: value["enqueued_ns"])
    result = []
    for item, ahead in zip(records, outstanding_requests_ahead(records)):
        result.append({
            "request_id": item["request_id"],
            "outstanding_requests_ahead_at_enqueue": ahead,
            "queue_wait_s": (item["dequeued_ns"] - item["enqueued_ns"]) / 1e9,
            "end_to_end_latency_s": (item["completed_ns"] - item["enqueued_ns"]) / 1e9,
            "service_wall_s": (item["completed_ns"] - item["dequeued_ns"]) / 1e9,
            "cuda_event_execution_s": item["device_execution_s"],
            "output_tokens": item["output_tokens"],
        })
    return {"block": block, "condition": condition, "requests": result,
            "outstanding_requests_ahead_peak": max(r["outstanding_requests_ahead_at_enqueue"] for r in result),
            "spaced_arrival_s": delayed}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=9721)
    parser.add_argument("--prompt", default="A GPU inference request is ready when")
    parser.add_argument("--budget-authorization", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    model_dir = args.model_dir.resolve()
    output_root = args.output_root.resolve()
    if not (model_dir / "config.json").is_file():
        parser.error("model-dir must contain the pinned local model configuration")
    if not 1 <= args.repetitions <= MAX_REPETITIONS or not args.budget_authorization.strip():
        parser.error("repetitions must be 1–10 and authorization must be nonempty")
    if output_root == ROOT or ROOT in output_root.parents:
        parser.error("output-root must be outside the source checkout")
    if git("status", "--porcelain"):
        parser.error("commit source changes before running the cohort")

    cohort_id = uuid.uuid4().hex
    run = output_root / cohort_id
    run.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    record = {
        "schema_version": "1.0", "run_id": cohort_id, "status": "running",
        "experiment_type": "fault_injection", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {"repository": "nshinde/datapath-doctor", "commit": git("rev-parse", "HEAD"), "dirty": False},
        "environment": {"os": platform.system(), "architecture": platform.machine(),
                        "hardware": {"cpu_logical_count": os.cpu_count()},
                        "software": {"python": platform.python_version()}},
        "workload": {"name": "qwen_two_client_single_worker_queue", "model": args.model,
                     "model_provenance": args.model_revision,
                     "command": ["python", "experiments/research/run_inference_queue_cohort.py",
                                 "--model-dir", "<local-model-directory>", "--model", args.model,
                                 "--model-revision", args.model_revision, "--repetitions", str(args.repetitions),
                                 "--seed", str(args.seed), "--budget-authorization", args.budget_authorization,
                                 "--output-root", "<artifact-directory>"],
                     "parameters": {"conditions": list(CONDITIONS), "clients": 2, "workers": 1,
                                    "queue": "FIFO, capacity 2", "spaced_arrival_s": SPACED_ARRIVAL_S,
                                    **prompt_fingerprint(args.prompt),
                                    "randomization": "seeded condition permutation within blocks"}},
        "fault_injection": {"enabled": True, "kind": "two-client simultaneous application request burst",
                            "parameters": {"clients": 2, "workers": 1, "queue_capacity": 2},
                            "authorization": "user explicitly authorized bounded fault experiments",
                            "isolation": "one pinned local Qwen model in one process and one GPU worker; two client threads maximum",
                            "rollback": "trial clients and worker exit; no host, cgroup, CUDA or system settings changed"},
        "artifacts": [],
        "resource_use": {"budget_authorization": args.budget_authorization, "duration_seconds": None,
                         "cpu_hours": None, "gpu_hours": None, "memory_peak_bytes": None},
        "limitations": [
            "Application-level FIFO queue with one GPU worker; does not represent vLLM, Triton or a production scheduler.",
            "The burst condition changes client arrival timing only; it does not inject storage, CPU or memory pressure.",
            "CUDA events measure a stream interval and are reported separately from queue wait and host completion latency.",
            "Two clients and one-token greedy requests do not characterize throughput or long-session behavior.",
        ],
    }
    write_json(run / "manifest.json", record)
    raw = {"error_type": None, "trials": [], "dropped_trials": []}
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        record["environment"]["hardware"].update(gpu_model=torch.cuda.get_device_name(0),
                                                     gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
        record["environment"]["software"].update(torch=torch.__version__, cuda_runtime=torch.version.cuda,
                                                    transformers=transformers.__version__)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                                                      torch_dtype=torch.float16, trust_remote_code=False)
        model.eval().to("cuda:0")
        inputs = {key: value.to("cuda:0") for key, value in tokenizer(args.prompt, return_tensors="pt").items()}
        with torch.inference_mode():
            model.generate(**inputs, max_new_tokens=1, do_sample=False, use_cache=True,
                           pad_token_id=tokenizer.eos_token_id)
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
        for index, (block, condition) in enumerate(balanced_order(args.repetitions, args.seed), 1):
            trial = serve_trial(torch, model, tokenizer, inputs, condition, block, f"t{index:02d}")
            trial["trial"] = index
            raw["trials"].append(trial)
            write_json(run / f"trial-{index:02d}.json", trial)
        record["status"] = "completed"
        record["resource_use"]["memory_peak_bytes"] = int(torch.cuda.max_memory_allocated(0))
        distributions = {}
        for condition in CONDITIONS:
            selected = [t for t in raw["trials"] if t["condition"] == condition]
            distributions[condition] = {
                metric: distribution(r[metric] for t in selected for r in t["requests"])
                for metric in ("queue_wait_s", "end_to_end_latency_s", "service_wall_s", "cuda_event_execution_s")
            }
        raw["condition_distributions"] = distributions
    except BaseException as exc:
        raw["error_type"] = type(exc).__name__
        raw["error"] = str(exc)
        record["status"] = "failed"
    finally:
        record["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        record["resource_use"]["duration_seconds"] = time.perf_counter() - started
        write_json(run / "raw.json", raw)
        record["artifacts"].append({"path": "raw.json", "role": "raw_output", "sha256": sha256_file(run / "raw.json")})
        for path in sorted(run.glob("trial-*.json")):
            record["artifacts"].append({"path": path.name, "role": "other", "sha256": sha256_file(path)})
        write_json(run / "manifest.json", record)
        validate_record(record, json.loads(SCHEMA.read_text(encoding="utf-8")), run)
    print(f"Manifest: {run / 'manifest.json'}", flush=True)
    return 0 if record["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
