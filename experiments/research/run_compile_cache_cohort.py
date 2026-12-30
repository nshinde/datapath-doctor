"""Measure cold and warm torch.compile cache behavior on a pinned local model."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from datapath_doctor.experiment_evidence import sha256_file, validate_record

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / "experiments/research/experiment-record.schema.json"
MODEL_ID = "Qwen/Qwen2.5-0.5B"
MODEL_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def cache_snapshot(path: Path):
    if not path.is_dir():
        return {"file_count": 0, "bytes": 0, "tree_sha256": hashlib.sha256(b"").hexdigest(),
                "files": {}}
    files = {}
    for child in sorted(path.rglob("*")):
        if child.is_file():
            files[str(child.relative_to(path))] = sha256_file(child)
    total = sum((path / name).stat().st_size for name in files)
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"file_count": len(files), "bytes": total, "tree_sha256": digest, "files": files}


def internal_trial(args):
    run_dir = args.run_dir.resolve()
    cache_dir = args.cache_dir.resolve() if args.cache_dir else None
    env_before = {key: os.environ.get(key) for key in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")}
    if args.condition in {"cold", "warm"}:
        if cache_dir is None:
            raise ValueError("compiled trial requires a cache directory")
        if args.condition == "cold" and cache_dir.exists():
            raise ValueError("cold cache directory must not exist")
        if args.condition == "warm" and not cache_dir.is_dir():
            raise ValueError("warm trial requires the preceding cold cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir / "inductor")
        os.environ["TRITON_CACHE_DIR"] = str(cache_dir / "triton")
    else:
        os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
        os.environ.pop("TRITON_CACHE_DIR", None)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.perf_counter()
    raw = {
        "run_id": args.run_id, "block": args.block, "condition": args.condition,
        "model": args.model, "model_revision": args.model_revision,
        "torch_version": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "env_cache_before": env_before, "cache_dir": str(cache_dir) if cache_dir else None,
        "cache_before": cache_snapshot(cache_dir) if cache_dir else None,
        "status": "running", "phases_s": {}, "cuda_event_execution_s": None,
        "error": None,
    }
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch.manual_seed(0)
        torch.set_grad_enabled(False)
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        load_started = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, local_files_only=True, torch_dtype=torch.float16,
            trust_remote_code=False,
        ).eval()
        raw["phases_s"]["model_load"] = time.perf_counter() - load_started
        raw["python_version"] = sys.version.split()[0]
        transfer_start = time.perf_counter()
        model = model.to("cuda:0")
        torch.cuda.synchronize(0)
        raw["phases_s"]["host_to_device"] = time.perf_counter() - transfer_start
        inputs = tokenizer("Datapath diagnostics begin with", return_tensors="pt")
        input_ids = inputs["input_ids"].to("cuda:0")
        attention_mask = inputs["attention_mask"].to("cuda:0")

        if args.condition == "baseline":
            callable_model = model
            warmup_start = time.perf_counter()
            callable_model(input_ids=input_ids, attention_mask=attention_mask,
                           use_cache=False)
            torch.cuda.synchronize(0)
            raw["phases_s"]["warmup_forward"] = time.perf_counter() - warmup_start
            raw["phases_s"]["compile_or_cache_first_call"] = None
        else:
            torch._dynamo.reset()
            callable_model = torch.compile(model, mode="default", fullgraph=False)
            first_start = time.perf_counter()
            callable_model(input_ids=input_ids, attention_mask=attention_mask,
                           use_cache=False)
            torch.cuda.synchronize(0)
            raw["phases_s"]["compile_or_cache_first_call"] = time.perf_counter() - first_start

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        measured_start = time.perf_counter()
        start_event.record()
        output = callable_model(input_ids=input_ids, attention_mask=attention_mask,
                                use_cache=False)
        end_event.record()
        torch.cuda.synchronize(0)
        raw["phases_s"]["steady_forward_host"] = time.perf_counter() - measured_start
        raw["cuda_event_execution_s"] = start_event.elapsed_time(end_event) / 1000.0
        raw["next_token_id"] = int(output.logits[:, -1, :].argmax(dim=-1)[0].item())
        raw["gpu_memory_allocated_bytes"] = int(torch.cuda.memory_allocated(0))
        raw["gpu_memory_peak_bytes"] = int(torch.cuda.max_memory_allocated(0))
        raw["dynamo_counters"] = {
            str(group): {str(name): int(value) for name, value in values.items()}
            for group, values in torch._dynamo.utils.counters.items()
        }
        raw["status"] = "completed"
    except BaseException as exc:
        raw["status"] = "failed"
        raw["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        raw["cache_after"] = cache_snapshot(cache_dir) if cache_dir else None
        if raw["cache_before"] and raw["cache_after"]:
            before = raw["cache_before"]["files"]
            after = raw["cache_after"]["files"]
            raw["cache_reused_files"] = sum(after.get(name) == digest
                                             for name, digest in before.items())
            raw["cache_new_files"] = sorted(set(after) - set(before))
        raw["duration_s"] = time.perf_counter() - started
        write_json(run_dir / "raw.json", raw)
    return 0 if raw["status"] == "completed" else 1


def balanced_order(repetitions, seed):
    rng = random.Random(seed)
    order = []
    for block in range(1, repetitions + 1):
        baseline_position = rng.randrange(3)
        sequence = ["cold", "warm"]
        sequence.insert(baseline_position, "baseline")
        order.extend((block, condition) for condition in sequence)
    return order


def run_trial(condition, block, cohort, model_dir, model_python, cache_base,
              authorization, model=MODEL_ID, model_revision=MODEL_REVISION):
    run_id = uuid.uuid4().hex
    run = cohort / f"{block:02d}-{condition}-{run_id}"
    run.mkdir(parents=True, exist_ok=False)
    cache_dir = cache_base / f"block-{block:02d}" if condition in {"cold", "warm"} else None
    command = [str(model_python), str(Path(__file__).resolve()), "--internal-trial",
               "--condition", condition, "--block", str(block), "--run-id", run_id,
               "--run-dir", str(run), "--model-dir", str(model_dir),
               "--budget-authorization", authorization,
               "--model", model, "--model-revision", model_revision]
    if cache_dir:
        command.extend(["--cache-dir", str(cache_dir)])
    env = dict(os.environ)
    env.pop("TORCHINDUCTOR_CACHE_DIR", None)
    env.pop("TRITON_CACHE_DIR", None)
    started_utc = utc_now()
    start = time.perf_counter()
    try:
        proc = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                              text=True, timeout=900)
    except subprocess.TimeoutExpired as exc:
        def decode(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else (value or "")
        proc = subprocess.CompletedProcess(
            command, 124, stdout=decode(exc.stdout),
            stderr=decode(exc.stderr) + "\ntrial exceeded 900-second cap\n",
        )
    elapsed = time.perf_counter() - start
    (run / "stdout.log").write_text(proc.stdout)
    (run / "stderr.log").write_text(proc.stderr)
    raw_path = run / "raw.json"
    raw = json.loads(raw_path.read_text()) if raw_path.exists() else {
        "run_id": run_id, "condition": condition, "status": "failed",
        "error": "child process exited without raw.json",
    }
    if not raw_path.exists():
        write_json(raw_path, raw)
    status = "completed" if proc.returncode == 0 and raw.get("status") == "completed" else "failed"
    manifest = {
        "schema_version": "1.0", "run_id": run_id, "status": status,
        "experiment_type": "performance", "started_at_utc": started_utc,
        "ended_at_utc": utc_now(),
        "source": {"repository": "nshinde/datapath-doctor",
                   "commit": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                      cwd=ROOT, text=True).strip(),
                   "dirty": False},
        "environment": {"os": "Linux", "architecture": "x86_64",
                        "hardware": {"gpu": raw.get("gpu")},
                        "software": {"python": raw.get("python_version"),
                                     "torch": raw.get("torch_version"),
                                     "cuda_runtime": raw.get("cuda_runtime")}},
        "workload": {"name": f"{model.rsplit('/', 1)[-1]}_torch_compile_cache",
                     "command": command, "model": model,
                     "model_provenance": model_revision,
                     "parameters": {"condition": condition, "balanced_block": block,
                                    "compile_mode": "default" if condition != "baseline" else "disabled",
                                    "cache_location": str(cache_dir) if cache_dir else None,
                                    "cache_files_before": ((raw.get("cache_before") or {}).get("file_count")),
                                    "cache_files_after": ((raw.get("cache_after") or {}).get("file_count"))}},
        "fault_injection": {"enabled": False, "kind": None, "parameters": {},
                            "authorization": "not_applicable", "isolation": "one sequential inference process per trial",
                            "rollback": "trial process exited; no host-wide settings changed"},
        "artifacts": [{"path": name, "role": role, "sha256": sha256_file(run / name)}
                      for name, role in (("raw.json", "raw_output"),
                                         ("stdout.log", "log"), ("stderr.log", "log"))],
        "resource_use": {"budget_authorization": authorization, "duration_seconds": elapsed,
                         "cpu_hours": None, "gpu_hours": None,
                         "memory_peak_bytes": None},
        "limitations": ["Measures one compiled model forward, not autoregressive serving throughput.",
                        "The first compiled call includes graph capture, code generation, cache access and execution.",
                        "Cache artifacts live on local ext4 and are identified by file count, byte count and tree digest.",
                        "CUDA-event duration describes the steady forward device interval, not compile host work."],
    }
    write_json(run / "manifest.json", manifest)
    validate_record(manifest, json.loads(SCHEMA.read_text()), run)
    return {"run_id": run_id, "block": block, "condition": condition,
            "status": status, "returncode": proc.returncode,
            "duration_s": elapsed, "run_dir": str(run),
            "first_call_s": (raw.get("phases_s") or {}).get("compile_or_cache_first_call"),
            "steady_forward_host_s": (raw.get("phases_s") or {}).get("steady_forward_host"),
            "cuda_event_execution_s": raw.get("cuda_event_execution_s"),
            "cache_before": raw.get("cache_before"), "cache_after": raw.get("cache_after"),
            "cache_reused_files": raw.get("cache_reused_files"),
            "error": raw.get("error")}


def cohort(args):
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True):
        raise SystemExit("commit source changes before benchmarking")
    if not 1 <= args.repetitions <= 5:
        raise SystemExit("repetitions must be between 1 and 5")
    if not args.model_dir.is_dir() or not (args.model_dir / "config.json").is_file():
        raise SystemExit("model directory must contain the pinned local model")
    if not args.model.strip() or not args.model_revision.strip():
        raise SystemExit("model identifier and pinned revision must be nonempty")
    if not args.model_python.is_file() or not os.access(args.model_python, os.X_OK):
        raise SystemExit("model-python must be executable")
    if os.stat(args.model_dir).st_dev != os.stat("/home/ubuntu").st_dev:
        raise SystemExit("model must be on local guest storage")
    cache_root = args.cache_root.resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    if os.stat(cache_root).st_dev != os.stat("/home/ubuntu").st_dev:
        raise SystemExit("compile cache must be on local guest storage")
    cohort_id = uuid.uuid4().hex
    output_root = args.output_root.resolve()
    if output_root == ROOT or ROOT in output_root.parents:
        raise SystemExit("output root must be outside source checkout")
    cohort_dir = output_root / cohort_id
    cohort_dir.mkdir(parents=True, exist_ok=False)
    cache_base = cache_root / cohort_id
    cache_base.mkdir(parents=True, exist_ok=False)
    order = balanced_order(args.repetitions, args.seed)
    results = []
    print(f"Cohort: {cohort_dir}", flush=True)
    for block, condition in order:
        result = run_trial(condition, block, cohort_dir, args.model_dir.resolve(),
                           args.model_python.absolute(), cache_base, args.budget_authorization,
                           args.model, args.model_revision)
        results.append(result)
        write_json(cohort_dir / "cohort-progress.json", {
            "cohort_id": cohort_id, "seed": args.seed, "order": order,
            "results": results, "complete": len(results) == len(order),
            "cache_base": str(cache_base),
        })
        print(f"{condition} block {block}: {result['status']} "
              f"first_call_s={result['first_call_s']} "
              f"steady_host_s={result['steady_forward_host_s']} "
              f"cuda_event_s={result['cuda_event_execution_s']}", flush=True)
    complete = len(results) == len(order) and all(r["status"] == "completed" for r in results)
    summary = {"cohort_id": cohort_id, "seed": args.seed, "complete": complete,
               "order": order, "results": results, "cache_base": str(cache_base)}
    write_json(cohort_dir / "cohort-summary.json", summary)
    return 0 if complete else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-trial", action="store_true")
    parser.add_argument("--condition", choices=["baseline", "cold", "warm"])
    parser.add_argument("--block", type=int)
    parser.add_argument("--run-id")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--model-python", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=73021)
    parser.add_argument("--budget-authorization", required=True)
    args = parser.parse_args(argv)
    if args.internal_trial:
        for name in ("condition", "block", "run_id", "run_dir", "model_dir"):
            if getattr(args, name) is None:
                parser.error(f"--{name.replace('_', '-')} is required for internal trials")
        return internal_trial(args)
    for name in ("model_dir", "model_python", "cache_root", "output_root"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required")
    return cohort(args)


if __name__ == "__main__":
    raise SystemExit(main())
