"""Run reproducible localhost vLLM readiness and concurrent-request trials."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import platform
import random
import socket
import statistics
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
for source_path in (ROOT, ROOT / "src"):
    if str(source_path) not in sys.path:
        sys.path.insert(0, str(source_path))

from datapath_doctor.experiment_evidence import sha256_file, validate_record

CONDITIONS = ("single", "burst4")


def balanced_order(repetitions: int, seed: int) -> list[tuple[int, str]]:
    rng = random.Random(seed)
    result = []
    for block in range(1, repetitions + 1):
        conditions = list(CONDITIONS)
        rng.shuffle(conditions)
        result.extend((block, condition) for condition in conditions)
    return result


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def _interpreter_path(path: Path) -> Path:
    """Normalize a path without resolving the venv interpreter symlink."""
    return Path(os.path.abspath(path))


def _free_port() -> int:
    with socket.socket() as handle:
        handle.bind(("127.0.0.1", 0))
        return handle.getsockname()[1]


def _json_request(url: str, payload: dict | None = None, timeout: float = 5.0) -> dict:
    parsed = urlsplit(url)
    connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=timeout)
    try:
        body = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        connection.request("POST" if body is not None else "GET", parsed.path, body, headers)
        response = connection.getresponse()
        data = response.read()
        if response.status < 200 or response.status >= 300:
            raise RuntimeError(f"HTTP {response.status}: {data[:500]!r}")
        return json.loads(data) if data else {}
    finally:
        connection.close()


def _metrics(base: str) -> dict:
    try:
        parsed = urlsplit(base + "/metrics")
        connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=2)
        connection.request("GET", parsed.path)
        response = connection.getresponse()
        body = response.read().decode("utf-8", "replace")
        connection.close()
        if response.status != 200:
            return {"status": f"http_{response.status}"}
        names = ("vllm:num_requests_waiting", "vllm:num_requests_running",
                 "vllm:request_queue_time_seconds_count", "vllm:request_queue_time_seconds_sum")
        return {name: [line for line in body.splitlines()
                       if line.startswith(name.replace(":", "_")) or line.startswith(name)]
                for name in names}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _stream_request(base: str, prompt: str, max_tokens: int, group_started: float) -> dict:
    parsed = urlsplit(base + "/v1/completions")
    connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=120)
    result = {"status": "failed", "ttft_s": None, "end_to_end_s": None,
              "stream_chunk_gaps_s": [], "stream_chunk_count": 0,
              "completion_tokens": None, "output_chars": 0, "error": None}
    first_text_at = None
    previous_text_at = None
    request_started = time.perf_counter()
    payload = json.dumps({"model": "datapath-doctor", "prompt": prompt,
                          "max_tokens": max_tokens, "temperature": 0,
                          "stream": True, "stream_options": {"include_usage": True}}).encode()
    try:
        connection.request("POST", parsed.path, payload,
                           {"Content-Type": "application/json", "Accept": "text/event-stream"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read(1000)!r}")
        for raw_line in response:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            if not data:
                continue
            event = json.loads(data)
            now = time.perf_counter()
            choices = event.get("choices") or []
            text = choices[0].get("text", "") if choices else ""
            if text:
                result["stream_chunk_count"] += 1
                result["output_chars"] += len(text)
                if first_text_at is None:
                    first_text_at = now
                    result["ttft_s"] = now - request_started
                    result["group_to_first_token_s"] = now - group_started
                elif previous_text_at is not None:
                    result["stream_chunk_gaps_s"].append(now - previous_text_at)
                previous_text_at = now
            usage = event.get("usage")
            if usage:
                result["completion_tokens"] = usage.get("completion_tokens")
        result["end_to_end_s"] = time.perf_counter() - request_started
        result["status"] = "completed"
    except Exception as exc:
        result["end_to_end_s"] = time.perf_counter() - request_started
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        connection.close()
    result["inter_chunk_median_s"] = (statistics.median(result["stream_chunk_gaps_s"])
                                      if result["stream_chunk_gaps_s"] else None)
    result["inter_token_latency_status"] = (
        "stream_chunk_proxy; vLLM SSE event boundaries are not independently token-verified")
    return result


def _tree_usage(pid: int) -> tuple[float, int]:
    try:
        import psutil
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
        cpu_s = 0.0
        rss = 0
        for process in processes:
            try:
                cpu_s += process.cpu_times().user + process.cpu_times().system
                rss += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return cpu_s, rss
    except Exception:
        return 0.0, 0


def _gpu_memory_mib() -> int | None:
    try:
        value = subprocess.check_output([
            "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=3).strip().splitlines()[0]
        return int(value)
    except Exception:
        return None


def _stop_server(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, 15)
        process.wait(timeout=20)
    except Exception:
        try:
            os.killpg(process.pid, 9)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def run_cohort(args: argparse.Namespace) -> Path:
    # Keep the venv path itself: resolving its python symlink escapes the venv
    # and may select a system interpreter with no vLLM installation.
    vllm_python = _interpreter_path(args.vllm_python)
    vllm_version = subprocess.check_output(
        [str(vllm_python), "-c", "import vllm; print(vllm.__version__)"],
        text=True, timeout=30).strip()
    run_id = uuid.uuid4().hex
    output = args.output_root.resolve() / run_id
    if output == ROOT or ROOT in output.parents:
        raise ValueError("output root must be outside the repository")
    output.mkdir(parents=True, exist_ok=False)
    started_at = _now()
    model_revision = args.model_revision
    freeze_copy = output / "vllm-requirements.txt"
    if args.requirements_file:
        freeze_copy.write_bytes(args.requirements_file.read_bytes())
    else:
        freeze_copy.write_text("vllm==0.9.2\n", encoding="utf-8")
    model_checksum_copy = output / "model-files.sha256"
    model_checksum_copy.write_bytes(args.model_checksums.read_bytes())
    stdout_path, stderr_path = output / "server.stdout.log", output / "server.stderr.log"
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    command = [str(vllm_python), "-m", "vllm.entrypoints.openai.api_server",
               "--model", str(args.model_dir.resolve()), "--served-model-name", "datapath-doctor",
               "--dtype", "float16", "--host", "127.0.0.1", "--port", str(port),
               "--max-model-len", str(args.max_model_len), "--max-num-seqs", "4",
               "--max-num-batched-tokens", str(args.max_model_len * 4),
               "--gpu-memory-utilization", str(args.gpu_memory_utilization),
               "--disable-log-requests"]
    trials = []
    fault_or_error = None
    process = None
    cpu_before = 0.0
    cpu_peak_rss = 0
    ready_s = None
    warmup = None
    gpu_before = _gpu_memory_mib()
    try:
        with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
            process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr,
                                       start_new_session=True, text=True)
            ready_begin = time.perf_counter()
            deadline = ready_begin + args.ready_timeout_s
            while time.perf_counter() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"vLLM server exited with status {process.returncode}")
                try:
                    _json_request(base + "/health", timeout=2)
                    ready_s = time.perf_counter() - ready_begin
                    break
                except Exception:
                    time.sleep(0.25)
            if ready_s is None:
                raise TimeoutError("vLLM readiness timeout")
            cpu_before, cpu_peak_rss = _tree_usage(process.pid)
            warmup = _stream_request(base,
                "Briefly explain how an inference server prepares a request.", 4,
                time.perf_counter())
            if warmup["status"] != "completed":
                raise RuntimeError(f"vLLM warmup request failed: {warmup['error']}")
            order = balanced_order(args.repetitions, args.seed)
            for block, condition in order:
                request_count = 1 if condition == "single" else 4
                group_begin = time.perf_counter()
                metrics_before = _metrics(base)
                prompts = [f"Explain GPU inference request {block}-{condition}-{index} in one short sentence."
                           for index in range(request_count)]
                with concurrent.futures.ThreadPoolExecutor(max_workers=request_count) as pool:
                    futures = [pool.submit(_stream_request, base, prompt, args.max_new_tokens,
                                           group_begin) for prompt in prompts]
                    requests = [future.result() for future in futures]
                group_elapsed = time.perf_counter() - group_begin
                metrics_after = _metrics(base)
                cpu_after, rss_after = _tree_usage(process.pid)
                cpu_peak_rss = max(cpu_peak_rss, rss_after)
                completed_tokens = [item["completion_tokens"] for item in requests
                                    if item["completion_tokens"] is not None]
                trials.append({
                    "block": block, "condition": condition, "request_count": request_count,
                    "group_elapsed_s": group_elapsed,
                    "completed_requests": sum(item["status"] == "completed" for item in requests),
                    "completion_tokens_total": sum(completed_tokens) if completed_tokens else None,
                    "throughput_tokens_s": (sum(completed_tokens) / group_elapsed if completed_tokens else None),
                    "requests_s": request_count / group_elapsed if group_elapsed > 0 else None,
                    "server_cpu_time_delta_s": max(0.0, cpu_after - cpu_before),
                    "server_rss_bytes": rss_after,
                    "vllm_metrics_before": metrics_before, "vllm_metrics_after": metrics_after,
                    "requests": requests,
                })
                cpu_before = cpu_after
                if process.poll() is not None:
                    raise RuntimeError("vLLM server exited during requests")
    except Exception as exc:
        fault_or_error = f"{type(exc).__name__}: {exc}"
    finally:
        gpu_after = _gpu_memory_mib()
        if process is not None:
            _stop_server(process)
    raw = {
        "schema_version": "vllm-serving-cohort-1.0", "run_id": run_id,
        "status": "completed" if fault_or_error is None and len(trials) == args.repetitions * 2 else "failed",
        "error": fault_or_error, "model": args.model, "model_revision": model_revision,
        "dtype": "float16", "seed": args.seed, "repetitions": args.repetitions,
        "conditions": list(CONDITIONS), "max_new_tokens": args.max_new_tokens,
        "max_model_len": args.max_model_len, "ready_s": ready_s,
        "warmup": warmup, "gpu_memory_mib_before_server": gpu_before,
        "gpu_memory_mib_after_server": gpu_after, "server_process_cpu_time_s": max(0.0, cpu_before - 0.0),
        "server_process_sampled_max_rss_bytes": cpu_peak_rss, "trials": trials,
        "limitations": [
            "Server is bound to localhost and requests are generated by one client process on the same guest.",
            "The experiment measures concurrency response behavior, not production network transport.",
            "Stream chunk gaps are a proxy; chunk boundaries were not independently verified as exactly one generated token.",
            "Model cache state is unknown and no cold-storage claim is made.",
        ],
    }
    raw_path = output / "raw.json"
    raw_path.write_text(json.dumps(raw, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    record = {
        "schema_version": "1.0", "run_id": run_id, "status": raw["status"],
        "experiment_type": "performance", "started_at_utc": started_at,
        "ended_at_utc": _now(),
        "source": {"repository": "nshinde/datapath-doctor", "commit": _git("rev-parse", "HEAD"),
                   "dirty": _git("status", "--porcelain") != ""},
        "environment": {"os": platform.system(), "architecture": platform.machine(),
                        "hardware": {"gpu": "NVIDIA A100-SXM4-40GB"},
                        "software": {"python": subprocess.check_output(
                                         [str(vllm_python), "-c",
                                          "import platform; print(platform.python_version())"],
                                         text=True).strip(),
                                     "vllm": vllm_version}},
        "workload": {"name": "vllm_localhost_single_and_burst_serving", "model": args.model,
                     "model_provenance": model_revision,
                     "command": ["python", "-m", "vllm.entrypoints.openai.api_server",
                                 "--model", "<local-model-directory>", "--dtype", "float16",
                                 "--max-num-seqs", "4", "--host", "127.0.0.1"],
                     "parameters": {"seed": args.seed, "repetitions": args.repetitions,
                                    "max_new_tokens": args.max_new_tokens,
                                    "max_model_len": args.max_model_len,
                                    "gpu_memory_utilization": args.gpu_memory_utilization,
                                    "conditions": list(CONDITIONS)}},
        "fault_injection": {"enabled": False, "kind": None, "parameters": {},
                            "authorization": "not_applicable", "isolation": "localhost-only server process group",
                            "rollback": "terminate only recorded vLLM server process group"},
        "artifacts": [{"path": "raw.json", "role": "raw_output", "sha256": sha256_file(raw_path)},
                      {"path": "server.stdout.log", "role": "log", "sha256": sha256_file(stdout_path)},
                      {"path": "server.stderr.log", "role": "log", "sha256": sha256_file(stderr_path)},
                      {"path": freeze_copy.name, "role": "environment", "sha256": sha256_file(freeze_copy)},
                      {"path": model_checksum_copy.name, "role": "model_checksums",
                       "sha256": sha256_file(model_checksum_copy)}],
        "resource_use": {"budget_authorization": args.budget_authorization,
                         "duration_seconds": None, "cpu_hours": None, "gpu_hours": None,
                         "memory_peak_bytes": raw["server_process_sampled_max_rss_bytes"]},
        "limitations": raw["limitations"],
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    schema_path = ROOT / "experiments/research/experiment-record.schema.json"
    validate_record(record, json.loads(schema_path.read_text()), output)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--vllm-python", type=Path, required=True)
    parser.add_argument("--requirements-file", type=Path)
    parser.add_argument("--model-checksums", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--budget-authorization", required=True)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=964401)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--ready-timeout-s", type=float, default=600)
    args = parser.parse_args(argv)
    if args.repetitions < 5 or args.max_new_tokens < 1 or args.max_model_len < 64:
        parser.error("use at least five repetitions, positive generation length, and max-model-len >=64")
    output = run_cohort(args)
    print(f"vLLM cohort: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
