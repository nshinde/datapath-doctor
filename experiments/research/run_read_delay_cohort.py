"""Balanced baseline/fault/recovery cohort for software-injected read delay."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import random
import subprocess
import sys
import time
import uuid
from pathlib import Path

from datapath_doctor.experiment_evidence import sha256_file

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "Qwen/Qwen2.5-0.5B"
MODEL_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
WEIGHT_SHA256 = "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"
CHUNK_BYTES = 8 * 1024**2
DELAY_MS = 25
MAX_BYTES = 1024**3
MAX_SECONDS = 30


def balanced_order(repetitions, seed):
    rng = random.Random(seed)
    order = []
    for block in range(1, repetitions + 1):
        conditions = ["baseline", "fault", "recovery"]
        rng.shuffle(conditions)
        order.extend((block, condition) for condition in conditions)
    return order


def distribution(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None}
    median = statistics.median(values)
    return {"count": len(values), "median": median,
            "mad": statistics.median(abs(value - median) for value in values),
            "min": min(values), "max": max(values)}


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _as_bytes(value):
    if value is None:
        return b""
    return value.encode("utf-8") if isinstance(value, str) else value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--budget-authorization", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=9517)
    args = parser.parse_args(argv)
    if not 1 <= args.repetitions <= 10 or not args.budget_authorization.strip():
        parser.error("repetitions must be 1–10 and budget authorization must be nonempty")
    if not args.weights.is_file() or args.weights.stat().st_size > MAX_BYTES:
        parser.error("authorized local checkpoint must exist and fit the 1 GiB ceiling")
    actual_digest = sha256_file(args.weights)
    if actual_digest != WEIGHT_SHA256:
        parser.error("checkpoint digest differs from the pinned public model file")
    output_root = args.output_root.resolve()
    if output_root == ROOT or ROOT in output_root.parents:
        parser.error("output root must be outside the source checkout")
    cohort_id = uuid.uuid4().hex
    cohort = output_root / cohort_id
    cohort.mkdir(parents=True, exist_ok=False)
    order = balanced_order(args.repetitions, args.seed)
    command_script = ROOT / "experiments/research/run_weight_load.py"
    results = []
    print(f"Cohort: {cohort}", flush=True)
    for index, (block, condition) in enumerate(order, 1):
        delay = DELAY_MS if condition == "fault" else 0
        trial_dir = cohort / f"{block:02d}-{condition}-{uuid.uuid4().hex}"
        trial_dir.mkdir()
        output = trial_dir / "runs"
        command = [sys.executable, str(command_script), "--weights", str(args.weights),
                   "--model", MODEL_ID, "--model-revision", MODEL_REVISION,
                   "--expected-sha256", WEIGHT_SHA256, "--device", "cuda:0",
                   "--cache-condition", "unknown", "--max-bytes", str(MAX_BYTES),
                   "--read-chunk-bytes", str(CHUNK_BYTES),
                   "--application-read-delay-ms", str(delay),
                   "--budget-authorization", args.budget_authorization,
                   "--output-root", str(output)]
        start = time.monotonic()
        try:
            result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True,
                                    timeout=MAX_SECONDS, check=False)
            status = "completed" if result.returncode == 0 else "failed"
            (trial_dir / "stdout.log").write_text(result.stdout, encoding="utf-8")
            (trial_dir / "stderr.log").write_text(result.stderr, encoding="utf-8")
            manifests = list(output.glob("*/manifest.json"))
            manifest = json.loads(manifests[0].read_text()) if len(manifests) == 1 else None
            raw_path = manifests[0].parent / "raw.json" if manifest else None
            raw = json.loads(raw_path.read_text()) if raw_path and raw_path.is_file() else None
        except subprocess.TimeoutExpired as exc:
            status = "timeout"
            (trial_dir / "stdout.log").write_bytes(_as_bytes(exc.stdout))
            (trial_dir / "stderr.log").write_bytes(_as_bytes(exc.stderr))
            manifest, raw = None, None
        elapsed = time.monotonic() - start
        delay_evidence = raw.get("application_read_delay") if raw else None
        item = {"block": block, "condition": condition, "status": status,
                "trial_dir": str(trial_dir), "elapsed_s": elapsed,
                "manifest": str(manifests[0]) if manifest else None,
                "storage_read_s": next((phase["total_duration_s"] for phase in raw["phases"]
                                         if phase["phase"] == "storage_read" and phase["success"]), None)
                if raw else None,
                "delay_evidence": delay_evidence}
        results.append(item)
        write_json(cohort / "cohort-progress.json", {
            "cohort_id": cohort_id, "seed": args.seed, "order": order,
            "results": results,
        })
        print(f"Trial {index}/{len(order)} block={block} condition={condition} status={status}", flush=True)
        if status != "completed":
            break
    complete = len(results) == len(order) and all(item["status"] == "completed" for item in results)
    distributions = {}
    for condition in ("baseline", "fault", "recovery"):
        condition_trials = [item for item in results if item["condition"] == condition]
        distributions[condition] = {
            "storage_read_s": distribution(item["storage_read_s"] for item in condition_trials),
            "realized_delay_s": distribution(
                item["delay_evidence"]["realized_delay_s"]
                if item["delay_evidence"] else None for item in condition_trials),
        }
    write_json(cohort / "cohort-summary.json", {
        "cohort_id": cohort_id, "model": MODEL_ID, "model_revision": MODEL_REVISION,
        "weight_sha256": WEIGHT_SHA256, "access_path": str(args.weights),
        "cache_condition": "unknown", "chunk_bytes": CHUNK_BYTES,
        "delay_ms_per_chunk": DELAY_MS, "maximum_delay_s": MAX_SECONDS,
        "seed": args.seed, "order": order, "results": results,
        "distributions": distributions, "complete": complete,
        "scope": "synthetic application-level sleep before local file chunk reads; not a network measurement",
    })
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
