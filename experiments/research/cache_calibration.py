"""Calibrate isolated per-file cold/warm cache signals on Linux mounts.

Creates dedicated payload files and uses POSIX_FADV_DONTNEED only on those
files. It never clears global caches or creates load on unrelated filesystems.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import mmap
import os
import platform
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from datapath_doctor.experiment_evidence import sha256_file, validate_record

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = Path(__file__).with_name("experiment-record.schema.json")
CHUNK_BYTES = 8 * 1024 * 1024
MAX_BYTES = 1024**3


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def mount_info(path):
    target = Path(path).resolve()
    candidates = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields = line.split()
        separator = fields.index("-")
        mountpoint = Path(fields[4].replace("\\040", " ").replace("\\011", "\t"))
        if target == mountpoint or mountpoint in target.parents:
            candidates.append((len(str(mountpoint)), {
                "mountpoint": str(mountpoint), "device": fields[2],
                "mount_options": fields[5].split(","),
                "filesystem_type": fields[separator + 1],
                "source": fields[separator + 2],
                "super_options": fields[separator + 3].split(","),
            }))
    if not candidates:
        raise RuntimeError("cannot identify backing mount")
    return max(candidates, key=lambda item: item[0])[1]


def file_residency(path):
    """Return mincore page residency without reading file contents."""
    path = Path(path)
    size = path.stat().st_size
    if size <= 0:
        raise ValueError("residency requires a nonempty regular file")
    page_bytes = os.sysconf("SC_PAGE_SIZE")
    descriptor = os.open(path, os.O_RDONLY)
    try:
        mapping = mmap.mmap(descriptor, size, access=mmap.ACCESS_COPY)
        try:
            count = (size + page_bytes - 1) // page_bytes
            vector = (ctypes.c_ubyte * count)()
            address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
            mincore = ctypes.CDLL(None, use_errno=True).mincore
            if mincore(ctypes.c_void_p(address), ctypes.c_size_t(size), vector) != 0:
                raise OSError(ctypes.get_errno(), "mincore failed")
            resident = sum(bool(item & 1) for item in vector)
            return {"resident_pages": resident, "total_pages": count,
                    "fraction": resident / count}
        finally:
            mapping.close()
    finally:
        os.close(descriptor)


def process_io():
    return parse_process_io(Path("/proc/self/io").read_text())


def parse_process_io(contents):
    """Parse the documented task-level counters from /proc/[pid]/io."""
    result = {}
    for line in contents.splitlines():
        key, value = line.split(":", 1)
        result[key.strip()] = int(value.strip())
    return result


def verified_cold(after_advice, cold, payload_bytes):
    """Require positive independent guest evidence for a cold guest read."""
    return (
        after_advice["fraction"] <= 0.01
        and cold["residency_after"]["fraction"] >= 0.99
        and cold["process_io_delta"]["read_bytes"] >= int(payload_bytes * 0.5)
    )


def verified_warm(warm, payload_bytes):
    """Require resident pages and negligible storage-fetch accounting."""
    return (
        warm["residency_before"]["fraction"] >= 0.99
        and warm["process_io_delta"]["read_bytes"] <= int(payload_bytes * 0.01)
        and warm["process_io_delta"]["rchar"] >= payload_bytes
    )


def block_io(device):
    major_minor = device.split(":", 1)[0:2]
    path = Path("/sys/dev/block") / ":".join(major_minor) / "stat"
    if not path.is_file():
        return None
    values = [int(value) for value in path.read_text().split()]
    if len(values) < 11:
        return None
    return {"read_ios": values[0], "read_sectors": values[2],
            "read_bytes_512_sector_units": values[2] * 512,
            "write_ios": values[4], "write_sectors": values[6],
            "in_flight": values[8], "io_ticks_ms": values[9]}


def write_payload(path, size_bytes, seed):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pattern = __import__("random").Random(seed).randbytes(CHUNK_BYTES)
    digest = hashlib.sha256()
    with path.open("xb", buffering=0) as stream:
        remaining = size_bytes
        while remaining:
            chunk = pattern[:min(CHUNK_BYTES, remaining)]
            stream.write(chunk)
            digest.update(chunk)
            remaining -= len(chunk)
        os.fsync(stream.fileno())
    return digest.hexdigest()


def read_once(path):
    total = 0
    with Path(path).open("rb", buffering=0) as stream:
        while chunk := stream.read(CHUNK_BYTES):
            total += len(chunk)
    return total


def advise_dontneed(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(descriptor)


def measure_access(path):
    before_residency = file_residency(path)
    before_io = process_io()
    before_block = block_io(mount_info(path)["device"])
    start = time.perf_counter_ns()
    read_bytes = read_once(path)
    elapsed_ns = time.perf_counter_ns() - start
    after_io = process_io()
    after_block = block_io(mount_info(path)["device"])
    after_residency = file_residency(path)
    return {
        "bytes_returned_by_read": read_bytes,
        "elapsed_ns": elapsed_ns,
        "residency_before": before_residency,
        "residency_after": after_residency,
        "process_io_delta": {key: after_io.get(key, 0) - before_io.get(key, 0)
            for key in ("rchar", "syscr", "read_bytes")},
        "block_io_before": before_block,
        "block_io_after": after_block,
    }


def calibrate_mount(label, root, payload_bytes, seed, run_id):
    mount = mount_info(root)
    path = Path(root).resolve() / "datapath-doctor-cache-calibration" / run_id / "payload.bin"
    file_sha256 = write_payload(path, payload_bytes, seed)
    written_residency = file_residency(path)
    advise_dontneed(path)
    after_advice = file_residency(path)
    cold = measure_access(path)
    # A separate priming read creates the warm condition; the following read
    # is accepted as warm only if independent signals confirm it.
    priming_bytes = read_once(path)
    warm = measure_access(path)
    mount_after = mount_info(path)
    cold_verified = verified_cold(after_advice, cold, payload_bytes)
    warm_verified = verified_warm(warm, payload_bytes)
    if (after_advice["fraction"] == 0 and cold["residency_after"]["fraction"] == 0
            and cold["process_io_delta"]["rchar"] >= payload_bytes):
        mincore_observability = "unresponsive_to_full_read"
    elif cold["residency_after"]["fraction"] > after_advice["fraction"]:
        mincore_observability = "responsive_to_read"
    else:
        mincore_observability = "inconclusive"
    return {
        "label": label, "mount": mount_after, "payload": {
            "path": path.name, "size_bytes": payload_bytes, "sha256": file_sha256,
            "written_residency": written_residency,
        },
        "cache_advice": {"operation": "POSIX_FADV_DONTNEED", "scope": "dedicated payload file",
                         "residency_after_advice": after_advice},
        "cold_access": {**cold, "verified_cold_guest_cache_and_fetch": cold_verified},
        "warm_access": {"priming_bytes": priming_bytes, **warm,
                        "verified_warm_guest_cache": warm_verified},
        "mincore_observability": mincore_observability,
        "cache_labels": {"cold": "verified" if cold_verified else "unknown",
                         "warm": "verified" if warm_verified else "unknown"},
        "limitations": [
            "mincore reports guest mapping residency, not host-side cache residency.",
            "process read_bytes is task-attributed storage-fetch accounting; its documented strength is block-backed filesystems.",
            "block counters are guest-visible only and may be unavailable for virtiofs.",
            "fadvise is advisory and is not itself proof that pages were discarded.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, required=True)
    parser.add_argument("--attached-root", type=Path, required=True)
    parser.add_argument("--size-bytes", type=int, default=256 * 1024**2)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--budget-authorization", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 4096 <= args.size_bytes <= MAX_BYTES:
        parser.error("size-bytes must be between 4096 and 1 GiB")
    if not args.budget_authorization.strip():
        parser.error("budget authorization must be nonempty")
    if not hasattr(os, "posix_fadvise") or not hasattr(ctypes.CDLL(None), "mincore"):
        parser.error("Linux posix_fadvise and mincore are required")
    output_root = args.output_root.resolve()
    if output_root == ROOT or ROOT in output_root.parents:
        parser.error("output-root must be outside the source checkout")
    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain"):
        parser.error("commit or stash source changes before calibration")
    run_id = uuid.uuid4().hex
    run = output_root / run_id
    run.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {run}", flush=True)
    started = utc_now()
    start = time.perf_counter()
    record = {
        "schema_version": "1.0", "run_id": run_id, "status": "running",
        "experiment_type": "baseline", "started_at_utc": started,
        "source": {"repository": "nshinde/datapath-doctor", "commit": commit, "dirty": False},
        "environment": {"os": platform.system(), "architecture": platform.machine(),
                        "hardware": {"cpu_logical_count": os.cpu_count()},
                        "software": {"python": platform.python_version(),
                                     "kernel": platform.release()}},
        "workload": {"name": "dedicated_file_cache_calibration",
                     "command": ["python", "experiments/research/cache_calibration.py",
                                 "--local-root", "<local-root>", "--attached-root", "<attached-root>",
                                 "--size-bytes", str(args.size_bytes), "--seed", str(args.seed),
                                 "--budget-authorization", args.budget_authorization,
                                 "--output-root", "<artifact-directory>"],
                     "parameters": {"size_bytes": args.size_bytes, "seed": args.seed,
                                    "cache_advice_scope": "per dedicated research file"}},
        "fault_injection": {"enabled": False, "kind": None, "parameters": {},
                            "authorization": "not_applicable", "isolation": "dedicated research files",
                            "rollback": "remove dedicated files after artifacts are reviewed"},
        "artifacts": [],
        "resource_use": {"budget_authorization": args.budget_authorization,
                         "duration_seconds": None, "cpu_hours": None,
                         "gpu_hours": 0, "memory_peak_bytes": None},
        "limitations": [
            "No global cache state is modified; advice applies only to the generated payload files.",
            "Storage and cache observations are guest-visible and do not reveal virtiofs host internals.",
            "This is a signal calibration, not an inference performance comparison.",
        ],
    }
    write_json(run / "manifest.json", record)
    raw = {"paths": [], "error_type": None}
    try:
        raw["paths"] = [
            calibrate_mount("local_root", args.local_root, args.size_bytes, args.seed, run_id),
            calibrate_mount("attached_root", args.attached_root, args.size_bytes, args.seed, run_id),
        ]
        record["status"] = "completed"
    except BaseException as exc:
        raw["error_type"] = type(exc).__name__
        record["status"] = "aborted" if isinstance(exc, KeyboardInterrupt) else "failed"
        print(f"Run {record['status']}: {type(exc).__name__}", flush=True)
    finally:
        record["ended_at_utc"] = utc_now()
        record["resource_use"]["duration_seconds"] = time.perf_counter() - start
        write_json(run / "raw.json", raw)
        record["artifacts"].append({"path": "raw.json", "role": "raw_output",
                                    "sha256": sha256_file(run / "raw.json")})
        write_json(run / "manifest.json", record)
        validate_record(record, json.loads(SCHEMA.read_text(encoding="utf-8")), run)
    print(f"Manifest: {run / 'manifest.json'}", flush=True)
    return 0 if record["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
