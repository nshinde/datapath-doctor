"""Validate experiment manifests and local artifact integrity.

JSON Schema validates structure; these checks additionally enforce selected
research invariants. Neither proves that a claim or authorization is true.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any


class EvidenceError(ValueError):
    """Invalid or incomplete experiment evidence."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _artifact_path(root: Path, value: str) -> Path:
    relative = PurePosixPath(value)
    if not value or relative.is_absolute() or ".." in relative.parts or "\\" in value:
        raise EvidenceError(f"invalid artifact path: {value!r}")
    candidate = root.joinpath(*relative.parts).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise EvidenceError(f"artifact escapes run directory: {value!r}") from exc
    if not candidate.is_file():
        raise EvidenceError(f"artifact is not a regular file: {value!r}")
    return candidate


def validate_record(
    record: dict[str, Any], schema: dict[str, Any], artifact_root: Path,
    *, verify_artifacts: bool = True,
) -> None:
    """Raise EvidenceError for structural, semantic or integrity failures.

    Set verify_artifacts=False only for preliminary metadata validation.
    """
    try:
        from jsonschema import Draft202012Validator, FormatChecker
    except ImportError as exc:
        raise RuntimeError("install datapath-doctor[research]") from exc
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    errors = sorted(validator.iter_errors(record), key=lambda e: str(e.json_path))
    if errors:
        raise EvidenceError("; ".join(f"{e.json_path}: {e.message}" for e in errors))

    source = record["source"]
    if not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", source["commit"]):
        raise EvidenceError("source.commit must be a full Git object ID")
    if not _nonempty(source["repository"]):
        raise EvidenceError("source.repository must be nonempty")
    if source.get("dirty") is True and not re.fullmatch(
        r"[0-9a-fA-F]{64}", source.get("patch_digest") or ""
    ):
        raise EvidenceError("dirty source requires a SHA-256 patch digest")
    if not record["workload"]["command"] or not _nonempty(record["workload"]["name"]):
        raise EvidenceError("workload requires a name and command")
    end = record.get("ended_at_utc")
    terminal = record["status"] in {"completed", "failed", "aborted"}
    if terminal and end is None:
        raise EvidenceError("terminal runs require ended_at_utc")
    if end is not None and _timestamp(end) < _timestamp(record["started_at_utc"]):
        raise EvidenceError("end precedes start")
    fault = record["fault_injection"]
    if fault["enabled"]:
        for field in ("kind", "authorization", "isolation", "rollback"):
            if not _nonempty(fault[field]) or fault[field].strip().lower() == "not_applicable":
                raise EvidenceError(f"enabled fault requires {field}")
    elif fault["kind"] is not None or fault["authorization"] != "not_applicable":
        raise EvidenceError("disabled faults require null kind and not_applicable authorization")
    if not _nonempty(record["resource_use"]["budget_authorization"]):
        raise EvidenceError("budget authorization must be nonempty")
    if record["experiment_type"] == "fault_injection" and not fault["enabled"]:
        raise EvidenceError("fault injection experiments require an enabled fault")

    for metric in record.get("metrics", []):
        kind = metric["measurement_kind"]
        if record["experiment_type"] in {"synthetic", "simulation"} and kind == "hardware_measurement":
            raise EvidenceError("synthetic/simulation runs cannot claim hardware measurements")
        value = metric["value"]
        interval = metric.get("confidence_interval")
        dispersion = metric.get("dispersion")
        if value is not None and not math.isfinite(value):
            raise EvidenceError("metric values must be finite")
        if dispersion is not None and (not math.isfinite(dispersion) or dispersion < 0):
            raise EvidenceError("dispersion must be finite and nonnegative")
        if interval is not None and (
            not all(math.isfinite(x) for x in interval) or interval[0] > interval[1]
        ):
            raise EvidenceError("invalid confidence interval")

    artifacts = record["artifacts"]
    if record["status"] == "completed" and not any(
        item["role"] == "raw_output" for item in artifacts
    ):
        raise EvidenceError("completed runs require a raw output artifact")
    root = artifact_root.resolve()
    seen = set()
    for item in artifacts:
        name = item["path"]
        if not name or PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts or "\\" in name:
            raise EvidenceError(f"invalid artifact path: {name!r}")
        normalized = str(PurePosixPath(name))
        if normalized in seen:
            raise EvidenceError(f"duplicate artifact: {name!r}")
        seen.add(normalized)
        if verify_artifacts:
            actual = sha256_file(_artifact_path(root, name))
            if actual != item["sha256"].lower():
                raise EvidenceError(f"checksum mismatch: {name!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    try:
        validate_record(
            json.loads(args.record.read_text(encoding="utf-8")),
            json.loads(args.schema.read_text(encoding="utf-8")),
            args.record.parent, verify_artifacts=not args.metadata_only,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Invalid evidence: {exc}\n")
    print("Metadata valid (artifacts not checked)." if args.metadata_only else
          "Manifest and local artifact checksums valid.")


if __name__ == "__main__":
    main()
