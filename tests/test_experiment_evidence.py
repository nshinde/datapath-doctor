import json
from pathlib import Path

import pytest

from datapath_doctor.experiment_evidence import EvidenceError, sha256_file, validate_record

pytest.importorskip("jsonschema")
SCHEMA = json.loads((Path(__file__).resolve().parents[1] /
                     "experiments/research/experiment-record.schema.json").read_text())


@pytest.fixture
def record(tmp_path):
    raw = tmp_path / "raw.json"
    raw.write_text("{}", encoding="utf-8")
    return {
        "schema_version": "1.0", "run_id": "test-run",
        "status": "completed", "experiment_type": "baseline",
        "started_at_utc": "2026-01-01T00:00:00Z",
        "ended_at_utc": "2026-01-01T00:00:01Z",
        "source": {"repository": "nshinde/datapath-doctor", "commit": "a" * 40, "dirty": False},
        "environment": {"os": "test", "architecture": "test", "hardware": {}, "software": {}},
        "workload": {"name": "fixture", "command": ["test"]},
        "fault_injection": {"enabled": False, "kind": None, "parameters": {},
                            "authorization": "not_applicable", "isolation": "none", "rollback": "none"},
        "artifacts": [{"path": "raw.json", "role": "raw_output", "sha256": sha256_file(raw)}],
        "resource_use": {"budget_authorization": "fixture", "duration_seconds": 1,
                         "cpu_hours": None, "gpu_hours": None, "memory_peak_bytes": None},
    }


def test_valid_manifest(record, tmp_path):
    validate_record(record, SCHEMA, tmp_path)


def test_modified_artifact(record, tmp_path):
    (tmp_path / "raw.json").write_text("changed")
    with pytest.raises(EvidenceError, match="checksum mismatch"):
        validate_record(record, SCHEMA, tmp_path)
    validate_record(record, SCHEMA, tmp_path, verify_artifacts=False)


@pytest.mark.parametrize("path", ["../raw.json", "/tmp/raw.json", "a\\raw.json"])
def test_unsafe_path(record, tmp_path, path):
    record["artifacts"][0]["path"] = path
    with pytest.raises(EvidenceError, match="invalid artifact path"):
        validate_record(record, SCHEMA, tmp_path, verify_artifacts=False)


def test_symlink_escape(record, tmp_path):
    outside = tmp_path.parent / (tmp_path.name + "-outside")
    outside.write_text("outside")
    (tmp_path / "link").symlink_to(outside)
    record["artifacts"][0]["path"] = "link"
    with pytest.raises(EvidenceError, match="escapes"):
        validate_record(record, SCHEMA, tmp_path)


def test_terminal_requires_end(record, tmp_path):
    del record["ended_at_utc"]
    with pytest.raises(EvidenceError, match="ended_at"):
        validate_record(record, SCHEMA, tmp_path)


def test_dirty_requires_patch_digest(record, tmp_path):
    record["source"]["dirty"] = True
    with pytest.raises(EvidenceError, match="patch digest"):
        validate_record(record, SCHEMA, tmp_path)


def test_synthetic_cannot_claim_gpu_measurement(record, tmp_path):
    record["experiment_type"] = "synthetic"
    record["metrics"] = [{"name": "time", "value": 1, "unit": "s",
                          "measurement_kind": "hardware_measurement"}]
    with pytest.raises(EvidenceError, match="cannot claim hardware"):
        validate_record(record, SCHEMA, tmp_path)


def test_fault_needs_authorization(record, tmp_path):
    record["fault_injection"].update(enabled=True, kind="io_throttle")
    with pytest.raises(EvidenceError, match="authorization"):
        validate_record(record, SCHEMA, tmp_path)


def test_completed_requires_raw(record, tmp_path):
    record["artifacts"] = []
    with pytest.raises(EvidenceError, match="raw output"):
        validate_record(record, SCHEMA, tmp_path)


def test_invalid_metric_interval(record, tmp_path):
    record["metrics"] = [{"name": "time", "value": 1, "unit": "s",
                          "measurement_kind": "software_measurement",
                          "confidence_interval": [2, 1]}]
    with pytest.raises(EvidenceError, match="confidence interval"):
        validate_record(record, SCHEMA, tmp_path)
