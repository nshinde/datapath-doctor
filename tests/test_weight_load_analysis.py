"""Synthetic software fixtures; no GPU measurements are asserted here."""
import json
from pathlib import Path

import pytest

from datapath_doctor.experiment_evidence import EvidenceError, sha256_file
from datapath_doctor.weight_load_analysis import compare_runs, summarize_runs

SCHEMA = json.loads((Path(__file__).parents[1] / "experiments/research/experiment-record.schema.json").read_text())


def write_run(tmp, name, read=0.1, deserialize=0.05, **overrides):
    root = tmp / name
    root.mkdir()
    digest = "a" * 64
    raw = {
        "checkpoint_sha256": digest, "checkpoint_bytes": 100,
        "tensor_count": 1, "tensor_bytes": 64, "error_type": None, "dropped_samples": 0,
        "phases": [
            {"sequence": i, "phase": phase, "success": True,
             "host_duration_s": duration, "total_duration_s": duration,
             "completion_wait_s": None, "error_type": None}
            for i, (phase, duration) in enumerate(
                [("storage_read", read), ("deserialize", deserialize)]
            )
        ],
    }
    (root / "raw.json").write_text(json.dumps(raw))
    record = {
        "schema_version": "1.0", "run_id": name, "status": "completed",
        "experiment_type": "baseline", "started_at_utc": "2026-01-01T00:00:00Z",
        "ended_at_utc": "2026-01-01T00:00:01Z",
        "source": {"repository": "nshinde/datapath-doctor", "commit": "b" * 40, "dirty": False},
        "environment": {"os": "Linux", "architecture": "test", "hardware": {}, "software": {}},
        "workload": {"name": "explicit_read_safetensors_checkpoint",
                     "command": ["fixture"], "model": "test-fixture",
                     "model_provenance": "test-revision",
                     "parameters": {"device": "cpu", "expected_sha256": digest,
                                    "cache_condition": "unknown", "max_bytes": 1000}},
        "fault_injection": {"enabled": False, "kind": None, "parameters": {},
                            "authorization": "not_applicable", "isolation": "fixture",
                            "rollback": "not_applicable"},
        "resource_use": {"budget_authorization": "test", "duration_seconds": 1,
                         "cpu_hours": None, "gpu_hours": None, "memory_peak_bytes": None},
        "artifacts": [{"path": "raw.json", "role": "raw_output",
                       "sha256": sha256_file(root / "raw.json")}],
        "metrics": [{"name": p["phase"] + "_wall_time", "value": p["total_duration_s"],
                     "unit": "s", "measurement_kind": "software_measurement", "sample_count": 1}
                    for p in raw["phases"]],
    }
    record.update(overrides)
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(record))
    return manifest


def write_cohorts(tmp, read=0.25):
    return ([write_run(tmp, f"base-{i}", read=0.1 + i * 0.001) for i in range(5)],
            [write_run(tmp, f"candidate-{i}", read=read + i * 0.001) for i in range(5)])


def test_repeated_phase_regression_and_provenance(tmp_path):
    a, b = write_cohorts(tmp_path)
    result = compare_runs(a, b, SCHEMA)
    storage, deserialize = result["phases"]
    assert storage["status"] == "phase_regression_observed"
    assert storage["baseline"]["median_s"] == pytest.approx(0.102)
    assert storage["candidate"]["median_s"] == pytest.approx(0.252)
    assert storage["baseline"]["mad_s"] == pytest.approx(0.001)
    assert deserialize["status"] == "no_phase_regression_at_threshold"
    assert result["root_cause"] is None
    assert len(result["baseline"]) == 5
    assert result["candidate"][0]["raw_sha256"] == sha256_file(b[0].parent / "raw.json")


def test_single_cohort_summary_validates_and_reports_provenance(tmp_path):
    runs = [write_run(tmp_path, f"baseline-{i}", read=0.1 + i * 0.01)
            for i in range(5)]
    result = summarize_runs(runs, SCHEMA)
    assert result["sample_count"] == 5
    assert result["phases"]["storage_read"]["median_s"] == pytest.approx(0.12)
    assert result["phases"]["storage_read"]["mad_s"] == pytest.approx(0.01)
    assert result["root_cause"] is None
    assert result["runs"][0]["raw_sha256"] == sha256_file(runs[0].parent / "raw.json")


def test_single_cohort_summary_rejects_too_few_duplicate_or_mismatched_runs(tmp_path):
    runs = [write_run(tmp_path, f"baseline-{i}") for i in range(5)]
    with pytest.raises(EvidenceError, match="at least 5"):
        summarize_runs(runs[:4], SCHEMA)
    with pytest.raises(EvidenceError, match="duplicate"):
        summarize_runs([runs[0], runs[0]], SCHEMA, min_trials=2)
    rec = json.loads(runs[-1].read_text())
    rec["workload"]["parameters"]["cache_condition"] = "warm_intended"
    runs[-1].write_text(json.dumps(rec))
    with pytest.raises(EvidenceError, match="configuration differs"):
        summarize_runs(runs, SCHEMA)


def test_same_speed_does_not_flag_regression(tmp_path):
    a, b = write_cohorts(tmp_path, read=0.1)
    assert all(p["status"] == "no_phase_regression_at_threshold"
               for p in compare_runs(a, b, SCHEMA)["phases"])


def test_zero_baseline_abstains(tmp_path):
    a = [write_run(tmp_path, f"a{i}", read=0) for i in range(2)]
    b = [write_run(tmp_path, f"b{i}", read=0.1) for i in range(2)]
    phase = compare_runs(a, b, SCHEMA, min_trials=2)["phases"][0]
    assert phase["status"] == "insufficient_baseline_resolution"
    assert phase["median_ratio"] is None


def test_too_few_or_duplicate_runs(tmp_path):
    a, b = write_cohorts(tmp_path)
    with pytest.raises(EvidenceError, match="at least 5"):
        compare_runs(a[:4], b, SCHEMA)
    with pytest.raises(EvidenceError, match="duplicate"):
        compare_runs(a, a, SCHEMA)


def test_rejects_changed_configuration(tmp_path):
    a, b = write_cohorts(tmp_path)
    rec = json.loads(b[0].read_text())
    rec["workload"]["parameters"]["cache_condition"] = "warm_intended"
    b[0].write_text(json.dumps(rec))
    with pytest.raises(EvidenceError, match="configuration differs"):
        compare_runs(a, b, SCHEMA)


def test_rejects_tampered_raw_artifact(tmp_path):
    a, b = write_cohorts(tmp_path)
    (b[0].parent / "raw.json").write_text("{}")
    with pytest.raises(EvidenceError, match="checksum mismatch"):
        compare_runs(a, b, SCHEMA)


def test_rejects_inconsistent_manifest_metric(tmp_path):
    a, b = write_cohorts(tmp_path)
    rec = json.loads(b[0].read_text())
    rec["metrics"][0]["value"] = 0.001
    b[0].write_text(json.dumps(rec))
    with pytest.raises(EvidenceError, match="does not match"):
        compare_runs(a, b, SCHEMA)


@pytest.mark.parametrize("change,reason", [
    ({"experiment_type": "synthetic"}, "synthetic"),
    ({"status": "failed"}, "completed"),
    ({"source": {"repository": "nshinde/datapath-doctor", "commit": "b"*40}}, "clean"),
])
def test_rejects_ineligible_runs(tmp_path, change, reason):
    a, b = write_cohorts(tmp_path)
    rec = json.loads(b[0].read_text())
    rec.update(change)
    b[0].write_text(json.dumps(rec))
    with pytest.raises(EvidenceError, match=reason):
        compare_runs(a, b, SCHEMA)
