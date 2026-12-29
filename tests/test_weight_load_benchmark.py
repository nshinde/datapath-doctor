"""CPU-only benchmark workflow tests; no GPU or external model required."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from datapath_doctor.experiment_evidence import validate_record

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/research/run_weight_load.py"
SPEC = importlib.util.spec_from_file_location("weight_load_runner", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_read_size_cap(tmp_path):
    checkpoint = tmp_path / "test.safetensors"
    checkpoint.write_bytes(b"1234")
    assert runner.read_weights(checkpoint, 4) == b"1234"
    with pytest.raises(ValueError, match="byte limit"):
        runner.read_weights(checkpoint, 3)


def test_chunked_application_delay_is_bounded_and_measured(tmp_path, monkeypatch):
    checkpoint = tmp_path / "payload.bin"
    checkpoint.write_bytes(b"abcdefghij")
    calls = []
    monkeypatch.setattr(runner.time, "sleep", lambda seconds: calls.append(seconds))
    telemetry = {}
    assert runner.read_weights(checkpoint, 10, chunk_bytes=4, delay_ms=25,
                               telemetry=telemetry) == b"abcdefghij"
    assert len(calls) == 3
    assert telemetry["read_chunks"] == 3
    assert telemetry["requested_delay_s"] == pytest.approx(0.075)
    assert telemetry["realized_delay_s"] >= 0


@pytest.mark.parametrize("valid_digest", [True, False])
def test_cpu_runner_writes_verifiable_evidence(tmp_path, monkeypatch, valid_digest):
    pytest.importorskip("jsonschema")
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    checkpoint = tmp_path / "fixture.safetensors"
    safetensors_torch.save_file({"fixture": torch.arange(4, dtype=torch.float32)},
                               str(checkpoint))
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    monkeypatch.setattr(runner, "git", lambda *args: "a" * 40 if args[0] == "rev-parse" else "")
    output = tmp_path / "runs"
    exit_code = runner.main([
        "--weights", str(checkpoint), "--model", "synthetic-test-fixture",
        "--model-revision", "local-test", "--expected-sha256",
        digest if valid_digest else "0" * 64, "--device", "cpu",
        "--budget-authorization", "unit-test", "--output-root", str(output),
    ])
    run, = output.iterdir()
    record = json.loads((run / "manifest.json").read_text())
    raw = json.loads((run / "raw.json").read_text())
    validate_record(record, json.loads(runner.SCHEMA.read_text()), run)
    assert raw["checkpoint_sha256"] == digest
    if valid_digest:
        assert exit_code == 0 and record["status"] == "completed"
        assert raw["tensor_count"] == 1 and raw["tensor_bytes"] == 16
        assert [p["phase"] for p in raw["phases"]] == ["storage_read", "deserialize"]
        assert all(m["measurement_kind"] == "software_measurement" for m in record["metrics"])
    else:
        assert exit_code == 1 and record["status"] == "failed"
        assert raw["error_type"] == "ValueError"
        assert "metrics" not in record
        assert [p["phase"] for p in raw["phases"]] == ["storage_read"]
    assert raw["gpu_allocated_peak_bytes"] is None
    assert str(checkpoint) not in json.dumps(record)
