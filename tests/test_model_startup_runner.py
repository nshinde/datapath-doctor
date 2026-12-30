"""CPU-only software workflow tests for the full-model startup runner."""
import importlib.util
import json
import sys
import threading
import time
import types
from pathlib import Path
from contextlib import nullcontext

import pytest

from datapath_doctor.experiment_evidence import validate_record
from datapath_doctor.model_startup_analysis import summarize_startup_runs

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/research/run_model_startup.py"
SPEC = importlib.util.spec_from_file_location("model_startup_runner", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class Tensor:
    def __init__(self, shape):
        self.shape = shape

    def to(self, device):
        return self


def fake_framework(monkeypatch):
    torch = types.ModuleType("torch")
    torch.__version__ = "test-torch"
    torch.version = types.SimpleNamespace(cuda="test-cuda")
    torch.float16, torch.bfloat16 = "fp16", "bf16"
    torch.inference_mode = nullcontext
    class Event:
        def __init__(self, enable_timing):
            self.enable_timing = enable_timing

        def record(self):
            pass

        def elapsed_time(self, other):
            return 0.25

    torch.cuda = types.SimpleNamespace(
        is_available=lambda: True, init=lambda: None,
        get_device_properties=lambda index: types.SimpleNamespace(total_memory=40_000_000_000),
        get_device_name=lambda index: "test GPU", device_count=lambda: 1,
        reset_peak_memory_stats=lambda index: None,
        synchronize=lambda index: None,
        max_memory_allocated=lambda index: 4096,
        Event=Event,
    )

    class Tokenizer:
        eos_token_id = 0

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            return cls()

        def __call__(self, prompt, return_tensors):
            return {"input_ids": Tensor((1, 2))}

    class Model:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            return cls()

        def eval(self):
            return self

        def to(self, device):
            return self

        def generate(self, input_ids, **kwargs):
            return Tensor((1, input_ids.shape[-1] + 1))

    transformers = types.ModuleType("transformers")
    transformers.__version__ = "test-transformers"
    transformers.AutoTokenizer = Tokenizer
    transformers.AutoModelForCausalLM = Model
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)


def test_startup_runner_writes_verified_phases_and_one_token(tmp_path, monkeypatch):
    pytest.importorskip("jsonschema")
    fake_framework(monkeypatch)
    monkeypatch.setattr(runner, "proc_io_snapshot",
                        lambda: {"rchar": 100, "read_bytes": 0})
    monkeypatch.setattr(runner, "psi_total_snapshot", lambda path=None: 10)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"test"}')
    (model_dir / "weights.safetensors").write_bytes(b"public fixture")
    monkeypatch.setattr(runner, "git", lambda *args: "a" * 40 if args[0] == "rev-parse" else "")
    output_root = tmp_path / "runs"
    manifests = []
    marker = tmp_path / "model-load-started.marker"
    for index in range(3):
        previous_runs = set(output_root.iterdir()) if output_root.exists() else set()
        arguments = [
            "--model-dir", str(model_dir), "--model", "public-test-model",
            "--model-revision", "fixed-test-revision", "--budget-authorization", "unit-test",
            "--output-root", str(output_root),
        ]
        if index == 1:
            arguments.extend(["--model-load-start-marker", str(marker)])
        elif index == 2:
            release = tmp_path / "model-load-release.marker"
            arguments.extend(["--model-load-start-marker", str(marker),
                              "--model-load-release-marker", str(release),
                              "--model-load-sync-timeout-s", "1"])
            def release_after_start():
                deadline = time.monotonic() + 1
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(0.002)
                time.sleep(0.05)
                release.write_text("ready\n")
            releaser = threading.Thread(target=release_after_start)
            releaser.start()
        assert runner.main(arguments) == 0
        if index == 2:
            releaser.join(timeout=1)
            assert not releaser.is_alive()
        new_runs = set(output_root.iterdir()) - previous_runs
        assert len(new_runs) == 1
        run, = new_runs
        manifests.append(run / "manifest.json")
        record = json.loads(manifests[-1].read_text())
        raw = json.loads((run / "raw.json").read_text())
        validate_record(record, json.loads(runner.SCHEMA.read_text()), run)
        assert record["status"] == "completed"
        assert raw["output_tokens"] == 1
        assert raw["model_load_start_marker_written"] is (index > 0)
        if index > 0:
            assert marker.read_text() == "model_load_start\n"
        if index == 2:
            assert raw["model_load_release_wait_s"] >= 0.01
        assert raw["first_token_latency_s"] >= 0
        assert [event["phase"] for event in raw["cuda_event_durations"]] == [
            "host_to_device", "warmup", "first_token",
        ]
        assert all(event["device_execution_s"] == 0.00025
                   for event in raw["cuda_event_durations"])
        assert set(raw["phase_system_signals"]["model_load"]["process_io_delta"]) == {
            "rchar", "read_bytes",
        }
        assert "cpu_psi_some_total_delta_us" in raw["phase_system_signals"]["model_load"]
        assert [sample["phase"] for sample in raw["phases"]] == [
            "tokenizer_load", "model_load", "initialize", "host_to_device",
            "input_prepare", "warmup", "input_prepare", "first_token",
        ]
        assert len(raw["model_files"]) == 2
        assert str(model_dir) not in json.dumps(record)
    result = summarize_startup_runs(
        manifests, json.loads(runner.SCHEMA.read_text()), min_trials=3,
    )
    assert result["sample_count"] == 3
    assert result["phases"]["first_token_latency_end_to_end"]["count"] == 3


def test_proc_io_and_cpu_psi_parsers(tmp_path):
    io_path = tmp_path / "io"
    io_path.write_text("rchar: 123\nread_bytes: 4096\n")
    assert runner.proc_io_snapshot(io_path) == {"rchar": 123, "read_bytes": 4096}
    psi_path = tmp_path / "pressure"
    psi_path.write_text("some avg10=0.00 avg60=0.00 avg300=0.00 total=789\n"
                        "full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
    assert runner.psi_total_snapshot(psi_path) == 789


def test_startup_control_omits_diagnostic_instrumentation(tmp_path, monkeypatch):
    pytest.importorskip("jsonschema")
    fake_framework(monkeypatch)
    calls = {"io": 0, "psi": 0, "sched": 0, "cgroup": 0}
    monkeypatch.setattr(runner, "proc_io_snapshot",
                        lambda: calls.__setitem__("io", calls["io"] + 1))
    monkeypatch.setattr(runner, "psi_total_snapshot",
                        lambda path=None: calls.__setitem__("psi", calls["psi"] + 1))
    monkeypatch.setattr(runner, "process_schedstat_snapshot",
                        lambda: calls.__setitem__("sched", calls["sched"] + 1))
    monkeypatch.setattr(runner, "cgroup_memory_snapshot",
                        lambda: calls.__setitem__("cgroup", calls["cgroup"] + 1))
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"test"}')
    (model_dir / "weights.safetensors").write_bytes(b"public fixture")
    monkeypatch.setattr(runner, "git", lambda *args: "a" * 40 if args[0] == "rev-parse" else "")
    output = tmp_path / "runs"
    assert runner.main([
        "--model-dir", str(model_dir), "--model", "public-test-model",
        "--model-revision", "fixed-test-revision", "--budget-authorization", "unit-test",
        "--instrumentation-mode", "control", "--output-root", str(output),
    ]) == 0
    run, = list(output.iterdir())
    raw = json.loads((run / "raw.json").read_text())
    record = json.loads((run / "manifest.json").read_text())
    assert record["status"] == "completed"
    assert raw["output_tokens"] == 1
    assert raw["phases"] == []
    assert raw["phase_system_signals"] == {}
    assert raw["cuda_event_durations"] == []
    assert raw["gpu_allocated_peak_bytes"] is None
    assert calls == {"io": 0, "psi": 0, "sched": 0, "cgroup": 0}
