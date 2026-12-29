"""CPU-only evidence workflow tests for the optional video runner."""
import importlib.util
import json
import sys
import types
from contextlib import nullcontext
from pathlib import Path

import pytest

from datapath_doctor.experiment_evidence import validate_record

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/research/run_video_generation.py"
SPEC = importlib.util.spec_from_file_location("video_generation_runner", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def fake_framework(monkeypatch):
    torch = types.ModuleType("torch")
    torch.__version__ = "test-torch"
    torch.version = types.SimpleNamespace(cuda="test-cuda")
    torch.float16 = "fp16"
    torch.inference_mode = nullcontext
    torch.Generator = lambda device: types.SimpleNamespace(manual_seed=lambda seed: "seeded")
    class Event:
        def __init__(self, enable_timing):
            self.enable_timing = enable_timing

        def record(self):
            pass

        def elapsed_time(self, other):
            return 500.0

    torch.cuda = types.SimpleNamespace(
        is_available=lambda: True, init=lambda: None,
        get_device_properties=lambda index: types.SimpleNamespace(total_memory=40_000_000_000),
        get_device_name=lambda index: "test GPU", device_count=lambda: 1,
        reset_peak_memory_stats=lambda index: None,
        synchronize=lambda index: None, max_memory_allocated=lambda index: 12345,
        Event=Event,
    )

    class Pipeline:
        def __init__(self):
            self.vae = types.SimpleNamespace(enable_slicing=lambda: None,
                                             enable_tiling=lambda: None)

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            return cls()

        def to(self, device):
            return self

        def __call__(self, prompt, num_frames, **kwargs):
            return types.SimpleNamespace(frames=[[object() for _ in range(num_frames)]])

    diffusers = types.ModuleType("diffusers")
    diffusers.__version__ = "test-diffusers"
    diffusers.CogVideoXPipeline = Pipeline
    utils = types.ModuleType("diffusers.utils")

    def export_to_video(frames, path, fps):
        Path(path).write_bytes(b"synthetic-video")

    utils.export_to_video = export_to_video
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    monkeypatch.setitem(sys.modules, "diffusers.utils", utils)


def test_video_runner_records_generation_and_video_artifact(tmp_path, monkeypatch):
    pytest.importorskip("jsonschema")
    fake_framework(monkeypatch)
    model_dir = tmp_path / "video-model"
    model_dir.mkdir()
    (model_dir / "model_index.json").write_text('{"_class_name":"test"}')
    nested = model_dir / "vae"
    nested.mkdir()
    (nested / "config.json").write_text('{}')
    monkeypatch.setattr(runner, "git", lambda *args: "a" * 40 if args[0] == "rev-parse" else "")
    output_root = tmp_path / "runs"
    assert runner.main([
        "--model-dir", str(model_dir), "--model", "public-video-test",
        "--model-revision", "fixed-test-revision", "--steps", "1", "--frames", "13",
        "--budget-authorization", "unit-test", "--output-root", str(output_root),
    ]) == 0
    run, = output_root.iterdir()
    record = json.loads((run / "manifest.json").read_text())
    raw = json.loads((run / "raw.json").read_text())
    validate_record(record, json.loads(runner.SCHEMA.read_text()), run)
    assert record["status"] == "completed"
    assert raw["frame_count"] == 13
    assert raw["video_bytes"] == len(b"synthetic-video")
    assert [event["phase"] for event in raw["cuda_event_durations"]] == [
        "host_to_device", "video_generation",
    ]
    assert all(event["device_execution_s"] == 0.5
               for event in raw["cuda_event_durations"])
    assert raw["lifecycle"]["model_ready_elapsed_s"] is not None
    assert raw["lifecycle"]["generation_start_elapsed_s"] is not None
    assert [item["path"] for item in raw["model_files"]] == ["model_index.json", "vae/config.json"]
    assert [item["role"] for item in record["artifacts"]] == ["raw_output", "other"]


@pytest.mark.parametrize("frames", [12, 14, 50])
def test_video_runner_rejects_unsupported_frame_count(tmp_path, frames):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model_index.json").write_text("{}")
    with pytest.raises(SystemExit):
        runner.main([
            "--model-dir", str(model_dir), "--model", "test", "--model-revision", "rev",
            "--frames", str(frames), "--budget-authorization", "test",
            "--output-root", str(tmp_path / "runs"),
        ])
