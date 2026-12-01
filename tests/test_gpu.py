from types import SimpleNamespace

import pytest

from fn2mc import capture
from fn2mc.capture import CaptureSettings, create_pose_backend
from fn2mc.gpu import GPUUnavailable


def test_explicit_gpu_does_not_fall_back_to_cpu(monkeypatch):
    monkeypatch.setattr(capture, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(capture, "model_path", lambda _quality: "test.task")

    def unavailable(*_args):
        raise GPUUnavailable("GPU runtime unavailable")

    def unexpected_cpu(*_args):
        pytest.fail("Explicit GPU mode tried to use CPU")

    monkeypatch.setattr(capture, "WslPoseBackend", unavailable)
    monkeypatch.setattr(capture, "MediaPipeBackend", unexpected_cpu)
    with pytest.raises(GPUUnavailable, match="GPU runtime unavailable"):
        create_pose_backend(CaptureSettings(device="GPU"))


def test_auto_uses_cpu_when_configured_gpu_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(capture, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(capture, "model_path", lambda _quality: "test.task")
    ready = tmp_path / "renderer.txt"
    ready.touch()
    monkeypatch.setattr(capture, "READY", ready)
    cpu = SimpleNamespace(device="CPU")

    def unavailable(*_args):
        raise GPUUnavailable("GPU runtime unavailable")

    monkeypatch.setattr(capture, "WslPoseBackend", unavailable)
    monkeypatch.setattr(capture, "MediaPipeBackend", lambda *_args: cpu)
    actual = create_pose_backend(CaptureSettings(device="Auto"))
    assert actual is cpu
    assert "Auto switched to CPU" in actual.notice
