"""Tests for choosing CUDA, DirectML or CPU (no GPU or model files needed)."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from tracker_stage1 import pose_estimator as pe

CUDA, DML, CPU = "CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"


@pytest.fixture(autouse=True)
def _no_conflicting_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pe, "_ort_packages_besides_directml", lambda: [])


class _FakeSession:
    def __init__(self, batch: int | str = "batch", providers: tuple[str, ...] = (DML, CPU)) -> None:
        self.batch = batch
        self.providers = list(providers)
        self.seen: list[int] = []

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="input", shape=[self.batch, 3, 256, 192])]

    def get_outputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="simcc_x"), SimpleNamespace(name="simcc_y")]

    def get_providers(self) -> list[str]:
        return self.providers

    def run(self, _outputs: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.seen.append(len(feed["input"]))
        return [feed["input"]]


def _fake_rtmlib(settings: dict, body: object) -> dict[str, object]:
    base = SimpleNamespace(RTMLIB_SETTINGS={"onnxruntime": settings})
    return {
        "rtmlib": SimpleNamespace(BodyWithFeet=body),
        "rtmlib.tools": SimpleNamespace(base=base),
        "rtmlib.tools.base": base,
    }


def _fake_ort(
    created: list[tuple[_FakeSession, dict, list]], session_providers: tuple[str, ...] = (DML, CPU)
) -> SimpleNamespace:
    class _Options:
        def __init__(self) -> None:
            self.fixed: dict[str, int] = {}

        def add_free_dimension_override_by_name(self, name: str, value: int) -> None:
            self.fixed[name] = value

    def _session(_path: str, options: _Options, providers: list) -> _FakeSession:
        session = _FakeSession(providers=session_providers)
        created.append((session, options.fixed, providers))
        return session

    return SimpleNamespace(SessionOptions=_Options, InferenceSession=_session, get_available_providers=lambda: [DML, CPU])


@pytest.mark.parametrize(
    ("available", "device"),
    [([CUDA, CPU], "cuda"), (["TensorrtExecutionProvider", CUDA, CPU], "cuda"), ([DML, CPU], "dml")],
)
def test_select_device_follows_the_installed_build(available: list[str], device: str) -> None:
    assert pe.select_device(available) == device


def test_select_device_needs_permission_for_cpu() -> None:
    with pytest.raises(RuntimeError, match="No GPU execution provider") as err:
        pe.select_device([CPU])
    assert "onnxruntime-gpu" in str(err.value) and "install.ps1 -DirectML" in str(err.value)
    assert pe.select_device([CPU], allow_cpu=True) == "cpu"


def test_directml_refuses_a_mixed_environment_but_cuda_is_not_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pe, "_ort_packages_besides_directml", lambda: ["onnxruntime-gpu"])
    with pytest.raises(RuntimeError, match="shares this Python environment with onnxruntime-gpu"):
        pe.select_device([DML, CPU])
    assert pe.select_device([CUDA, CPU]) == "cuda"


def test_cpu_fallback_error_gives_vendor_specific_advice() -> None:
    cuda = str(pe.cpu_fallback_error("cuda", [CPU], [CPU], [CUDA, CPU]))
    dml = str(pe.cpu_fallback_error("dml", [CPU], [CPU], [DML, CPU]))
    assert "CUDA 13" in cuda and "DirectX" not in cuda
    assert "DirectX 12" in dml and "CUDA" not in dml
    assert all("silently fell back" in msg and "--allow-cpu" in msg for msg in (cuda, dml))


def test_cuda_init_passes_through_and_leaves_rtmlib_alone() -> None:
    settings = {"cuda": CUDA}
    body = mock.MagicMock()
    with mock.patch.dict(sys.modules, _fake_rtmlib(settings, body)):
        model = pe.init_body_with_feet(body, mode="balanced", device="cuda")
    assert model is body.return_value
    body.assert_called_once_with(to_openpose=False, mode="balanced", backend="onnxruntime", device="cuda")
    assert settings == {"cuda": CUDA}


def test_directml_keeps_one_session_per_batch_size() -> None:
    settings: dict = {}
    pose = SimpleNamespace(session=_FakeSession(), onnx_model="pose.onnx")
    det_session = _FakeSession(batch=1)
    body = mock.MagicMock(return_value=SimpleNamespace(pose_model=pose, det_model=SimpleNamespace(session=det_session)))
    created: list = []
    with mock.patch.dict(sys.modules, {**_fake_rtmlib(settings, body), "onnxruntime": _fake_ort(created)}):
        estimator = pe.Halpe26PoseEstimator()
        for n in (8, 4, 8, 4, 8):
            out = pose.session.run(None, {"input": np.zeros((n, 3, 4, 4), dtype=np.float32)})
            assert len(out[0]) == n
    assert body.call_args.kwargs["device"] == "dml"
    assert settings["dml"][0] == DML
    assert estimator.primary_gpu_provider == DML
    assert [(s.seen, fixed) for s, fixed, _ in created] == [([8, 8, 8], {"batch": 8}), ([4, 4], {"batch": 4})]
    assert all(providers == [settings["dml"]] for _, _, providers in created)
    assert pose.session.get_inputs()[0].shape[0] == "batch"  # BatchedRTMPose must still see a dynamic batch
    assert estimator._model.det_model.session is det_session


def test_directml_reports_cpu_fallback() -> None:
    session = _FakeSession(providers=(CPU,))
    model = SimpleNamespace(session=session, onnx_model="x.onnx")
    body = mock.MagicMock(return_value=SimpleNamespace(pose_model=model, det_model=model))
    with mock.patch.dict(sys.modules, {**_fake_rtmlib({}, body), "onnxruntime": _fake_ort([])}):
        with pytest.raises(RuntimeError, match="DirectX 12"):
            pe.Halpe26PoseEstimator()
        assert pe.Halpe26PoseEstimator(allow_cpu=True).primary_gpu_provider == CPU
    assert model.session is session


def test_directml_batch_session_must_stay_on_the_gpu() -> None:
    sessions = pe.DmlBatchSessions(_FakeSession(), "pose.onnx")
    with mock.patch.dict(sys.modules, {"onnxruntime": _fake_ort([], session_providers=(CPU,))}):
        with pytest.raises(RuntimeError, match="batch size 8"):
            sessions.run(None, {"input": np.zeros((8, 3, 4, 4), dtype=np.float32)})


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_light_mode_takes_only_the_detector_from_lightweight(device: str) -> None:
    class Body:
        MODE = {"lightweight": {"det": "tiny.zip", "det_input_size": (416, 416), "pose": "s.zip"}}

        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    light = pe.init_body_with_feet(Body, mode="light", device=device).kwargs
    assert (light["mode"], light["det"], light["det_input_size"]) == ("balanced", "tiny.zip", (416, 416))
    assert "pose" not in light
    assert "det" not in pe.init_body_with_feet(Body, mode="balanced", device=device).kwargs
