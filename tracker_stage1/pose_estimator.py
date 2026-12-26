"""GPU-accelerated Halpe-26 (RTMPose BodyWithFeet) 2D pose estimator."""

from __future__ import annotations

import importlib.metadata
import os
import ssl
import sys
import time
import urllib.error
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

_DLL_DIR_HANDLES: list[object] = []
_CUDA_PRELOADED = False

NVIDIA_EXECUTION_PROVIDERS = ("CUDAExecutionProvider", "TensorrtExecutionProvider")
DML_EXECUTION_PROVIDER = "DmlExecutionProvider"  # AMD / Intel GPUs through DirectX 12
GPU_EXECUTION_PROVIDERS = (*NVIDIA_EXECUTION_PROVIDERS, DML_EXECUTION_PROVIDER)
POSE_MODES = ("lightweight", "light", "balanced", "performance")  # light: the small detector with the balanced pose model


def configure_cuda_dlls() -> None:
    """Register NVIDIA pip DLL directories and preload CUDA/cuDNN DLLs for ORT on Windows."""
    global _CUDA_PRELOADED
    if _CUDA_PRELOADED:
        return

    import onnxruntime as ort

    if sys.platform == "win32":
        discovered_dirs: list[str] = []
        seen_dirs: set[str] = set()
        for sp in sys.path:
            nvidia_dir = Path(sp) / "nvidia"
            if not nvidia_dir.is_dir():
                continue
            for bin_dir in nvidia_dir.glob("**/bin"):
                for candidate in (bin_dir, bin_dir / "x64", bin_dir / "x86_64"):
                    if candidate.is_dir():
                        dir_str = str(candidate)
                        norm_key = os.path.normcase(os.path.normpath(dir_str))
                        if norm_key not in seen_dirs:
                            seen_dirs.add(norm_key)
                            discovered_dirs.append(dir_str)
                        try:
                            _DLL_DIR_HANDLES.append(os.add_dll_directory(dir_str))
                        except OSError:
                            pass

        if discovered_dirs:
            current_path = os.environ.get("PATH", "")
            current_parts = [p for p in current_path.split(os.pathsep) if p]
            existing_norm = {
                os.path.normcase(os.path.normpath(p)) for p in current_parts
            }
            prepend_parts = [
                d
                for d in discovered_dirs
                if os.path.normcase(os.path.normpath(d)) not in existing_norm
            ]
            if prepend_parts:
                os.environ["PATH"] = os.pathsep.join(prepend_parts + current_parts)

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            # Provider verification below will fail fast with exact diagnostics if CUDA fails.
            pass

    _CUDA_PRELOADED = True


def _ort_packages_besides_directml() -> list[str]:
    """Return installed onnxruntime builds that overwrite onnxruntime-directml's files."""
    found = []
    for name in ("onnxruntime", "onnxruntime-gpu"):
        try:
            importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        found.append(name)
    return found


def select_device(available: Sequence[str], allow_cpu: bool = False) -> str:
    """Pick the rtmlib device for the installed onnxruntime build: CUDA first, then DirectML, then CPU."""
    if any(p in available for p in NVIDIA_EXECUTION_PROVIDERS):
        return "cuda"
    if DML_EXECUTION_PROVIDER in available:
        conflicts = _ort_packages_besides_directml()
        if conflicts:
            raise RuntimeError(
                f"onnxruntime-directml shares this Python environment with {', '.join(conflicts)}. "
                "These packages overwrite each other's files, so only one may be installed. "
                "NVIDIA: run install.ps1. AMD/Intel: run install.ps1 -DirectML, which uses its own environment."
            )
        return "dml"
    if not allow_cpu:
        raise RuntimeError(
            "No GPU execution provider is available in onnxruntime. "
            f"Available providers: {list(available)}. "
            "Install onnxruntime-gpu and matching CUDA/cuDNN runtime packages, "
            "or run install.ps1 -DirectML for an AMD/Intel GPU, "
            "or pass --allow-cpu to run on CPU."
        )
    return "cpu"


def cpu_fallback_error(
    device: str,
    det_providers: Sequence[str],
    pose_providers: Sequence[str],
    available: Sequence[str],
) -> RuntimeError:
    """Build the error for a session that was asked to run on a GPU but ended up on the CPU."""
    if device == "dml":
        hint = (
            "DirectML could not use a GPU. Check that the graphics card supports DirectX 12 "
            "and that its AMD/Intel driver is up to date, re-run install.ps1 -DirectML, "
        )
    else:
        hint = (
            "Verify onnxruntime-gpu[cuda,cudnn] is installed cleanly (or run install.ps1) "
            "and check that your NVIDIA driver is up to date (CUDA 13 support is required for ORT 1.32+), "
        )
    return RuntimeError(
        "ONNX Runtime silently fell back to CPUExecutionProvider instead of GPU!\n"
        f"  detector providers: {det_providers}\n"
        f"  pose providers:     {pose_providers}\n"
        f"  available:          {available}\n"
        f"{hint}or explicitly pass --allow-cpu."
    )


# On laptops with two GPUs the default adapter is usually the integrated one.
_DML_PROVIDER = (DML_EXECUTION_PROVIDER, {"performance_preference": "high_performance"})


class DmlBatchSessions:
    """Stands in for one InferenceSession with a dynamic batch, keeping a DirectML session per batch size.

    A DirectML session is compiled for the first batch size it runs; every later run with another size
    is compiled again and takes over 100 ms instead of about 10 ms.
    """

    def __init__(self, session: Any, model_path: str) -> None:
        self._model_path = model_path
        self._inputs = session.get_inputs()
        self._outputs = session.get_outputs()
        self._providers = session.get_providers()
        self._by_batch: dict[int, Any] = {}

    def get_inputs(self) -> list[Any]:
        return self._inputs

    def get_outputs(self) -> list[Any]:
        return self._outputs

    def get_providers(self) -> list[str]:
        return self._providers

    def run(self, output_names: Sequence[str] | None, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        batch = len(feed[self._inputs[0].name])
        session = self._by_batch.get(batch)
        if session is None:
            session = self._by_batch[batch] = self._create(batch)
        return session.run(output_names, feed)

    def _create(self, batch: int) -> Any:
        import onnxruntime as ort

        options = ort.SessionOptions()
        batch_dim = self._inputs[0].shape[0]
        if isinstance(batch_dim, str):
            options.add_free_dimension_override_by_name(batch_dim, batch)
        session = ort.InferenceSession(self._model_path, options, providers=[_DML_PROVIDER])
        if DML_EXECUTION_PROVIDER not in session.get_providers():
            raise RuntimeError(
                f"DirectML could not load the pose model for batch size {batch} (see the error above); "
                "the graphics card may be out of memory."
            )
        return session


def _init_dml_model(body_cls: Any, **kwargs: Any) -> Any:
    from rtmlib.tools.base import RTMLIB_SETTINGS

    # rtmlib only knows CUDA, ROCm and CoreML by name.
    RTMLIB_SETTINGS["onnxruntime"]["dml"] = _DML_PROVIDER
    model = body_cls(**kwargs)
    pose = model.pose_model
    if DML_EXECUTION_PROVIDER in pose.session.get_providers() and not isinstance(
        pose.session.get_inputs()[0].shape[0], int
    ):
        pose.session = DmlBatchSessions(pose.session, pose.onnx_model)
    return model


def init_body_with_feet(
    body_cls: Any,
    *,
    mode: str,
    device: str,
    backend: str = "onnxruntime",
    to_openpose: bool = False,
) -> Any:
    """Instantiate rtmlib BodyWithFeet with user-friendly network/SSL download errors."""
    create = partial(_init_dml_model, body_cls) if device == "dml" else body_cls
    if mode == "light":
        small = body_cls.MODE["lightweight"]
        create = partial(create, det=small["det"], det_input_size=small["det_input_size"])
        mode = "balanced"
    try:
        return create(
            to_openpose=to_openpose,
            mode=mode,
            backend=backend,
            device=device,
        )
    except (urllib.error.URLError, ssl.SSLError) as exc:
        raise RuntimeError(
            "Failed to download pose models from huggingface.co due to an SSL/network error: "
            f"{exc}. "
            "Model downloads from huggingface.co may be blocked by antivirus HTTPS inspection "
            "(e.g. Kaspersky) or by a proxy/firewall. Add an exception for huggingface.co "
            "or temporarily disable HTTPS scanning and retry."
        ) from exc


@dataclass(slots=True)
class Pose2DResult:
    """Single-person 2D Halpe-26 pose output in image pixel coordinates."""

    keypoints: np.ndarray
    scores: np.ndarray
    bbox: np.ndarray | None
    infer_ms: float
    detected: bool


class Halpe26PoseEstimator:
    """Wrapper around rtmlib BodyWithFeet enforcing real GPU execution."""

    def __init__(
        self,
        mode: str = "balanced",
        det_interval: int = 1,
        allow_cpu: bool = False,
    ) -> None:
        if mode not in POSE_MODES:
            raise ValueError(f"Unsupported pose mode {mode!r}; expected one of {POSE_MODES}")
        if det_interval < 1:
            raise ValueError(f"det_interval must be >= 1, got {det_interval}")

        configure_cuda_dlls()
        import onnxruntime as ort
        from rtmlib import BodyWithFeet

        available = ort.get_available_providers()
        device = select_device(available, allow_cpu)
        self._model = init_body_with_feet(
            BodyWithFeet,
            to_openpose=False,
            mode=mode,
            backend="onnxruntime",
            device=device,
        )
        self.mode = mode
        self.det_interval = det_interval
        self.allow_cpu = allow_cpu

        det_providers = list(self._model.det_model.session.get_providers())
        pose_providers = list(self._model.pose_model.session.get_providers())
        self._active_providers = {
            "detector": det_providers,
            "pose": pose_providers,
        }

        det_on_gpu = any(p in det_providers for p in GPU_EXECUTION_PROVIDERS)
        pose_on_gpu = any(p in pose_providers for p in GPU_EXECUTION_PROVIDERS)
        if (not det_on_gpu or not pose_on_gpu) and not allow_cpu:
            raise cpu_fallback_error(device, det_providers, pose_providers, available)

        self._cam_counters: dict[str, int] = {}
        self._cam_bboxes: dict[str, np.ndarray | None] = {}

    @property
    def active_providers(self) -> dict[str, list[str]]:
        return {
            "detector": list(self._active_providers["detector"]),
            "pose": list(self._active_providers["pose"]),
        }

    @property
    def primary_gpu_provider(self) -> str:
        for prov in self._active_providers["pose"]:
            if prov in GPU_EXECUTION_PROVIDERS:
                return prov
        return self._active_providers["pose"][0] if self._active_providers["pose"] else "unknown"

    @staticmethod
    def _select_primary_bbox(bboxes: np.ndarray | list) -> np.ndarray | None:
        if bboxes is None or len(bboxes) == 0:
            return None
        arr = np.asarray(bboxes, dtype=np.float32).reshape(-1, 4)
        areas = np.maximum(0.0, arr[:, 2] - arr[:, 0]) * np.maximum(0.0, arr[:, 3] - arr[:, 1])
        best_idx = int(np.argmax(areas))
        return arr[best_idx]

    @staticmethod
    def _expand_bbox(bbox: np.ndarray, width: int, height: int, margin: float = 0.15) -> np.ndarray:
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        dx = bw * margin * 0.5
        dy = bh * margin * 0.5
        return np.array(
            [
                max(0.0, x1 - dx),
                max(0.0, y1 - dy),
                min(float(width), x2 + dx),
                min(float(height), y2 + dy),
            ],
            dtype=np.float32,
        )

    def infer(self, img_bgr: np.ndarray, camera_key: str = "default") -> Pose2DResult:
        """Run Halpe-26 detection + pose estimation on a single BGR frame."""
        t0 = time.perf_counter()
        count = self._cam_counters.get(camera_key, 0)
        cached_bbox = self._cam_bboxes.get(camera_key)
        run_det = (cached_bbox is None) or (count % self.det_interval == 0)
        self._cam_counters[camera_key] = count + 1

        h, w = img_bgr.shape[:2]
        if run_det:
            raw_bboxes = self._model.det_model(img_bgr)
            bbox = self._select_primary_bbox(raw_bboxes)
            if bbox is None:
                self._cam_bboxes[camera_key] = None
                return Pose2DResult(
                    keypoints=np.zeros((26, 2), dtype=np.float64),
                    scores=np.zeros((26,), dtype=np.float32),
                    bbox=None,
                    infer_ms=(time.perf_counter() - t0) * 1000.0,
                    detected=False,
                )
        else:
            bbox = self._expand_bbox(cached_bbox, w, h, margin=0.15)

        kpts, scores = self._model.pose_model(img_bgr, bboxes=[bbox.tolist()])
        kpts_single = np.asarray(kpts[0], dtype=np.float64).reshape(26, 2)
        scores_single = np.asarray(scores[0], dtype=np.float32).reshape(26)

        if self.det_interval > 1:
            good_mask = scores_single >= 0.35
            if int(np.sum(good_mask)) >= 5:
                gx = kpts_single[good_mask, 0]
                gy = kpts_single[good_mask, 1]
                pad_x = max(24.0, (float(np.max(gx) - np.min(gx))) * 0.20)
                pad_y = max(24.0, (float(np.max(gy) - np.min(gy))) * 0.20)
                self._cam_bboxes[camera_key] = np.array(
                    [
                        max(0.0, float(np.min(gx)) - pad_x),
                        max(0.0, float(np.min(gy)) - pad_y),
                        min(float(w), float(np.max(gx)) + pad_x),
                        min(float(h), float(np.max(gy)) + pad_y),
                    ],
                    dtype=np.float32,
                )
            else:
                self._cam_bboxes[camera_key] = None
        else:
            self._cam_bboxes[camera_key] = bbox

        infer_ms = (time.perf_counter() - t0) * 1000.0
        return Pose2DResult(
            keypoints=kpts_single,
            scores=scores_single,
            bbox=bbox,
            infer_ms=infer_ms,
            detected=True,
        )
