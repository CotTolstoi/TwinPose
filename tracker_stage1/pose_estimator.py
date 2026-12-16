"""GPU-accelerated Halpe-26 (RTMPose BodyWithFeet) 2D pose estimator."""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_DLL_DIR_HANDLES: list[object] = []
_CUDA_PRELOADED = False

GPU_EXECUTION_PROVIDERS = ("CUDAExecutionProvider", "TensorrtExecutionProvider")
POSE_MODES = ("lightweight", "balanced", "performance")


def configure_cuda_dlls() -> None:
    """Register NVIDIA pip DLL directories and preload CUDA/cuDNN DLLs for ORT on Windows."""
    global _CUDA_PRELOADED
    if _CUDA_PRELOADED:
        return

    import onnxruntime as ort

    if sys.platform == "win32":
        for sp in sys.path:
            nvidia_dir = Path(sp) / "nvidia"
            if not nvidia_dir.is_dir():
                continue
            for bin_dir in nvidia_dir.glob("**/bin"):
                if bin_dir.is_dir():
                    try:
                        _DLL_DIR_HANDLES.append(os.add_dll_directory(str(bin_dir)))
                    except OSError:
                        pass
                x64_dir = bin_dir / "x86_64"
                if x64_dir.is_dir():
                    try:
                        _DLL_DIR_HANDLES.append(os.add_dll_directory(str(x64_dir)))
                    except OSError:
                        pass

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            # Provider verification below will fail fast with exact diagnostics if CUDA fails.
            pass

    _CUDA_PRELOADED = True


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
        has_gpu_avail = any(p in available for p in GPU_EXECUTION_PROVIDERS)
        if not has_gpu_avail and not allow_cpu:
            raise RuntimeError(
                "No GPU execution provider is available in onnxruntime. "
                f"Available providers: {available}. "
                "Install onnxruntime-gpu and matching CUDA/cuDNN runtime packages, "
                "or pass --allow-cpu to run on CPU."
            )

        device = "cuda" if has_gpu_avail else "cpu"
        self._model = BodyWithFeet(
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
            raise RuntimeError(
                "ONNX Runtime silently fell back to CPUExecutionProvider instead of GPU!\n"
                f"  detector providers: {det_providers}\n"
                f"  pose providers:     {pose_providers}\n"
                f"  available:          {available}\n"
                "Verify NVIDIA CUDA/cuDNN DLLs match onnxruntime-gpu's CUDA version, "
                "or explicitly pass --allow-cpu."
            )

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
