"""Skeleton-guided per-camera ROI pose tracker eliminating periodic YOLOX spikes."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from tracker_stage1.pose_estimator import (
    GPU_EXECUTION_PROVIDERS,
    POSE_MODES,
    configure_cuda_dlls,
)


@dataclass(slots=True)
class RoiPose2DResult:
    """Single-person 2D Halpe-26 pose output with ROI/YOLOX provenance."""

    keypoints: np.ndarray
    scores: np.ndarray
    bbox: np.ndarray | None
    infer_ms: float
    detected: bool
    used_yolox: bool


def compute_roi_bbox_from_keypoints(
    keypoints: np.ndarray,
    scores: np.ndarray,
    img_w: int,
    img_h: int,
    score_thresh: float = 0.30,
    min_joints: int = 6,
    pad_ratio: float = 0.30,
    prev_bbox: np.ndarray | None = None,
    vel_blend: float = 0.25,
) -> np.ndarray | None:
    """Derive a clamped [x1, y1, x2, y2] ROI bbox from confident Halpe-26 keypoints."""
    kpts = np.asarray(keypoints, dtype=np.float64).reshape(-1, 2)
    sc = np.asarray(scores, dtype=np.float64).reshape(-1)

    good_mask = (sc >= score_thresh) & np.all(np.isfinite(kpts), axis=1)
    if int(np.sum(good_mask)) < min_joints:
        return None

    gx = kpts[good_mask, 0]
    gy = kpts[good_mask, 1]
    min_x, max_x = float(np.min(gx)), float(np.max(gx))
    min_y, max_y = float(np.min(gy)), float(np.max(gy))

    span_w = max(40.0, max_x - min_x)
    span_h = max(40.0, max_y - min_y)
    pad_x = max(24.0, span_w * pad_ratio)
    pad_y = max(24.0, span_h * pad_ratio)

    x1 = min_x - pad_x
    y1 = min_y - pad_y
    x2 = max_x + pad_x
    y2 = max_y + pad_y

    if prev_bbox is not None and vel_blend > 0.0:
        pb = np.asarray(prev_bbox, dtype=np.float64).reshape(4)
        prev_cx = 0.5 * (pb[0] + pb[2])
        prev_cy = 0.5 * (pb[1] + pb[3])
        curr_cx = 0.5 * (x1 + x2)
        curr_cy = 0.5 * (y1 + y2)
        dx = float(np.clip((curr_cx - prev_cx) * vel_blend, -40.0, 40.0))
        dy = float(np.clip((curr_cy - prev_cy) * vel_blend, -40.0, 40.0))
        x1 += dx
        x2 += dx
        y1 += dy
        y2 += dy

    x1 = max(0.0, x1)
    y1 = max(0.0, y1)
    x2 = min(float(img_w), x2)
    y2 = min(float(img_h), y2)

    bw = x2 - x1
    bh = y2 - y1
    if bw < 24.0 or bh < 24.0 or (bw * bh) < (0.001 * float(img_w) * float(img_h)):
        return None

    return np.array([x1, y1, x2, y2], dtype=np.float32)


class RoiPoseTracker:
    """Wrapper over rtmlib BodyWithFeet running RTMPose-only on tracked ROIs."""

    def __init__(
        self,
        mode: str = "balanced",
        roi_pad: float = 0.30,
        roi_min_joints: int = 6,
        redetect_interval: int = 0,
        score_thresh: float = 0.30,
        allow_cpu: bool = False,
    ) -> None:
        if mode not in POSE_MODES:
            raise ValueError(f"Unsupported pose mode {mode!r}; expected one of {POSE_MODES}")
        if roi_min_joints < 3:
            raise ValueError(f"roi_min_joints must be >= 3, got {roi_min_joints}")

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
        self.roi_pad = float(roi_pad)
        self.roi_min_joints = int(roi_min_joints)
        self.redetect_interval = int(redetect_interval)
        self.score_thresh = float(score_thresh)
        self.allow_cpu = bool(allow_cpu)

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
                f"  available:          {available}"
            )

        self._cam_bboxes: dict[str, np.ndarray | None] = {}
        self._cam_frames: dict[str, int] = {}
        self.roi_hits: dict[str, int] = {}
        self.yolox_calls: dict[str, int] = {}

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

    def reset_camera(self, camera_key: str) -> None:
        self._cam_bboxes[camera_key] = None
        self._cam_frames[camera_key] = 0

    def get_stats(self) -> dict[str, dict[str, float | int]]:
        stats: dict[str, dict[str, float | int]] = {}
        keys = set(self.roi_hits.keys()) | set(self.yolox_calls.keys())
        for k in sorted(keys):
            hits = self.roi_hits.get(k, 0)
            yols = self.yolox_calls.get(k, 0)
            total = hits + yols
            stats[k] = {
                "roi_hits": hits,
                "yolox_calls": yols,
                "roi_hit_rate": round(hits / total, 4) if total > 0 else 0.0,
            }
        return stats

    @staticmethod
    def _select_primary_bbox(bboxes: np.ndarray | list) -> np.ndarray | None:
        if bboxes is None or len(bboxes) == 0:
            return None
        arr = np.asarray(bboxes, dtype=np.float32).reshape(-1, 4)
        areas = np.maximum(0.0, arr[:, 2] - arr[:, 0]) * np.maximum(0.0, arr[:, 3] - arr[:, 1])
        best_idx = int(np.argmax(areas))
        if areas[best_idx] <= 0.0:
            return None
        return arr[best_idx]

    def infer(
        self,
        img_bgr: np.ndarray,
        camera_key: str = "default",
        force_yolox: bool = False,
    ) -> RoiPose2DResult:
        """Run Halpe-26 pose inference using tracked ROI bbox when valid, else YOLOX."""
        t0 = time.perf_counter()
        h, w = img_bgr.shape[:2]
        frame_idx = self._cam_frames.get(camera_key, 0)
        self._cam_frames[camera_key] = frame_idx + 1

        cached_bbox = self._cam_bboxes.get(camera_key)
        periodic_redetect = self.redetect_interval > 0 and (frame_idx % self.redetect_interval == 0)
        need_yolox = force_yolox or (cached_bbox is None) or periodic_redetect

        used_yolox = False
        if need_yolox:
            used_yolox = True
            self.yolox_calls[camera_key] = self.yolox_calls.get(camera_key, 0) + 1
            raw_bboxes = self._model.det_model(img_bgr)
            bbox = self._select_primary_bbox(raw_bboxes)
            if bbox is None:
                self._cam_bboxes[camera_key] = None
                return RoiPose2DResult(
                    keypoints=np.zeros((26, 2), dtype=np.float64),
                    scores=np.zeros((26,), dtype=np.float32),
                    bbox=None,
                    infer_ms=(time.perf_counter() - t0) * 1000.0,
                    detected=False,
                    used_yolox=True,
                )
        else:
            bbox = cached_bbox
            self.roi_hits[camera_key] = self.roi_hits.get(camera_key, 0) + 1

        kpts, scores = self._model.pose_model(img_bgr, bboxes=[bbox.tolist()])
        kpts_single = np.asarray(kpts[0], dtype=np.float64).reshape(26, 2)
        scores_single = np.asarray(scores[0], dtype=np.float32).reshape(26)

        next_bbox = compute_roi_bbox_from_keypoints(
            kpts_single,
            scores_single,
            img_w=w,
            img_h=h,
            score_thresh=self.score_thresh,
            min_joints=self.roi_min_joints,
            pad_ratio=self.roi_pad,
            prev_bbox=bbox if not used_yolox else None,
        )
        self._cam_bboxes[camera_key] = next_bbox

        infer_ms = (time.perf_counter() - t0) * 1000.0
        return RoiPose2DResult(
            keypoints=kpts_single,
            scores=scores_single,
            bbox=bbox,
            infer_ms=infer_ms,
            detected=next_bbox is not None,
            used_yolox=used_yolox,
        )
