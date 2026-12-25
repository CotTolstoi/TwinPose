"""Skeleton-guided per-camera ROI pose tracker eliminating periodic YOLOX spikes."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from tracker_stage1.pose_estimator import (
    GPU_EXECUTION_PROVIDERS,
    POSE_MODES,
    configure_cuda_dlls,
    init_body_with_feet,
)

from .pose_batch import POSE_TTA_MODES, BatchedRTMPose


LOWER_BODY_JOINT_INDICES: tuple[int, ...] = (13, 14, 15, 16)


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
        lower_missing_frames: int = 3,
        height_shrink_ratio: float = 0.60,
        lower_redetect_cooldown: int = 15,
        pose_tta: str = "full",
    ) -> None:
        if mode not in POSE_MODES:
            raise ValueError(f"Unsupported pose mode {mode!r}; expected one of {POSE_MODES}")
        if pose_tta not in POSE_TTA_MODES:
            raise ValueError(f"Unsupported pose TTA mode {pose_tta!r}; expected one of {POSE_TTA_MODES}")
        if roi_min_joints < 3:
            raise ValueError(f"roi_min_joints must be >= 3, got {roi_min_joints}")
        if lower_missing_frames < 1:
            raise ValueError(f"lower_missing_frames must be >= 1, got {lower_missing_frames}")
        if not (0.0 <= height_shrink_ratio <= 1.0):
            raise ValueError(f"height_shrink_ratio must be in [0.0, 1.0], got {height_shrink_ratio}")
        if lower_redetect_cooldown < 0:
            raise ValueError(f"lower_redetect_cooldown must be >= 0, got {lower_redetect_cooldown}")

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
        self._model = init_body_with_feet(
            BodyWithFeet,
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
        self.lower_missing_frames = int(lower_missing_frames)
        self.height_shrink_ratio = float(height_shrink_ratio)
        self.lower_redetect_cooldown = int(lower_redetect_cooldown)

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
                "Verify onnxruntime-gpu[cuda,cudnn] is installed cleanly (or run install.ps1) "
                "and check that your NVIDIA driver is up to date (CUDA 13 support is required for ORT 1.32+), "
                "or explicitly pass --allow-cpu."
            )

        # Averaging extra crops is nearly free on a GPU but multiplies the cost on a CPU.
        self.pose_tta = pose_tta if pose_on_gpu else "off"
        self._pose_batch = BatchedRTMPose.from_model(self._model.pose_model, tta=self.pose_tta, roi_pad=self.roi_pad)

        self._cam_bboxes: dict[str, np.ndarray | None] = {}
        self._cam_frames: dict[str, int] = {}
        self._cam_missing_lower_frames: dict[str, int] = {}
        self._cam_ref_height: dict[str, float] = {}
        self._cam_redetect_cooldown: dict[str, int] = {}
        self._cam_force_next_yolox: dict[str, bool] = {}
        self.roi_hits: dict[str, int] = {}
        self.yolox_calls: dict[str, int] = {}
        self.forced_lower_redetects: dict[str, int] = {}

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
        self._cam_missing_lower_frames[camera_key] = 0
        self._cam_ref_height.pop(camera_key, None)
        self._cam_redetect_cooldown[camera_key] = 0
        self._cam_force_next_yolox[camera_key] = False

    def get_stats(self) -> dict[str, dict[str, float | int]]:
        stats: dict[str, dict[str, float | int]] = {}
        keys = (
            set(self.roi_hits.keys())
            | set(self.yolox_calls.keys())
            | set(self.forced_lower_redetects.keys())
        )
        for k in sorted(keys):
            hits = self.roi_hits.get(k, 0)
            yols = self.yolox_calls.get(k, 0)
            forced_lower = self.forced_lower_redetects.get(k, 0)
            total = hits + yols
            stats[k] = {
                "roi_hits": hits,
                "yolox_calls": yols,
                "roi_hit_rate": round(hits / total, 4) if total > 0 else 0.0,
                "forced_lower_redetects": forced_lower,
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

    def _estimate_poses(self, items: Sequence[tuple[np.ndarray, np.ndarray]]) -> list[tuple[np.ndarray, np.ndarray]]:
        if self._pose_batch is not None:
            return self._pose_batch(items)
        out = []
        for img, bbox in items:
            kpts, scores = self._model.pose_model(img, bboxes=[bbox.tolist()])
            out.append((kpts[0], scores[0]))
        return out

    def warmup(self, width: int, height: int, n_cameras: int = 2) -> None:
        """Run the pose network once per batch size used later, so the first live frames are not delayed."""
        img = np.zeros((height, width, 3), dtype=np.uint8)
        bbox = np.array([0.0, 0.0, float(width), float(height)], dtype=np.float32)
        for n in range(1, n_cameras + 1):
            for _ in range(3):
                self._estimate_poses([(img, bbox)] * n)

    def infer(
        self,
        img_bgr: np.ndarray,
        camera_key: str = "default",
        force_yolox: bool = False,
    ) -> RoiPose2DResult:
        """Run Halpe-26 pose inference using tracked ROI bbox when valid, else YOLOX."""
        return self.infer_batch({camera_key: img_bgr}, force_yolox=force_yolox)[camera_key]

    def infer_batch(
        self,
        images: Mapping[str, np.ndarray],
        force_yolox: bool = False,
    ) -> dict[str, RoiPose2DResult]:
        """Run all cameras through one network call; infer_ms is each camera's share of the total."""
        results: dict[str, RoiPose2DResult] = {}
        pending: list[tuple[str, np.ndarray, np.ndarray, bool, float]] = []
        for camera_key, img_bgr in images.items():
            t0 = time.perf_counter()
            bbox, used_yolox = self._select_roi(img_bgr, camera_key, force_yolox)
            select_ms = (time.perf_counter() - t0) * 1000.0
            if bbox is None:
                results[camera_key] = RoiPose2DResult(
                    keypoints=np.zeros((26, 2), dtype=np.float64),
                    scores=np.zeros((26,), dtype=np.float32),
                    bbox=None,
                    infer_ms=select_ms,
                    detected=False,
                    used_yolox=True,
                )
            else:
                pending.append((camera_key, img_bgr, bbox, used_yolox, select_ms))
        if not pending:
            return results

        t0 = time.perf_counter()
        poses = self._estimate_poses([(img, bbox) for _, img, bbox, _, _ in pending])
        share_ms = (time.perf_counter() - t0) * 1000.0 / len(pending)
        for (camera_key, img_bgr, bbox, used_yolox, select_ms), (kpts, scores) in zip(pending, poses):
            kpts_single = np.asarray(kpts, dtype=np.float64).reshape(26, 2)
            scores_single = np.asarray(scores, dtype=np.float32).reshape(26)
            detected = self._update_roi(img_bgr.shape, camera_key, kpts_single, scores_single, bbox, used_yolox)
            results[camera_key] = RoiPose2DResult(
                keypoints=kpts_single,
                scores=scores_single,
                bbox=bbox,
                infer_ms=select_ms + share_ms,
                detected=detected,
                used_yolox=used_yolox,
            )
        return results

    def _select_roi(
        self,
        img_bgr: np.ndarray,
        camera_key: str,
        force_yolox: bool,
    ) -> tuple[np.ndarray | None, bool]:
        """Return (bbox, used_yolox) for this frame, calling YOLOX only when the tracked ROI is not usable."""
        frame_idx = self._cam_frames.get(camera_key, 0)
        self._cam_frames[camera_key] = frame_idx + 1

        cooldown = self._cam_redetect_cooldown.get(camera_key, 0)
        if cooldown > 0:
            cooldown -= 1
        self._cam_redetect_cooldown[camera_key] = cooldown

        cached_bbox = self._cam_bboxes.get(camera_key)
        forced_lower = self._cam_force_next_yolox.get(camera_key, False)
        periodic_redetect = (
            self.redetect_interval > 0
            and frame_idx > 0
            and (frame_idx % self.redetect_interval == 0)
        )
        need_yolox = force_yolox or forced_lower or (cached_bbox is None) or periodic_redetect

        used_yolox = False
        if need_yolox:
            used_yolox = True
            self.yolox_calls[camera_key] = self.yolox_calls.get(camera_key, 0) + 1
            if forced_lower:
                self.forced_lower_redetects[camera_key] = (
                    self.forced_lower_redetects.get(camera_key, 0) + 1
                )
                self._cam_force_next_yolox[camera_key] = False
                self._cam_missing_lower_frames[camera_key] = 0
                cooldown = self.lower_redetect_cooldown
                self._cam_redetect_cooldown[camera_key] = cooldown
            raw_bboxes = self._model.det_model(img_bgr)
            bbox = self._select_primary_bbox(raw_bboxes)
            if bbox is None:
                self._cam_bboxes[camera_key] = None
        else:
            bbox = cached_bbox
            self.roi_hits[camera_key] = self.roi_hits.get(camera_key, 0) + 1

        return bbox, used_yolox

    def _update_roi(
        self,
        img_shape: tuple[int, ...],
        camera_key: str,
        kpts_single: np.ndarray,
        scores_single: np.ndarray,
        bbox: np.ndarray,
        used_yolox: bool,
    ) -> bool:
        """Derive the next frame's ROI from the new pose; returns False when the person is lost."""
        h, w = img_shape[:2]
        cooldown = self._cam_redetect_cooldown.get(camera_key, 0)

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

        if next_bbox is not None:
            lower_idx = list(LOWER_BODY_JOINT_INDICES)
            lower_scores = scores_single[lower_idx]
            lower_kpts = kpts_single[lower_idx]
            lower_visible = bool(
                np.any((lower_scores >= self.score_thresh) & np.all(np.isfinite(lower_kpts), axis=1))
            )

            if lower_visible:
                missing_lower = 0
                self._cam_missing_lower_frames[camera_key] = 0
            else:
                missing_lower = self._cam_missing_lower_frames.get(camera_key, 0) + 1
                self._cam_missing_lower_frames[camera_key] = missing_lower
                if missing_lower < self.lower_missing_frames:
                    next_bbox = next_bbox.copy()
                    next_bbox[3] = min(float(h), max(float(next_bbox[3]), float(bbox[3])))

            curr_h = float(next_bbox[3] - next_bbox[1])
            prev_ref_h = self._cam_ref_height.get(camera_key, 0.0)
            height_shrunk = (
                not used_yolox
                and self.height_shrink_ratio > 0.0
                and prev_ref_h > 0.0
                and curr_h < (self.height_shrink_ratio * prev_ref_h)
            )

            if lower_visible:
                if used_yolox or prev_ref_h <= 0.0:
                    self._cam_ref_height[camera_key] = curr_h
                elif not height_shrunk:
                    self._cam_ref_height[camera_key] = 0.85 * prev_ref_h + 0.15 * curr_h

            if (missing_lower >= self.lower_missing_frames or height_shrunk) and cooldown == 0:
                self._cam_force_next_yolox[camera_key] = True
        else:
            self._cam_missing_lower_frames[camera_key] = 0
            self._cam_force_next_yolox[camera_key] = False

        self._cam_bboxes[camera_key] = next_bbox
        return next_bbox is not None
