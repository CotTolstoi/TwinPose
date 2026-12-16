"""T-pose world alignment transforming OpenCV right-handed mm to Unity left-handed meters."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from tracker_stage1.calibration import CameraCalibration, backup_file

from .math_unity import normalize

# Halpe-26 joint indices
IDX_LEFT_SHOULDER = 5
IDX_RIGHT_SHOULDER = 6
IDX_LEFT_ELBOW = 7
IDX_RIGHT_ELBOW = 8
IDX_LEFT_WRIST = 9
IDX_RIGHT_WRIST = 10
IDX_LEFT_HIP = 11
IDX_RIGHT_HIP = 12
IDX_LEFT_KNEE = 13
IDX_RIGHT_KNEE = 14
IDX_LEFT_ANKLE = 15
IDX_RIGHT_ANKLE = 16
IDX_HEAD = 17
IDX_NECK = 18
IDX_HIP = 19
IDX_LEFT_BIG_TOE = 20
IDX_RIGHT_BIG_TOE = 21
IDX_LEFT_HEEL = 24
IDX_RIGHT_HEEL = 25

ANTHRO_BONE_PAIRS: dict[str, tuple[int, int]] = {
    "left_femur": (IDX_LEFT_HIP, IDX_LEFT_KNEE),
    "right_femur": (IDX_RIGHT_HIP, IDX_RIGHT_KNEE),
    "left_tibia": (IDX_LEFT_KNEE, IDX_LEFT_ANKLE),
    "right_tibia": (IDX_RIGHT_KNEE, IDX_RIGHT_ANKLE),
    "hip_width": (IDX_LEFT_HIP, IDX_RIGHT_HIP),
    "shoulder_width": (IDX_LEFT_SHOULDER, IDX_RIGHT_SHOULDER),
    "left_upper_arm": (IDX_LEFT_SHOULDER, IDX_LEFT_ELBOW),
    "right_upper_arm": (IDX_RIGHT_SHOULDER, IDX_RIGHT_ELBOW),
    "left_forearm": (IDX_LEFT_ELBOW, IDX_LEFT_WRIST),
    "right_forearm": (IDX_RIGHT_ELBOW, IDX_RIGHT_WRIST),
}


@dataclass(slots=True)
class WorldAlignment:
    """Rigid + scale transform from OpenCV world (mm) to Unity world (m)."""

    M_cv_to_unity: np.ndarray
    origin_cv_mm: np.ndarray
    scale_factor: float = 1.0
    sole_offset_mm: float = 20.0
    bone_lengths_m: dict[str, float] = field(default_factory=dict)
    bind_rotations: dict[str, list[list[float]]] = field(default_factory=dict)
    calibration_meta: dict[str, Any] = field(default_factory=dict)
    created_at_utc: str = ""

    def cv_to_unity(self, points_cv_mm: np.ndarray) -> np.ndarray:
        """Convert (..., 3) points from OpenCV world mm to Unity left-handed meters."""
        pts = np.asarray(points_cv_mm, dtype=np.float64)
        scale = float(self.scale_factor) / 1000.0
        shifted = pts - self.origin_cv_mm
        return (shifted @ self.M_cv_to_unity.T) * scale

    def unity_to_cv(self, points_unity_m: np.ndarray) -> np.ndarray:
        """Inverse transform from Unity meters back to OpenCV world mm."""
        pts = np.asarray(points_unity_m, dtype=np.float64)
        inv_scale = 1000.0 / max(1e-9, float(self.scale_factor))
        # M is orthogonal (M^-1 == M.T)
        return (pts * inv_scale) @ self.M_cv_to_unity + self.origin_cv_mm

    def save(self, path: str | Path, backup: bool = True) -> Path:
        target = Path(path)
        if backup and target.exists():
            backup_file(target)
        payload = {
            "schema_version": 1,
            "M_cv_to_unity": np.asarray(self.M_cv_to_unity, dtype=np.float64).tolist(),
            "origin_cv_mm": np.asarray(self.origin_cv_mm, dtype=np.float64).tolist(),
            "scale_factor": float(self.scale_factor),
            "sole_offset_mm": float(self.sole_offset_mm),
            "bone_lengths_m": {k: float(v) for k, v in self.bone_lengths_m.items()},
            "bind_rotations": self.bind_rotations,
            "calibration_meta": self.calibration_meta,
            "created_at_utc": self.created_at_utc or datetime.now(timezone.utc).isoformat(),
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(
        cls,
        path: str | Path,
        current_calibration_meta: dict[str, Any] | None = None,
    ) -> tuple[WorldAlignment, str | None]:
        src = Path(path)
        data = json.loads(src.read_text(encoding="utf-8"))
        M = np.asarray(data["M_cv_to_unity"], dtype=np.float64).reshape(3, 3)
        origin = np.asarray(data["origin_cv_mm"], dtype=np.float64).reshape(3)
        meta = dict(data.get("calibration_meta", {}))

        warning_msg: str | None = None
        if current_calibration_meta and meta:
            prev_sep = meta.get("separation_mm")
            curr_sep = current_calibration_meta.get("separation_mm")
            if prev_sep is not None and curr_sep is not None:
                if abs(float(prev_sep) - float(curr_sep)) > 5.0:
                    warning_msg = (
                        f"tpose_alignment.json calibration separation_mm={float(prev_sep):.1f} mm "
                        f"differs from calibration.toml ({float(curr_sep):.1f} mm); press 'T' to recalibrate."
                    )

        return (
            cls(
                M_cv_to_unity=M,
                origin_cv_mm=origin,
                scale_factor=float(data.get("scale_factor", 1.0)),
                sole_offset_mm=float(data.get("sole_offset_mm", 20.0)),
                bone_lengths_m={k: float(v) for k, v in data.get("bone_lengths_m", {}).items()},
                bind_rotations=dict(data.get("bind_rotations", {})),
                calibration_meta=meta,
                created_at_utc=str(data.get("created_at_utc", "")),
            ),
            warning_msg,
        )


def validate_alignment_sanity(
    alignment: WorldAlignment,
    cameras: Sequence[CameraCalibration],
) -> list[dict[str, Any]]:
    """Validate camera positions in aligned Unity world coordinates (e.g. under-floor check)."""
    warnings: list[dict[str, Any]] = []
    for idx, cam in enumerate(cameras):
        R = np.asarray(cam.R, dtype=np.float64).reshape(3, 3)
        tvec = np.asarray(cam.tvec, dtype=np.float64).reshape(3, 1)
        # calibration.py convention: X_cam = R @ X_world + tvec (mm) -> optical center = -R.T @ tvec.
        cam_cv_mm = (-R.T @ tvec).reshape(3)
        cam_unity_m = alignment.cv_to_unity(cam_cv_mm).reshape(3)
        cam_y = float(cam_unity_m[1])
        suffix = "a" if idx == 0 else ("b" if idx == 1 else str(idx))
        label = f"cam_{suffix} ({cam.name})"
        if math.isfinite(cam_y) and cam_y < 0.0:
            warnings.append(
                {
                    "code": "camera_under_floor",
                    "camera": label,
                    "camera_name": cam.name,
                    "camera_y_m": cam_y,
                    "camera_pos_unity_m": cam_unity_m.tolist(),
                    "message": (
                        f"{label}: camera optical center is below the aligned floor plane "
                        f"(y={cam_y:.3f} m < 0.000 m); check stereo extrinsics or recalibrate T-pose."
                    ),
                }
            )
    return warnings


def compute_tpose_alignment(
    samples_cv_mm: np.ndarray,
    samples_valid: np.ndarray,
    sole_offset_mm: float = 20.0,
    scale_factor: float = 1.0,
    calibration_meta: dict[str, Any] | None = None,
) -> WorldAlignment:
    """Compute OpenCV (mm) -> Unity (m) alignment from standing T-pose/neutral samples."""
    pts_seq = np.asarray(samples_cv_mm, dtype=np.float64)
    val_seq = np.asarray(samples_valid, dtype=bool)
    if pts_seq.ndim != 3 or pts_seq.shape[1:] != (26, 3):
        raise ValueError(f"Expected (T, 26, 3) points, got {pts_seq.shape}")

    median_pts = np.full((26, 3), np.nan, dtype=np.float64)
    joint_ok = np.zeros(26, dtype=bool)
    for j in range(26):
        mask = val_seq[:, j] & np.all(np.isfinite(pts_seq[:, j]), axis=1)
        if int(np.sum(mask)) >= max(1, min(3, pts_seq.shape[0])):
            median_pts[j] = np.median(pts_seq[mask, j], axis=0)
            joint_ok[j] = True

    if joint_ok[IDX_LEFT_SHOULDER] and joint_ok[IDX_RIGHT_SHOULDER]:
        mid_shoulders = 0.5 * (median_pts[IDX_LEFT_SHOULDER] + median_pts[IDX_RIGHT_SHOULDER])
    elif joint_ok[IDX_NECK]:
        mid_shoulders = median_pts[IDX_NECK]
    else:
        raise ValueError("T-pose calibration failed: shoulders/neck missing.")

    if joint_ok[IDX_LEFT_ANKLE] and joint_ok[IDX_RIGHT_ANKLE]:
        mid_ankles = 0.5 * (median_pts[IDX_LEFT_ANKLE] + median_pts[IDX_RIGHT_ANKLE])
    elif joint_ok[IDX_LEFT_ANKLE]:
        mid_ankles = median_pts[IDX_LEFT_ANKLE]
    elif joint_ok[IDX_RIGHT_ANKLE]:
        mid_ankles = median_pts[IDX_RIGHT_ANKLE]
    else:
        raise ValueError("T-pose calibration failed: ankles missing.")

    if joint_ok[IDX_LEFT_HIP] and joint_ok[IDX_RIGHT_HIP]:
        mid_hips = 0.5 * (median_pts[IDX_LEFT_HIP] + median_pts[IDX_RIGHT_HIP])
    elif joint_ok[IDX_HIP]:
        mid_hips = median_pts[IDX_HIP]
    else:
        raise ValueError("T-pose calibration failed: hips missing.")

    u_up = normalize(mid_shoulders - mid_ankles)

    right_candidates: list[np.ndarray] = []
    if joint_ok[IDX_LEFT_HIP] and joint_ok[IDX_RIGHT_HIP]:
        v_hip = median_pts[IDX_RIGHT_HIP] - median_pts[IDX_LEFT_HIP]
        v_hip_orth = v_hip - float(np.dot(v_hip, u_up)) * u_up
        if float(np.linalg.norm(v_hip_orth)) > 20.0:
            right_candidates.append(normalize(v_hip_orth))
    if joint_ok[IDX_LEFT_SHOULDER] and joint_ok[IDX_RIGHT_SHOULDER]:
        v_sh = median_pts[IDX_RIGHT_SHOULDER] - median_pts[IDX_LEFT_SHOULDER]
        v_sh_orth = v_sh - float(np.dot(v_sh, u_up)) * u_up
        if float(np.linalg.norm(v_sh_orth)) > 20.0:
            right_candidates.append(normalize(v_sh_orth))

    if not right_candidates:
        raise ValueError("T-pose calibration failed: cannot determine left-right body axis.")

    u_right_raw = np.mean(right_candidates, axis=0)
    u_right = normalize(u_right_raw - float(np.dot(u_right_raw, u_up)) * u_up)

    # In right-handed OpenCV world, anatomical forward = cross(up, right).
    u_forward = normalize(np.cross(u_up, u_right))
    u_right = normalize(np.cross(u_forward, u_up))

    M = np.vstack([u_right, u_up, u_forward])
    det_val = float(np.linalg.det(M))
    if abs(det_val + 1.0) > 1e-4:
        raise RuntimeError(f"Expected reflection matrix det(M) == -1.0, got {det_val:.6f}")

    foot_tip_indices = [
        idx
        for idx in (IDX_LEFT_HEEL, IDX_RIGHT_HEEL, IDX_LEFT_BIG_TOE, IDX_RIGHT_BIG_TOE)
        if joint_ok[idx]
    ]
    if foot_tip_indices:
        floor_proj = min(float(np.dot(median_pts[idx], u_up)) for idx in foot_tip_indices) - float(sole_offset_mm)
    else:
        floor_proj = float(np.dot(mid_ankles, u_up)) - 80.0

    hip_proj = float(np.dot(mid_hips, u_up))
    origin_cv_mm = mid_hips + (floor_proj - hip_proj) * u_up

    scale_m = float(scale_factor) / 1000.0
    bone_lengths_m: dict[str, float] = {}
    for name, (ia, ib) in ANTHRO_BONE_PAIRS.items():
        if joint_ok[ia] and joint_ok[ib]:
            bone_lengths_m[name] = float(np.linalg.norm(median_pts[ia] - median_pts[ib])) * scale_m

    bone_lengths_m["torso_height"] = float(np.linalg.norm(mid_shoulders - mid_hips)) * scale_m

    return WorldAlignment(
        M_cv_to_unity=M,
        origin_cv_mm=origin_cv_mm,
        scale_factor=float(scale_factor),
        sole_offset_mm=float(sole_offset_mm),
        bone_lengths_m=bone_lengths_m,
        bind_rotations={},
        calibration_meta=dict(calibration_meta or {}),
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )


class TposeCalibrator:
    """Interactive 3-second countdown + multi-frame median T-pose collector."""

    def __init__(
        self,
        countdown_s: float = 3.0,
        target_frames: int = 45,
        sole_offset_mm: float = 20.0,
        scale_factor: float = 1.0,
        calibration_meta: dict[str, Any] | None = None,
    ) -> None:
        self.countdown_s = float(countdown_s)
        self.target_frames = int(target_frames)
        self.sole_offset_mm = float(sole_offset_mm)
        self.scale_factor = float(scale_factor)
        self.calibration_meta = dict(calibration_meta or {})

        self._active = False
        self._start_ts = 0.0
        self._samples_pts: list[np.ndarray] = []
        self._samples_val: list[np.ndarray] = []
        self.last_error: str | None = None

    @property
    def is_active(self) -> bool:
        return self._active

    def start(self, now_s: float | None = None) -> None:
        self._active = True
        self._start_ts = time.perf_counter() if now_s is None else float(now_s)
        self._samples_pts.clear()
        self._samples_val.clear()
        self.last_error = None

    def cancel(self) -> None:
        self._active = False
        self._samples_pts.clear()
        self._samples_val.clear()

    def status_text(self, now_s: float | None = None) -> str:
        if not self._active:
            return ""
        t = time.perf_counter() if now_s is None else float(now_s)
        elapsed = t - self._start_ts
        if elapsed < self.countdown_s:
            rem = max(0.0, self.countdown_s - elapsed)
            return f"HOLD T-POSE IN {rem:.1f}s"
        return f"CAPTURING T-POSE ({len(self._samples_pts)}/{self.target_frames})"

    def step(
        self,
        points_cv_mm: np.ndarray,
        valid: np.ndarray,
        now_s: float | None = None,
    ) -> WorldAlignment | None:
        """Advance calibration; returns finished WorldAlignment when ready."""
        if not self._active:
            return None
        t = time.perf_counter() if now_s is None else float(now_s)
        if (t - self._start_ts) < self.countdown_s:
            return None

        self._samples_pts.append(np.asarray(points_cv_mm, dtype=np.float64).copy())
        self._samples_val.append(np.asarray(valid, dtype=bool).copy())

        if len(self._samples_pts) < self.target_frames:
            return None

        self._active = False
        try:
            return compute_tpose_alignment(
                np.stack(self._samples_pts, axis=0),
                np.stack(self._samples_val, axis=0),
                sole_offset_mm=self.sole_offset_mm,
                scale_factor=self.scale_factor,
                calibration_meta=self.calibration_meta,
            )
        except Exception as exc:
            self.last_error = str(exc)
            return None
