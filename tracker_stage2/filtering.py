"""Kinematic outlier gating, parent-relative occlusion hold, One Euro 3D, and quaternion SLERP."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .math_unity import normalize, quat_slerp

CORE_JOINT_INDICES = frozenset({0, 1, 2, 3, 4, 5, 6, 11, 12, 17, 18, 19})
LEG_CHAIN_JOINTS = frozenset({13, 14, 15, 16})
FOOT_JOINTS: tuple[int, ...] = (20, 21, 22, 23, 24, 25)
SINGLE_VIEW_CHILD_JOINTS: tuple[int, ...] = (7, 8, 9, 10, 13, 14, 15, 16) + FOOT_JOINTS
TORSO_WIDTH_PAIRS: tuple[tuple[int, int, str], ...] = (
    (5, 6, "shoulder_width"),
    (11, 12, "hip_width"),
)

SYMMETRIC_WIDTH_CONSTRAINTS: tuple[tuple[int, int, str], ...] = (
    (11, 12, "hip_width"),
    (5, 6, "shoulder_width"),
)

HIERARCHICAL_BONE_CONSTRAINTS: tuple[tuple[int, int, str], ...] = (
    (11, 13, "left_femur"),
    (13, 15, "left_tibia"),
    (12, 14, "right_femur"),
    (14, 16, "right_tibia"),
    (5, 7, "left_upper_arm"),
    (7, 9, "left_forearm"),
    (6, 8, "right_upper_arm"),
    (8, 10, "right_forearm"),
)

# (parent_idx, child_idx, bone_name_in_alignment)
GATE_BONE_PARENTS: tuple[tuple[int, int, str], ...] = (
    (11, 13, "left_femur"),
    (12, 14, "right_femur"),
    (13, 15, "left_tibia"),
    (14, 16, "right_tibia"),
    (5, 7, "left_upper_arm"),
    (6, 8, "right_upper_arm"),
    (7, 9, "left_forearm"),
    (8, 10, "right_forearm"),
)

# Extended parent map including foot tips anchored to ankles for parent-relative hold.
EXTENDED_PARENTS: dict[int, tuple[int, str | None]] = {
    13: (11, "left_femur"),
    14: (12, "right_femur"),
    15: (13, "left_tibia"),
    16: (14, "right_tibia"),
    7: (5, "left_upper_arm"),
    8: (6, "right_upper_arm"),
    9: (7, "left_forearm"),
    10: (8, "right_forearm"),
    20: (15, None),
    22: (15, None),
    24: (15, None),
    21: (16, None),
    23: (16, None),
    25: (16, None),
}

CONTRALATERAL_LOWER_LIMB: dict[int, int] = {
    13: 14,
    14: 13,
    15: 16,
    16: 15,
}

# Parents always precede children so gating, projection, and parent-relative holds are order-consistent.
KINEMATIC_EVAL_ORDER: tuple[int, ...] = (
    0, 1, 2, 3, 4,
    5, 6, 7, 8, 9, 10,
    17, 18, 19,
    11, 12, 13, 14, 15, 16,
    20, 21, 22, 23, 24, 25,
)

# min_cutoff sets smoothing at rest; beta (Hz per m/s) must be large enough to open the filter on fast limbs.
# "balanced" was tuned on recorded sessions and synthetic ground truth: beta near 0.1 lags kicks by ~70 ms.
SMOOTH_PRESETS: dict[str, dict[str, dict[str, float]]] = {
    "snappy": {
        "core": {"min_cutoff": 2.2, "beta": 0.22, "d_cutoff": 1.2},
        "leg": {"min_cutoff": 2.4, "beta": 0.24, "d_cutoff": 1.2},
        "ext": {"min_cutoff": 3.0, "beta": 0.30, "d_cutoff": 1.4},
        "quat": {"min_cutoff": 3.0, "beta": 0.20, "d_cutoff": 1.2},
    },
    "balanced": {
        "core": {"min_cutoff": 1.0, "beta": 5.0, "d_cutoff": 3.0},
        "leg": {"min_cutoff": 1.0, "beta": 7.0, "d_cutoff": 3.0},
        "ext": {"min_cutoff": 1.15, "beta": 8.4, "d_cutoff": 3.0},
        "quat": {"min_cutoff": 1.5, "beta": 1.5, "d_cutoff": 3.0},
    },
    "smooth": {
        "core": {"min_cutoff": 0.80, "beta": 0.04, "d_cutoff": 0.9},
        "leg": {"min_cutoff": 0.85, "beta": 0.05, "d_cutoff": 0.9},
        "ext": {"min_cutoff": 1.05, "beta": 0.08, "d_cutoff": 1.0},
        "quat": {"min_cutoff": 1.0, "beta": 0.03, "d_cutoff": 0.9},
    },
}

SMOOTH_PRESET_CYCLE: tuple[str, ...] = ("snappy", "balanced", "smooth")


def _smoothing_alpha(te: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * max(1e-5, te)
    return r / (r + 1.0)


def _sanitize_bone_lengths(raw_bones: dict[str, float] | None) -> dict[str, float]:
    """Repair foreshortened tibia priors from bent-knee T-pose captures using femur priors."""
    blens = {k: float(v) for k, v in (raw_bones or {}).items()}
    femurs = [blens[k] for k in ("left_femur", "right_femur") if k in blens and blens[k] > 0.15]
    fem_mean = float(np.mean(femurs)) if femurs else None
    for tibia_key, femur_key in (("left_tibia", "left_femur"), ("right_tibia", "right_femur")):
        fem_val = blens.get(femur_key, fem_mean)
        if fem_val is not None and fem_val > 0.15 and tibia_key in blens:
            t_val = blens[tibia_key]
            if t_val < 0.82 * fem_val or t_val > 1.25 * fem_val:
                blens[tibia_key] = fem_val
    return blens


def apply_bone_length_constraints(
    joints: np.ndarray,
    valid_mask: np.ndarray,
    bone_lengths_m: dict[str, float] | None,
    tol: float = 0.08,
) -> np.ndarray:
    """Enforce symmetric torso widths and hierarchical parent->child bone-length bounds."""
    out = np.asarray(joints, dtype=np.float64).copy()
    val = np.asarray(valid_mask, dtype=bool).reshape(-1)
    tol_f = float(tol)
    if not bone_lengths_m or not math.isfinite(tol_f) or tol_f < 0.0:
        return out
    if out.ndim != 2 or out.shape[1] != 3:
        return out

    n_joints = min(out.shape[0], val.size)

    for ia, ib, key in SYMMETRIC_WIDTH_CONSTRAINTS:
        if ia >= n_joints or ib >= n_joints or not (val[ia] and val[ib]):
            continue
        raw_len = bone_lengths_m.get(key)
        if raw_len is None:
            continue
        target_len = float(raw_len)
        if not math.isfinite(target_len) or target_len <= 0.0:
            continue

        ax, ay, az = float(out[ia, 0]), float(out[ia, 1]), float(out[ia, 2])
        bx, by, bz = float(out[ib, 0]), float(out[ib, 1]), float(out[ib, 2])
        dx, dy, dz = bx - ax, by - ay, bz - az
        dist2 = dx * dx + dy * dy + dz * dz
        if not math.isfinite(dist2):
            continue
        dist = math.sqrt(dist2)
        if dist < 1e-6:
            continue

        min_len = max(0.0, target_len * (1.0 - tol_f))
        max_len = target_len * (1.0 + tol_f)
        if dist < min_len or dist > max_len:
            clamped = min_len if dist < min_len else max_len
            scale = (0.5 * clamped) / dist
            mx, my, mz = 0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz)
            hx, hy, hz = dx * scale, dy * scale, dz * scale
            out[ia, 0], out[ia, 1], out[ia, 2] = mx - hx, my - hy, mz - hz
            out[ib, 0], out[ib, 1], out[ib, 2] = mx + hx, my + hy, mz + hz

    for parent_idx, child_idx, key in HIERARCHICAL_BONE_CONSTRAINTS:
        if parent_idx >= n_joints or child_idx >= n_joints or not (val[parent_idx] and val[child_idx]):
            continue
        raw_len = bone_lengths_m.get(key)
        if raw_len is None:
            continue
        target_len = float(raw_len)
        if not math.isfinite(target_len) or target_len <= 0.0:
            continue

        px, py, pz = float(out[parent_idx, 0]), float(out[parent_idx, 1]), float(out[parent_idx, 2])
        cx, cy, cz = float(out[child_idx, 0]), float(out[child_idx, 1]), float(out[child_idx, 2])
        dx, dy, dz = cx - px, cy - py, cz - pz
        dist2 = dx * dx + dy * dy + dz * dz
        if not math.isfinite(dist2):
            continue
        dist = math.sqrt(dist2)
        if dist < 1e-6:
            continue

        min_len = max(0.0, target_len * (1.0 - tol_f))
        max_len = target_len * (1.0 + tol_f)
        if dist < min_len or dist > max_len:
            scale = (min_len if dist < min_len else max_len) / dist
            out[child_idx, 0] = px + dx * scale
            out[child_idx, 1] = py + dy * scale
            out[child_idx, 2] = pz + dz * scale

    return out


class OneEuroFilter1D:
    """Classic Casiez et al. 1 Euro scalar low-pass filter."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def __call__(self, x: float, t: float) -> float:
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = float(x)
            self._dx_prev = 0.0
            self._t_prev = float(t)
            return float(x)

        te = max(1e-4, float(t) - self._t_prev)
        dx = (float(x) - self._x_prev) / te
        a_d = _smoothing_alpha(te, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_alpha(te, cutoff)
        x_hat = a * float(x) + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = float(t)
        return x_hat


class OneEuroFilter3D:
    """Vectorized 3D One Euro filter using Euclidean speed for cutoff adaptation."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.08, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray = np.zeros(3, dtype=np.float64)
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = np.zeros(3, dtype=np.float64)
        self._t_prev = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        vec = np.asarray(x, dtype=np.float64).reshape(3)
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = vec.copy()
            self._dx_prev = np.zeros(3, dtype=np.float64)
            self._t_prev = float(t)
            return vec.copy()

        te = max(1e-4, float(t) - self._t_prev)
        dx = (vec - self._x_prev) / te
        a_d = _smoothing_alpha(te, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        speed = float(np.linalg.norm(dx_hat))
        cutoff = self.min_cutoff + self.beta * speed
        a = _smoothing_alpha(te, cutoff)
        x_hat = a * vec + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = float(t)
        return x_hat.copy()


class QuaternionOneEuroFilter:
    """Hemisphere-continuous SLERP orientation filter with angular-speed adaptation."""

    def __init__(self, min_cutoff: float = 1.8, beta: float = 0.08, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._q_prev: np.ndarray | None = None
        self._ang_vel_prev: float = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._q_prev = None
        self._ang_vel_prev = 0.0
        self._t_prev = None

    def __call__(self, q: np.ndarray, t: float) -> np.ndarray:
        qn = normalize(np.asarray(q, dtype=np.float64).reshape(4))
        if self._t_prev is None or self._q_prev is None:
            self._q_prev = qn.copy()
            self._ang_vel_prev = 0.0
            self._t_prev = float(t)
            return qn.copy()

        te = max(1e-4, float(t) - self._t_prev)
        if float(np.dot(qn, self._q_prev)) < 0.0:
            qn = -qn

        dot_abs = min(1.0, abs(float(np.dot(qn, self._q_prev))))
        ang_rad = 2.0 * math.acos(dot_abs)
        ang_vel = ang_rad / te

        a_d = _smoothing_alpha(te, self.d_cutoff)
        vel_hat = a_d * ang_vel + (1.0 - a_d) * self._ang_vel_prev

        cutoff = self.min_cutoff + self.beta * vel_hat
        alpha = _smoothing_alpha(te, cutoff)
        q_out = quat_slerp(self._q_prev, qn, alpha)

        self._q_prev = q_out
        self._ang_vel_prev = vel_hat
        self._t_prev = float(t)
        return q_out.copy()


def intersect_ray_sphere(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    sphere_center: np.ndarray,
    radius: float,
    prev_pos: np.ndarray | None = None,
    miss_tol_m: float = 0.035,
    floor_min_y: float = -0.05,
) -> np.ndarray | None:
    """Intersect a 3D ray with a parent bone-length sphere, disambiguating 2 roots via prev_pos."""
    o = np.asarray(ray_origin, dtype=np.float64).reshape(3)
    d = normalize(np.asarray(ray_dir, dtype=np.float64).reshape(3))
    c = np.asarray(sphere_center, dtype=np.float64).reshape(3)
    r = float(radius)
    if r <= 0.02 or not (np.all(np.isfinite(o)) and np.all(np.isfinite(d)) and np.all(np.isfinite(c))):
        return None
    if float(np.linalg.norm(d)) < 0.9:
        return None

    oc = o - c
    b_half = float(np.dot(oc, d))
    c_term = float(np.dot(oc, oc)) - r * r
    disc = b_half * b_half - c_term

    if disc >= 0.0:
        sqrt_d = math.sqrt(disc)
        t1 = -b_half - sqrt_d
        t2 = -b_half + sqrt_d
        cands = [o + t * d for t in (t1, t2) if t > 0.05]
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0] if float(cands[0][1]) >= floor_min_y else None
        above = [p for p in cands if float(p[1]) >= floor_min_y]
        pool = above if above else cands
        if len(pool) == 1:
            return pool[0]
        if prev_pos is not None and bool(np.all(np.isfinite(prev_pos))):
            prev = np.asarray(prev_pos, dtype=np.float64).reshape(3)
            d0 = float(np.linalg.norm(pool[0] - prev))
            d1 = float(np.linalg.norm(pool[1] - prev))
            return pool[0] if d0 <= d1 else pool[1]
        return pool[0]

    # Ray misses sphere: project closest point on ray onto sphere if within miss_tol_m.
    t_closest = -b_half
    if t_closest <= 0.05:
        return None
    p_closest = o + t_closest * d
    dist_center = float(np.linalg.norm(p_closest - c))
    miss_dist = dist_center - r
    if miss_dist <= float(miss_tol_m) and dist_center > 1e-6:
        proj = c + (p_closest - c) * (r / dist_center)
        if float(proj[1]) >= floor_min_y:
            return proj
    return None


def solve_ray_depth(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    parent_pos: np.ndarray,
    bone_len: float,
    pred_pos: np.ndarray,
    pred_sigma_m: float,
    bone_sigma_m: float = 0.04,
) -> np.ndarray | None:
    """Point on the ray that best agrees with both the bone length and the predicted position.

    A bone seen side-on is nearly tangent to the sphere of its length, so there an exact intersection turns
    a few px of noise into 10+ cm of depth; weighing both cues keeps the depth near the prediction instead.
    """
    t = float(np.dot(pred_pos - ray_origin, ray_dir))
    t_pred = t
    w_pred = 1.0 / pred_sigma_m**2
    w_bone = 1.0 / bone_sigma_m**2
    for _ in range(6):
        vec = ray_origin + t * ray_dir - parent_pos
        dist = float(np.linalg.norm(vec))
        if dist < 1e-6:
            break
        slope = float(np.dot(vec, ray_dir)) / dist
        grad = w_bone * slope * (dist - bone_len) + w_pred * (t - t_pred)
        t -= grad / (w_bone * slope * slope + w_pred)
    return ray_origin + t * ray_dir if t > 0.05 else None


def build_unity_ray(
    pixel_xy: np.ndarray,
    cam: object,
    alignment: object,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build calibrated unit ray (origin_unity_m, dir_unity) from a 2D pixel detection."""
    uv = np.asarray(pixel_xy, dtype=np.float64).reshape(2)
    if not np.all(np.isfinite(uv)):
        return None
    undist = cv2.undistortPoints(uv.reshape(1, 1, 2), cam.K, cam.dist).reshape(2)  # type: ignore[attr-defined]
    dir_cam = np.array([float(undist[0]), float(undist[1]), 1.0], dtype=np.float64)
    dir_cv = cam.R.T @ dir_cam  # type: ignore[attr-defined]
    origin_unity = alignment.cv_to_unity(cam.world_position).reshape(3)  # type: ignore[attr-defined]
    dir_unity = normalize(alignment.M_cv_to_unity @ dir_cv)  # type: ignore[attr-defined]
    if not (np.all(np.isfinite(origin_unity)) and np.all(np.isfinite(dir_unity))):
        return None
    return origin_unity, dir_unity


def extract_single_view_rays(
    kpts_a: np.ndarray,
    scores_a: np.ndarray,
    kpts_b: np.ndarray,
    scores_b: np.ndarray,
    valid_dlt: np.ndarray,
    cam_a: object,
    cam_b: object,
    alignment: object,
    min_score: float = 0.55,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Extract calibrated Unity rays for child joints missing 2-camera DLT triangulation."""
    rays: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    pts_a = np.asarray(kpts_a, dtype=np.float64).reshape(-1, 2)
    pts_b = np.asarray(kpts_b, dtype=np.float64).reshape(-1, 2)
    sc_a = np.asarray(scores_a, dtype=np.float64).reshape(-1)
    sc_b = np.asarray(scores_b, dtype=np.float64).reshape(-1)
    val = np.asarray(valid_dlt, dtype=bool).reshape(-1)

    for j in SINGLE_VIEW_CHILD_JOINTS:
        if j < val.size and val[j]:
            continue
        sa = float(sc_a[j]) if j < sc_a.size else 0.0
        sb = float(sc_b[j]) if j < sc_b.size else 0.0
        ok_a = sa >= min_score and j < pts_a.shape[0] and bool(np.all(np.isfinite(pts_a[j])))
        ok_b = sb >= min_score and j < pts_b.shape[0] and bool(np.all(np.isfinite(pts_b[j])))
        if not (ok_a or ok_b):
            continue
        if ok_a and (not ok_b or sa >= sb):
            ray = build_unity_ray(pts_a[j], cam_a, alignment)
        else:
            ray = build_unity_ray(pts_b[j], cam_b, alignment)
        if ray is not None:
            rays[j] = ray
    return rays


@dataclass(slots=True)
class FilteredSkeleton:
    """Filtered 3D Unity-meter skeleton and diagnostic counters."""

    points_3d_m: np.ndarray
    valid: np.ndarray
    confidence: np.ndarray
    rejected_outliers: int
    held_joints: int
    dlt_joints: int = 0
    ray_sphere_joints: int = 0
    torso_swaps_recovered: int = 0
    torso_width_rejects: int = 0


class MotionPredictor:
    """Extrapolates moving joints by lead_ms to offset camera latency; joints at rest are left untouched.

    Limbs turn around their parent joint without stretching, which also limits how far a kick that stops
    abruptly is thrown past its real end point.
    """

    def __init__(
        self,
        lead_ms: float = 0.0,
        velocity_tau_s: float = 0.03,
        min_speed_mps: float = 0.3,
        full_speed_mps: float = 1.0,
        max_speed_mps: float = 6.0,
    ) -> None:
        if lead_ms < 0.0:
            raise ValueError(f"lead_ms must be >= 0, got {lead_ms}")
        self.lead_s = float(lead_ms) * 0.001
        self.velocity_tau_s = float(velocity_tau_s)
        self.min_speed_mps = float(min_speed_mps)
        self.full_speed_mps = float(full_speed_mps)
        self.max_speed_mps = float(max_speed_mps)
        self.reset()

    def reset(self) -> None:
        self._prev: np.ndarray | None = None
        self._prev_ts = 0.0
        self._vel: np.ndarray | None = None

    def update(self, points_m: np.ndarray, valid: np.ndarray, ts: float) -> np.ndarray:
        """Return points expected lead_ms after ts; joints without velocity history pass through."""
        pts = np.asarray(points_m, dtype=np.float64)
        if self.lead_s <= 0.0:
            return pts
        ok = np.asarray(valid, dtype=bool) & np.all(np.isfinite(pts), axis=1)
        current = np.where(ok[:, None], pts, np.nan)
        dt = float(ts) - self._prev_ts
        if self._prev is None or self._vel is None or dt <= 0.0 or dt > 0.25:
            self._vel = np.zeros_like(pts)
        else:
            step = (current - self._prev) / max(dt, 1e-3)
            alpha = dt / (dt + self.velocity_tau_s)
            self._vel = np.where(np.isfinite(step), (1.0 - alpha) * self._vel + alpha * step, 0.0)
        speed = np.linalg.norm(self._vel, axis=1)
        self._prev = current
        self._prev_ts = float(ts)

        gain = np.clip((speed - self.min_speed_mps) / (self.full_speed_mps - self.min_speed_mps), 0.0, 1.0)
        gain *= np.minimum(1.0, self.max_speed_mps / np.maximum(speed, 1e-9))
        out = pts + self.lead_s * gain[:, None] * self._vel

        # Scaled by the child's own gain so a planted foot is not dragged along by a moving knee.
        for child, (parent, _) in EXTENDED_PARENTS.items():
            if gain[child] <= 0.0 or not (ok[child] and ok[parent]):
                continue
            bone = out[child] - out[parent]
            length = float(np.linalg.norm(bone))
            if length > 1e-6:
                scale = float(np.linalg.norm(pts[child] - pts[parent])) / length
                out[child] += gain[child] * (scale - 1.0) * bone
        return out


class SkeletonFilter:
    """Per-joint kinematic gating, parent-relative hold, and adaptive One Euro filtering."""

    def __init__(
        self,
        preset: str = "balanced",
        max_jump_m: float = 0.28,
        max_hold_ms: float = 150.0,
        bone_lengths_m: dict[str, float] | None = None,
        max_bone_dev: float = 0.30,
        soft_bone_deadband: float = 0.06,
        soft_bone_gain: float = 0.45,
        hard_bone_proj_dev: float = 0.20,
        max_outlier_parent_hold_s: float = 1.0,
        enable_torso_gate: bool = True,
        torso_width_min_ratio: float = 0.55,
        torso_width_max_ratio: float = 1.45,
        enable_single_view_ray_sphere: bool = True,
        ray_sphere_max_jump_m: float = 0.22,
        bone_length_tol: float = 0.08,
    ) -> None:
        if preset not in SMOOTH_PRESETS:
            raise ValueError(f"Unsupported smooth preset {preset!r}; expected one of {tuple(SMOOTH_PRESETS)}")
        self.preset = preset
        self.max_jump_m = float(max_jump_m)
        self.max_hold_s = float(max_hold_ms) * 0.001
        self.bone_lengths_m = _sanitize_bone_lengths(bone_lengths_m)
        self.bone_length_tol = float(bone_length_tol)
        self.max_bone_dev = float(max_bone_dev)
        self.soft_bone_deadband = float(soft_bone_deadband)
        self.soft_bone_gain = float(soft_bone_gain)
        self.hard_bone_proj_dev = float(hard_bone_proj_dev)
        self.max_outlier_parent_hold_s = float(max_outlier_parent_hold_s)
        self.enable_torso_gate = bool(enable_torso_gate)
        self.torso_width_min_ratio = float(torso_width_min_ratio)
        self.torso_width_max_ratio = float(torso_width_max_ratio)
        self.enable_single_view_ray_sphere = bool(enable_single_view_ray_sphere)
        self.ray_sphere_max_jump_m = float(ray_sphere_max_jump_m)

        self._filters: list[OneEuroFilter3D] = []
        self._init_filters()

        self._last_valid_pos = np.full((26, 3), np.nan, dtype=np.float64)
        self._last_vel = np.zeros((26, 3), dtype=np.float64)
        self._last_raw_pos = np.full((26, 3), np.nan, dtype=np.float64)
        self._last_raw_vel = np.zeros((26, 3), dtype=np.float64)
        self._last_rel_offset = np.full((26, 3), np.nan, dtype=np.float64)
        self._last_seen_ts = np.full(26, -1e9, dtype=np.float64)
        self._last_raw_seen_ts = np.full(26, -1e9, dtype=np.float64)
        self._last_dlt_ts = np.full(26, -1e9, dtype=np.float64)
        self._ever_seen = np.zeros(26, dtype=bool)
        self._outlier_streak = np.zeros(26, dtype=int)
        self._torso_widths: dict[str, deque[float]] = {
            "shoulder_width": deque(maxlen=90),
            "hip_width": deque(maxlen=90),
        }
        # Foot points have no calibrated length, so their distance to the ankle is learned from two-camera frames.
        self._foot_lengths: dict[int, deque[float]] = {j: deque(maxlen=90) for j in FOOT_JOINTS}
        self._last_ts: float | None = None

    @staticmethod
    def _joint_group(joint_idx: int) -> str:
        if joint_idx in LEG_CHAIN_JOINTS:
            return "leg"
        if joint_idx in CORE_JOINT_INDICES:
            return "core"
        return "ext"

    def _init_filters(self) -> None:
        cfg = SMOOTH_PRESETS[self.preset]
        self._filters = []
        for j in range(26):
            p = cfg.get(self._joint_group(j), cfg["ext"])
            self._filters.append(OneEuroFilter3D(p["min_cutoff"], p["beta"], p["d_cutoff"]))

    def set_preset(self, preset: str) -> None:
        if preset not in SMOOTH_PRESETS:
            raise ValueError(f"Unsupported preset {preset!r}")
        if preset == self.preset:
            return
        self.preset = preset
        cfg = SMOOTH_PRESETS[preset]
        for j, flt in enumerate(self._filters):
            p = cfg.get(self._joint_group(j), cfg["ext"])
            flt.min_cutoff = p["min_cutoff"]
            flt.beta = p["beta"]
            flt.d_cutoff = p["d_cutoff"]

    def set_bone_lengths(self, bone_lengths_m: dict[str, float] | None) -> None:
        self.bone_lengths_m = _sanitize_bone_lengths(bone_lengths_m)

    def reset(self) -> None:
        for flt in self._filters:
            flt.reset()
        self._last_valid_pos.fill(np.nan)
        self._last_vel.fill(0.0)
        self._last_raw_pos.fill(np.nan)
        self._last_raw_vel.fill(0.0)
        self._last_rel_offset.fill(np.nan)
        self._last_seen_ts.fill(-1e9)
        self._last_raw_seen_ts.fill(-1e9)
        self._last_dlt_ts.fill(-1e9)
        self._ever_seen.fill(False)
        self._outlier_streak.fill(0)
        for buf in (*self._torso_widths.values(), *self._foot_lengths.values()):
            buf.clear()
        self._last_ts = None

    def _bone_length(self, joint_idx: int, bname: str | None) -> float | None:
        if bname is not None:
            return self.bone_lengths_m.get(bname)
        buf = self._foot_lengths.get(joint_idx)
        return float(np.median(buf)) if buf and len(buf) >= 10 else None

    def _nominal_torso_width(self, key: str) -> float | None:
        prior = self.bone_lengths_m.get(key)
        buf = self._torso_widths.get(key)
        if buf and len(buf) >= 5:
            med = float(np.median(buf))
            if prior is not None and prior > 0.05:
                med = float(np.clip(med, 0.75 * prior, 1.35 * prior))
            return med
        if prior is not None and prior > 0.05:
            return float(prior)
        return None

    def _apply_torso_gate(
        self,
        pts: np.ndarray,
        val: np.ndarray,
        now_ts: float,
        dt: float,
    ) -> tuple[int, int]:
        """Detect & recover L/R hip/shoulder swaps and reject corrupted width spikes."""
        swaps_recovered = 0
        width_rejects = 0

        for ia, ib, key in TORSO_WIDTH_PAIRS:
            ok_a = bool(val[ia]) and bool(np.all(np.isfinite(pts[ia])))
            ok_b = bool(val[ib]) and bool(np.all(np.isfinite(pts[ib])))
            if not (ok_a and ok_b):
                continue

            # 1. Anti-swap check against previous frame pair orientation (immune to smooth spins)
            if self._ever_seen[ia] and self._ever_seen[ib]:
                gap_a = max(dt, now_ts - float(self._last_seen_ts[ia]))
                gap_b = max(dt, now_ts - float(self._last_seen_ts[ib]))
                if gap_a <= 0.20 and gap_b <= 0.20:
                    v_prev = self._last_valid_pos[ib] - self._last_valid_pos[ia]
                    v_curr = pts[ib] - pts[ia]
                    nvp = float(np.linalg.norm(v_prev))
                    nvc = float(np.linalg.norm(v_curr))
                    if nvp > 0.08 and nvc > 0.08:
                        cos_ang = float(np.dot(v_curr, v_prev)) / (nvp * nvc)
                        if cos_ang < -0.5:
                            d_direct = float(
                                np.linalg.norm(pts[ia] - self._last_valid_pos[ia])
                                + np.linalg.norm(pts[ib] - self._last_valid_pos[ib])
                            )
                            d_swap = float(
                                np.linalg.norm(pts[ib] - self._last_valid_pos[ia])
                                + np.linalg.norm(pts[ia] - self._last_valid_pos[ib])
                            )
                            allowed_pair = 2.0 * self.max_jump_m * max(1.0, max(gap_a, gap_b) / 0.0333)
                            if d_swap < 0.65 * d_direct and d_swap <= allowed_pair:
                                tmp = pts[ia].copy()
                                pts[ia] = pts[ib]
                                pts[ib] = tmp
                                swaps_recovered += 1

            # 2. Width sanity gate: reject only the corrupted side when width collapses or spikes
            width = float(np.linalg.norm(pts[ib] - pts[ia]))
            w_nom = self._nominal_torso_width(key)
            if w_nom is not None and (
                width < self.torso_width_min_ratio * w_nom
                or width > self.torso_width_max_ratio * w_nom
            ):
                if self._ever_seen[ia] and self._ever_seen[ib]:
                    da = float(np.linalg.norm(pts[ia] - self._last_valid_pos[ia]))
                    db = float(np.linalg.norm(pts[ib] - self._last_valid_pos[ib]))
                    gap_a = max(dt, now_ts - float(self._last_seen_ts[ia]))
                    gap_b = max(dt, now_ts - float(self._last_seen_ts[ib]))
                    lim_a = self.max_jump_m * max(1.0, gap_a / 0.0333)
                    lim_b = self.max_jump_m * max(1.0, gap_b / 0.0333)
                    if da > lim_a and db <= lim_b:
                        val[ia] = False
                        width_rejects += 1
                    elif db > lim_b and da <= lim_a:
                        val[ib] = False
                        width_rejects += 1
                    elif da > 1.35 * db:
                        val[ia] = False
                        width_rejects += 1
                    elif db > 1.35 * da:
                        val[ib] = False
                        width_rejects += 1
                    else:
                        val[ia] = False
                        val[ib] = False
                        width_rejects += 2
                elif self._ever_seen[ia]:
                    val[ib] = False
                    width_rejects += 1
                elif self._ever_seen[ib]:
                    val[ia] = False
                    width_rejects += 1
            else:
                self._torso_widths[key].append(width)

        return swaps_recovered, width_rejects

    def _project_bone_length(self, parent_pos: np.ndarray, child_pos: np.ndarray, bname: str | None) -> np.ndarray:
        """Apply compliant radial bone regularization and hard +/-hard_bone_proj_dev clamp."""
        if bname is None:
            return child_pos
        ref_len = self.bone_lengths_m.get(bname)
        if ref_len is None or ref_len <= 0.05:
            return child_pos
        vec = child_pos - parent_pos
        dist = float(np.linalg.norm(vec))
        if dist <= 1e-6:
            return child_pos
        rel_err = (dist - ref_len) / ref_len
        if abs(rel_err) <= self.soft_bone_deadband:
            return child_pos
        excess = abs(rel_err) - self.soft_bone_deadband
        new_abs = min(self.hard_bone_proj_dev, self.soft_bone_deadband + excess * (1.0 - self.soft_bone_gain))
        target_d = ref_len * (1.0 + (new_abs if rel_err > 0.0 else -new_abs))
        return parent_pos + vec * (target_d / dist)

    def _clamp_relative_offset(self, rel: np.ndarray, ref_len: float | None) -> np.ndarray:
        if ref_len is None or ref_len <= 0.05:
            return rel
        dist = float(np.linalg.norm(rel))
        lo = ref_len * (1.0 - self.hard_bone_proj_dev)
        hi = ref_len * (1.0 + self.hard_bone_proj_dev)
        if dist > 1e-6 and (dist < lo or dist > hi):
            return rel * ((lo if dist < lo else hi) / dist)
        return rel

    def update(
        self,
        raw_points_m: np.ndarray,
        raw_valid: np.ndarray,
        ts: float,
        single_view_rays: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> FilteredSkeleton:
        """Apply torso gate, outlier gating, single-view ray-sphere fallback, parent hold, and 1-Euro smoothing."""
        pts = np.asarray(raw_points_m, dtype=np.float64).reshape(26, 3).copy()
        val = np.asarray(raw_valid, dtype=bool).reshape(26).copy()

        now_ts = float(ts)
        dt = 0.0333 if self._last_ts is None else max(1e-4, now_ts - self._last_ts)
        self._last_ts = now_ts
        jump_limit = self.max_jump_m * max(1.0, dt / 0.0333)

        out_pts = np.full((26, 3), np.nan, dtype=np.float64)
        out_val = np.zeros(26, dtype=bool)
        out_conf = np.zeros(26, dtype=np.float64)
        rejected = 0
        held = 0
        dlt_used = 0
        ray_sphere_used = 0
        torso_swaps = 0
        torso_width_rej = 0

        if self.enable_torso_gate:
            torso_swaps, torso_width_rej = self._apply_torso_gate(pts, val, now_ts, dt)
            rejected += torso_width_rej

        for j in KINEMATIC_EVAL_ORDER:
            raw_present = bool(val[j]) and bool(np.all(np.isfinite(pts[j])))
            obs_ok = raw_present
            jump_fail = False
            bone_fail = False
            swap_fail = False

            parent_info = EXTENDED_PARENTS.get(j)
            parent_idx = parent_info[0] if parent_info is not None else -1
            bname = parent_info[1] if parent_info is not None else None

            if obs_ok:
                if self._ever_seen[j]:
                    gap_s = max(dt, now_ts - float(self._last_seen_ts[j]))
                    allowed_jump = self.max_jump_m * max(1.0, gap_s / 0.0333)
                    dist = float(np.linalg.norm(pts[j] - self._last_valid_pos[j]))
                    if dist > allowed_jump and gap_s <= 0.35:
                        jump_fail = True

                if bname is not None and out_val[parent_idx] and out_conf[parent_idx] >= 0.99:
                    ref_len = self.bone_lengths_m.get(bname)
                    if ref_len is not None and ref_len > 0.05:
                        blen = float(np.linalg.norm(pts[j] - out_pts[parent_idx]))
                        rel_dev = abs(blen - ref_len) / ref_len
                        if rel_dev > self.max_bone_dev:
                            bone_fail = True
                        if j in CONTRALATERAL_LOWER_LIMB:
                            cj = CONTRALATERAL_LOWER_LIMB[j]
                            contra_pos = (
                                out_pts[cj]
                                if out_val[cj]
                                else (self._last_valid_pos[cj] if self._ever_seen[cj] else None)
                            )
                            if contra_pos is not None and bool(np.all(np.isfinite(contra_pos))):
                                d_contra = float(np.linalg.norm(pts[j] - contra_pos))
                                d_self = (
                                    float(np.linalg.norm(pts[j] - self._last_valid_pos[j]))
                                    if self._ever_seen[j]
                                    else 1e9
                                )
                                if rel_dev > 0.22 and d_contra < 0.22 and d_contra < d_self * 0.75:
                                    swap_fail = True

            is_outlier = jump_fail or bone_fail or swap_fail
            if is_outlier:
                self._outlier_streak[j] += 1
                # Anatomical invariant: never let 3-frame reset accept a bone-violating or L/R-swapped child.
                if self._outlier_streak[j] >= 3 and not bone_fail and not swap_fail:
                    is_outlier = False
                    self._outlier_streak[j] = 0
                    self._filters[j].reset()
                else:
                    rejected += 1
                    obs_ok = False
            elif obs_ok:
                self._outlier_streak[j] = 0

            if obs_ok:
                raw_p = pts[j]
                if self._ever_seen[j]:
                    obs_dt = max(1e-4, now_ts - float(self._last_seen_ts[j]))
                    inst_vel = (raw_p - self._last_valid_pos[j]) / obs_dt
                    vel_norm = float(np.linalg.norm(inst_vel))
                    if vel_norm > 6.0:
                        inst_vel = inst_vel * (6.0 / vel_norm)
                    self._last_vel[j] = 0.5 * self._last_vel[j] + 0.5 * inst_vel

                    if bool(np.all(np.isfinite(self._last_raw_pos[j]))):
                        raw_inst_vel = (raw_p - self._last_raw_pos[j]) / obs_dt
                        raw_vnorm = float(np.linalg.norm(raw_inst_vel))
                        if raw_vnorm > 6.0:
                            raw_inst_vel = raw_inst_vel * (6.0 / raw_vnorm)
                        self._last_raw_vel[j] = 0.5 * self._last_raw_vel[j] + 0.5 * raw_inst_vel
                    else:
                        self._last_raw_vel[j] = 0.0
                else:
                    self._last_vel[j] = 0.0
                    self._last_raw_vel[j] = 0.0
                self._last_raw_pos[j] = raw_p.copy()

                filtered_p = self._filters[j](raw_p, now_ts)
                if bname is not None and out_val[parent_idx]:
                    proj_p = self._project_bone_length(out_pts[parent_idx], filtered_p, bname)
                    if proj_p is not filtered_p:
                        filtered_p = proj_p
                        self._filters[j]._x_prev = filtered_p.copy()

                self._last_valid_pos[j] = filtered_p
                self._last_seen_ts[j] = now_ts
                self._last_raw_seen_ts[j] = now_ts
                self._last_dlt_ts[j] = now_ts
                self._ever_seen[j] = True
                if parent_idx >= 0 and out_val[parent_idx]:
                    self._last_rel_offset[j] = filtered_p - out_pts[parent_idx]
                    if j in self._foot_lengths and out_conf[parent_idx] >= 0.99:
                        self._foot_lengths[j].append(float(np.linalg.norm(raw_p - self._last_raw_pos[parent_idx])))

                out_pts[j] = filtered_p
                out_val[j] = True
                out_conf[j] = 1.0
                dlt_used += 1
            elif self._ever_seen[j]:
                # Geometric 1-camera fallback: depth on the camera ray from parent bone length and motion.
                ray_used = False
                if (
                    self.enable_single_view_ray_sphere
                    and single_view_rays is not None
                    and j in single_view_rays
                    and parent_idx >= 0
                    and out_val[parent_idx]
                ):
                    ref_len = self._bone_length(j, bname)
                    if ref_len is not None and ref_len > 0.05:
                        ray_o, ray_d = single_view_rays[j]
                        gap_s = max(dt, now_ts - float(self._last_seen_ts[j]))
                        # Predict from unlagged raw motion rather than One-Euro-lagged _last_valid_pos.
                        pred_pos = (
                            self._last_raw_pos[j] + self._last_raw_vel[j] * min(gap_s, 0.10)
                            if bool(np.all(np.isfinite(self._last_raw_pos[j])))
                            else self._last_valid_pos[j]
                        )
                        cand = solve_ray_depth(
                            ray_o,
                            ray_d,
                            out_pts[parent_idx],
                            ref_len,
                            pred_pos,
                            # Capped: without a second camera the depth would otherwise become free along the ray.
                            pred_sigma_m=min(0.15, 0.03 + 0.6 * (now_ts - float(self._last_dlt_ts[j]))),
                        )
                        if cand is not None:
                            allowed_ray_jump = min(
                                self.ray_sphere_max_jump_m * max(1.0, gap_s / 0.0333),
                                self.max_jump_m * max(1.0, gap_s / 0.0333),
                            )
                            if float(np.linalg.norm(cand - self._last_valid_pos[j])) <= allowed_ray_jump:
                                obs_dt = max(1e-4, now_ts - float(self._last_seen_ts[j]))
                                inst_vel = (cand - self._last_valid_pos[j]) / obs_dt
                                vnorm = float(np.linalg.norm(inst_vel))
                                if vnorm > 6.0:
                                    inst_vel = inst_vel * (6.0 / vnorm)
                                self._last_vel[j] = 0.5 * self._last_vel[j] + 0.5 * inst_vel

                                if bool(np.all(np.isfinite(self._last_raw_pos[j]))):
                                    raw_inst_vel = (cand - self._last_raw_pos[j]) / obs_dt
                                    raw_vnorm = float(np.linalg.norm(raw_inst_vel))
                                    if raw_vnorm > 6.0:
                                        raw_inst_vel = raw_inst_vel * (6.0 / raw_vnorm)
                                    self._last_raw_vel[j] = 0.5 * self._last_raw_vel[j] + 0.5 * raw_inst_vel
                                else:
                                    self._last_raw_vel[j] = 0.0
                                self._last_raw_pos[j] = cand.copy()

                                filtered_p = self._filters[j](cand, now_ts)
                                proj_p = self._project_bone_length(out_pts[parent_idx], filtered_p, bname)
                                if proj_p is not filtered_p:
                                    filtered_p = proj_p
                                    self._filters[j]._x_prev = filtered_p.copy()

                                self._last_valid_pos[j] = filtered_p
                                self._last_seen_ts[j] = now_ts
                                self._last_raw_seen_ts[j] = now_ts
                                self._last_rel_offset[j] = filtered_p - out_pts[parent_idx]
                                out_pts[j] = filtered_p
                                out_val[j] = True
                                out_conf[j] = 0.85
                                ray_sphere_used += 1
                                ray_used = True

                if ray_used:
                    continue

                parent_ok = (
                    parent_idx >= 0
                    and out_val[parent_idx]
                    and bool(np.all(np.isfinite(self._last_rel_offset[j])))
                )
                age_live = max(0.0, now_ts - float(self._last_seen_ts[j]))
                age_raw = max(0.0, now_ts - float(self._last_raw_seen_ts[j]))

                can_hold = False
                hold_denom = max(1e-3, self.max_hold_s)
                if raw_present and is_outlier and parent_ok and age_live <= self.max_outlier_parent_hold_s:
                    # Corrupted-but-observed child stays anchored to its live parent while true occlusion keeps strict expiry.
                    can_hold = True
                    hold_denom = max(1e-3, self.max_outlier_parent_hold_s)
                    self._last_raw_seen_ts[j] = now_ts
                elif age_raw <= self.max_hold_s:
                    can_hold = True

                if can_hold:
                    if parent_ok:
                        # Let the limb coast. Its own velocity halves on every held frame; the parent's does not, so the
                        # limb trails a moving parent, which is right for a planted foot and wrong for gliding.
                        rel_vel = self._last_raw_vel[j] - self._last_raw_vel[parent_idx]
                        rel = self._last_rel_offset[j] + 0.5 * min(dt, 0.04) * rel_vel
                        rel = self._clamp_relative_offset(rel, self._bone_length(j, bname))
                        self._last_rel_offset[j] = rel
                        step_p = out_pts[parent_idx] + rel
                    else:
                        self._last_vel[j] *= 0.5
                        step_p = self._last_valid_pos[j] + self._last_vel[j] * min(dt, 0.04)
                        if float(np.linalg.norm(step_p - self._last_valid_pos[j])) > jump_limit:
                            step_p = self._last_valid_pos[j].copy()

                    if bool(np.all(np.isfinite(step_p))):
                        self._last_valid_pos[j] = step_p
                        self._last_raw_pos[j] = step_p.copy()
                        self._last_raw_vel[j] *= 0.5
                        self._filters[j]._x_prev = step_p.copy()
                        self._filters[j]._t_prev = now_ts
                        out_pts[j] = step_p
                        out_val[j] = True
                        out_conf[j] = max(0.1, 1.0 - (age_live / hold_denom))
                        held += 1

        if self.bone_lengths_m and self.bone_length_tol >= 0.0:
            out_pts = apply_bone_length_constraints(
                out_pts,
                out_val,
                self.bone_lengths_m,
                tol=self.bone_length_tol,
            )

        return FilteredSkeleton(
            points_3d_m=out_pts,
            valid=out_val,
            confidence=out_conf,
            rejected_outliers=rejected,
            held_joints=held,
            dlt_joints=dlt_used,
            ray_sphere_joints=ray_sphere_used,
            torso_swaps_recovered=torso_swaps,
            torso_width_rejects=torso_width_rej,
        )
