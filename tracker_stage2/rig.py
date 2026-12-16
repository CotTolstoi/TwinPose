"""VRChat 6-DoF tracker synthesis (3pt / 6pt / 8pt + head) in Unity coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .alignment import (
    IDX_HEAD,
    IDX_HIP,
    IDX_LEFT_ANKLE,
    IDX_LEFT_ELBOW,
    IDX_LEFT_HEEL,
    IDX_LEFT_HIP,
    IDX_LEFT_KNEE,
    IDX_LEFT_SHOULDER,
    IDX_LEFT_WRIST,
    IDX_NECK,
    IDX_RIGHT_ANKLE,
    IDX_RIGHT_ELBOW,
    IDX_RIGHT_HEEL,
    IDX_RIGHT_HIP,
    IDX_RIGHT_KNEE,
    IDX_RIGHT_SHOULDER,
    IDX_RIGHT_WRIST,
)
from .filtering import QuaternionOneEuroFilter, SMOOTH_PRESETS
from .math_unity import (
    make_basis_forward_up,
    make_basis_right_up,
    normalize,
    quat_to_rotmat,
    rotmat_to_euler_zxy,
    rotmat_to_quat,
)

IDX_NOSE = 0
IDX_LEFT_EAR = 3
IDX_RIGHT_EAR = 4
IDX_LEFT_BIG_TOE = 20
IDX_RIGHT_BIG_TOE = 21
IDX_LEFT_SMALL_TOE = 22
IDX_RIGHT_SMALL_TOE = 23

TRACKER_PROFILES: dict[str, tuple[str, ...]] = {
    "3pt": ("1", "2", "3"),
    "6pt": ("1", "2", "3", "4", "5", "6"),
    "8pt": ("1", "2", "3", "4", "5", "6", "7", "8"),
}

PROFILE_CYCLE: tuple[str, ...] = ("3pt", "6pt", "8pt")


@dataclass(slots=True)
class TrackerPose:
    """Single 6-DoF VRChat tracker pose in Unity left-handed meters & ZXY Euler degrees."""

    tracker_id: str
    position_m: np.ndarray
    rotation_deg: np.ndarray
    rotation_matrix: np.ndarray
    valid: bool


class VRChatRigSynthesizer:
    """Synthesizes smoothed 6-DoF VRChat tracker poses from Unity-space Halpe-26 keypoints."""

    ALL_IDS: tuple[str, ...] = ("1", "2", "3", "4", "5", "6", "7", "8", "head")

    def __init__(
        self,
        preset: str = "balanced",
        floor_clamp_m: float = 0.02,
    ) -> None:
        if preset not in SMOOTH_PRESETS:
            raise ValueError(f"Unsupported preset {preset!r}")
        self.preset = preset
        self.floor_clamp_m = float(floor_clamp_m)
        qcfg = SMOOTH_PRESETS[preset]["quat"]
        self._quat_filters: dict[str, QuaternionOneEuroFilter] = {
            tid: QuaternionOneEuroFilter(qcfg["min_cutoff"], qcfg["beta"], qcfg["d_cutoff"])
            for tid in self.ALL_IDS
        }

    def set_preset(self, preset: str) -> None:
        if preset not in SMOOTH_PRESETS:
            raise ValueError(f"Unsupported preset {preset!r}")
        self.preset = preset
        qcfg = SMOOTH_PRESETS[preset]["quat"]
        for flt in self._quat_filters.values():
            flt.min_cutoff = qcfg["min_cutoff"]
            flt.beta = qcfg["beta"]
            flt.d_cutoff = qcfg["d_cutoff"]

    def reset(self) -> None:
        for flt in self._quat_filters.values():
            flt.reset()

    def _smooth_rot(self, tid: str, R: np.ndarray, ts: float) -> tuple[np.ndarray, np.ndarray]:
        q_raw = rotmat_to_quat(R)
        q_sm = self._quat_filters[tid](q_raw, ts)
        R_sm = quat_to_rotmat(q_sm)
        euler = rotmat_to_euler_zxy(R_sm)
        return R_sm, euler

    def synthesize(
        self,
        points_m: np.ndarray,
        valid: np.ndarray,
        ts: float,
        profile: str = "3pt",
        include_head: bool = True,
    ) -> dict[str, TrackerPose]:
        """Compute active VRChat tracker poses for the selected profile."""
        if profile not in TRACKER_PROFILES:
            raise ValueError(f"Unsupported profile {profile!r}; expected {tuple(TRACKER_PROFILES)}")

        pts = np.asarray(points_m, dtype=np.float64).reshape(26, 3)
        val = np.asarray(valid, dtype=bool).reshape(26)

        def ok(idx: int) -> bool:
            return bool(val[idx]) and bool(np.all(np.isfinite(pts[idx])))

        def safe_mid(a: int, b: int, fb: int | None = None) -> np.ndarray | None:
            if ok(a) and ok(b):
                return 0.5 * (pts[a] + pts[b])
            if ok(a):
                return pts[a].copy()
            if ok(b):
                return pts[b].copy()
            if fb is not None and ok(fb):
                return pts[fb].copy()
            return None

        mid_hips = safe_mid(IDX_LEFT_HIP, IDX_RIGHT_HIP, IDX_HIP)
        mid_shoulders = safe_mid(IDX_LEFT_SHOULDER, IDX_RIGHT_SHOULDER, IDX_NECK)

        up_body = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if mid_hips is not None and mid_shoulders is not None:
            up_body = normalize(mid_shoulders - mid_hips, fallback=up_body)

        right_body = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if ok(IDX_LEFT_HIP) and ok(IDX_RIGHT_HIP):
            right_body = normalize(pts[IDX_RIGHT_HIP] - pts[IDX_LEFT_HIP], fallback=right_body)
        elif ok(IDX_LEFT_SHOULDER) and ok(IDX_RIGHT_SHOULDER):
            right_body = normalize(pts[IDX_RIGHT_SHOULDER] - pts[IDX_LEFT_SHOULDER], fallback=right_body)

        R_hip_raw = make_basis_right_up(right_body, up_body)
        hip_forward = R_hip_raw[:, 2].copy()

        poses: dict[str, TrackerPose] = {}

        # Tracker 1: Hip
        if mid_hips is not None:
            R_sm, eul = self._smooth_rot("1", R_hip_raw, ts)
            poses["1"] = TrackerPose("1", mid_hips.copy(), eul, R_sm, True)

        # Trackers 2 & 3: Left & Right Foot
        foot_specs = (
            ("2", IDX_LEFT_ANKLE, IDX_LEFT_KNEE, IDX_LEFT_HEEL, IDX_LEFT_BIG_TOE, IDX_LEFT_SMALL_TOE),
            ("3", IDX_RIGHT_ANKLE, IDX_RIGHT_KNEE, IDX_RIGHT_HEEL, IDX_RIGHT_BIG_TOE, IDX_RIGHT_SMALL_TOE),
        )
        for tid, i_ank, i_kne, i_heel, i_btoe, i_stoe in foot_specs:
            if not ok(i_ank):
                continue
            pos = pts[i_ank].copy()
            if pos[1] < self.floor_clamp_m:
                pos[1] = self.floor_clamp_m

            up_foot = normalize(pts[i_kne] - pts[i_ank], fallback=up_body) if ok(i_kne) else up_body
            toe_pt = safe_mid(i_btoe, i_stoe)
            if ok(i_heel) and toe_pt is not None:
                foot_vec = toe_pt - pts[i_heel]
                if float(np.linalg.norm(foot_vec)) > 0.03:
                    fwd_hint = normalize(foot_vec)
                else:
                    fwd_hint = normalize(hip_forward - float(np.dot(hip_forward, up_foot)) * up_foot, fallback=hip_forward)
            else:
                # Graceful toe-occlusion fallback using shin plane + hip forward.
                fwd_orth = hip_forward - float(np.dot(hip_forward, up_foot)) * up_foot
                fwd_hint = normalize(fwd_orth, fallback=hip_forward)

            R_foot = make_basis_forward_up(fwd_hint, up_foot)
            R_sm, eul = self._smooth_rot(tid, R_foot, ts)
            poses[tid] = TrackerPose(tid, pos, eul, R_sm, True)

        # Tracker 4: Chest
        wanted_ids = set(TRACKER_PROFILES[profile])
        if "4" in wanted_ids and mid_shoulders is not None and mid_hips is not None:
            chest_pos = 0.75 * mid_shoulders + 0.25 * mid_hips
            chest_right = (
                normalize(pts[IDX_RIGHT_SHOULDER] - pts[IDX_LEFT_SHOULDER], fallback=right_body)
                if (ok(IDX_LEFT_SHOULDER) and ok(IDX_RIGHT_SHOULDER))
                else right_body
            )
            R_chest = make_basis_right_up(chest_right, up_body)
            R_sm, eul = self._smooth_rot("4", R_chest, ts)
            poses["4"] = TrackerPose("4", chest_pos, eul, R_sm, True)

        # Trackers 5 & 6: Left & Right Knee
        knee_specs = (
            ("5", IDX_LEFT_HIP, IDX_LEFT_KNEE, IDX_LEFT_ANKLE),
            ("6", IDX_RIGHT_HIP, IDX_RIGHT_KNEE, IDX_RIGHT_ANKLE),
        )
        for tid, i_hip, i_kne, i_ank in knee_specs:
            if tid not in wanted_ids or not ok(i_kne):
                continue
            if ok(i_hip) and ok(i_ank):
                up_leg = normalize(pts[i_hip] - pts[i_ank], fallback=up_body)
                thigh = normalize(pts[i_kne] - pts[i_hip])
                shin = normalize(pts[i_ank] - pts[i_kne])
                bend_axis = np.cross(shin, thigh)
                if float(np.linalg.norm(bend_axis)) > 0.12:
                    if float(np.dot(bend_axis, right_body)) < 0.0:
                        bend_axis = -bend_axis
                    r_hint = normalize(0.7 * normalize(bend_axis) + 0.3 * right_body)
                else:
                    r_hint = right_body
            elif ok(i_hip):
                up_leg = normalize(pts[i_hip] - pts[i_kne], fallback=up_body)
                r_hint = right_body
            else:
                up_leg = up_body
                r_hint = right_body
            R_knee = make_basis_right_up(r_hint, up_leg)
            R_sm, eul = self._smooth_rot(tid, R_knee, ts)
            poses[tid] = TrackerPose(tid, pts[i_kne].copy(), eul, R_sm, True)

        # Trackers 7 & 8: Left & Right Elbow
        elbow_specs = (
            ("7", IDX_LEFT_SHOULDER, IDX_LEFT_ELBOW, IDX_LEFT_WRIST),
            ("8", IDX_RIGHT_SHOULDER, IDX_RIGHT_ELBOW, IDX_RIGHT_WRIST),
        )
        for tid, i_sh, i_elb, i_wr in elbow_specs:
            if tid not in wanted_ids or not ok(i_elb):
                continue
            up_arm = normalize(pts[i_sh] - pts[i_elb], fallback=up_body) if ok(i_sh) else up_body
            if ok(i_sh) and ok(i_wr):
                upper = normalize(pts[i_elb] - pts[i_sh])
                fore = normalize(pts[i_wr] - pts[i_elb])
                hinge = np.cross(upper, fore)
                r_hint = normalize(hinge) if float(np.linalg.norm(hinge)) > 0.12 else right_body
            else:
                r_hint = right_body
            R_elb = make_basis_right_up(r_hint, up_arm)
            R_sm, eul = self._smooth_rot(tid, R_elb, ts)
            poses[tid] = TrackerPose(tid, pts[i_elb].copy(), eul, R_sm, True)

        # Head alignment tracker
        if include_head:
            head_pos = safe_mid(IDX_LEFT_EAR, IDX_RIGHT_EAR, IDX_HEAD)
            if head_pos is None and ok(IDX_NECK):
                head_pos = pts[IDX_NECK] + np.array([0.0, 0.12, 0.0], dtype=np.float64)
            if head_pos is not None:
                head_right = (
                    normalize(pts[IDX_RIGHT_EAR] - pts[IDX_LEFT_EAR], fallback=right_body)
                    if (ok(IDX_LEFT_EAR) and ok(IDX_RIGHT_EAR))
                    else right_body
                )
                if ok(IDX_NOSE) and ok(IDX_LEFT_EAR) and ok(IDX_RIGHT_EAR):
                    ear_mid = 0.5 * (pts[IDX_LEFT_EAR] + pts[IDX_RIGHT_EAR])
                    head_fwd = normalize(pts[IDX_NOSE] - ear_mid, fallback=hip_forward)
                    head_up = normalize(np.cross(head_fwd, head_right), fallback=up_body)
                    R_head = make_basis_forward_up(head_fwd, head_up)
                else:
                    R_head = make_basis_right_up(head_right, up_body)
                R_sm, eul = self._smooth_rot("head", R_head, ts)
                poses["head"] = TrackerPose("head", head_pos.copy(), eul, R_sm, True)

        # Final finite guard so NaN/Inf never leaves the rig.
        clean: dict[str, TrackerPose] = {}
        for tid, tp in poses.items():
            if np.all(np.isfinite(tp.position_m)) and np.all(np.isfinite(tp.rotation_deg)):
                clean[tid] = tp
        return clean
