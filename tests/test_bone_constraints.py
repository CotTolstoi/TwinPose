"""Unit tests for hierarchical kinematic bone-length constraints."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from run_stage2_fbt import parse_args
from tracker_stage2.filtering import (
    SkeletonFilter,
    apply_bone_length_constraints,
)


def _sample_bones() -> dict[str, float]:
    return {
        "hip_width": 0.20,
        "shoulder_width": 0.36,
        "left_femur": 0.40,
        "right_femur": 0.40,
        "left_tibia": 0.38,
        "right_tibia": 0.38,
        "left_upper_arm": 0.26,
        "right_upper_arm": 0.26,
        "left_forearm": 0.24,
        "right_forearm": 0.24,
    }


def _nominal_skeleton(bones: dict[str, float]) -> np.ndarray:
    pts = np.zeros((26, 3), dtype=np.float64)
    pts[11] = [-0.5 * bones["hip_width"], 0.95, 0.0]
    pts[12] = [0.5 * bones["hip_width"], 0.95, 0.0]
    pts[13] = pts[11] + [0.0, -bones["left_femur"], 0.0]
    pts[14] = pts[12] + [0.0, -bones["right_femur"], 0.0]
    pts[15] = pts[13] + [0.0, -bones["left_tibia"], 0.0]
    pts[16] = pts[14] + [0.0, -bones["right_tibia"], 0.0]

    pts[5] = [-0.5 * bones["shoulder_width"], 1.42, 0.0]
    pts[6] = [0.5 * bones["shoulder_width"], 1.42, 0.0]
    pts[7] = pts[5] + [-bones["left_upper_arm"], 0.0, 0.0]
    pts[8] = pts[6] + [bones["right_upper_arm"], 0.0, 0.0]
    pts[9] = pts[7] + [-bones["left_forearm"], 0.0, 0.0]
    pts[10] = pts[8] + [bones["right_forearm"], 0.0, 0.0]
    return pts


def test_overstretched_and_compressed_limbs_clamped() -> None:
    bones = _sample_bones()
    tol = 0.08
    pts = _nominal_skeleton(bones)
    val = np.ones(26, dtype=bool)

    # Overstretch left_femur (0.40 -> 0.55), compress right_femur (0.40 -> 0.25)
    pts[13] = pts[11] + [0.0, -0.55, 0.0]
    pts[15] = pts[13] + [0.0, -0.38, 0.0]
    pts[14] = pts[12] + [0.0, -0.25, 0.0]
    pts[16] = pts[14] + [0.0, -0.38, 0.0]

    # Overstretch left_upper_arm (0.26 -> 0.45), compress right_forearm (0.24 -> 0.12)
    pts[7] = pts[5] + [-0.45, 0.0, 0.0]
    pts[9] = pts[7] + [-0.24, 0.0, 0.0]
    pts[10] = pts[8] + [0.12, 0.0, 0.0]

    # Keep right_upper_arm slightly varied (+4%, within +/-8%) -> must remain untouched
    pts[8] = pts[6] + [bones["right_upper_arm"] * 1.04, 0.0, 0.0]
    pts[10] = pts[8] + [0.12, 0.0, 0.0]
    orig_r_elbow = pts[8].copy()

    out = apply_bone_length_constraints(pts, val, bones, tol=tol)

    assert np.linalg.norm(out[13] - out[11]) == pytest.approx(bones["left_femur"] * (1.0 + tol), abs=1e-9)
    assert np.linalg.norm(out[14] - out[12]) == pytest.approx(bones["right_femur"] * (1.0 - tol), abs=1e-9)
    assert np.linalg.norm(out[7] - out[5]) == pytest.approx(bones["left_upper_arm"] * (1.0 + tol), abs=1e-9)
    assert np.linalg.norm(out[10] - out[8]) == pytest.approx(bones["right_forearm"] * (1.0 - tol), abs=1e-9)
    np.testing.assert_allclose(out[8], orig_r_elbow, atol=1e-12)


def test_hierarchical_propagation_hip_to_knee_to_ankle() -> None:
    bones = _sample_bones()
    tol = 0.08
    pts = _nominal_skeleton(bones)
    val = np.ones(26, dtype=bool)

    # Pull left_knee down way too far while left_ankle sits at its original y:
    # clamping hip -> knee lifts knee back up, which would stretch knee -> ankle unless propagated.
    pts[13] = pts[11] + [0.0, -0.70, 0.0]
    pts[15] = pts[11] + [0.0, -0.78, 0.0]  # initially 0.08m below knee, after knee lift becomes 0.348m (>0.4104 or <0.3496)

    out = apply_bone_length_constraints(pts, val, bones, tol=tol)

    femur_dist = float(np.linalg.norm(out[13] - out[11]))
    tibia_dist = float(np.linalg.norm(out[15] - out[13]))
    assert femur_dist == pytest.approx(bones["left_femur"] * (1.0 + tol), abs=1e-9)
    assert bones["left_tibia"] * (1.0 - tol) - 1e-9 <= tibia_dist <= bones["left_tibia"] * (1.0 + tol) + 1e-9
    assert tibia_dist == pytest.approx(bones["left_tibia"] * (1.0 - tol), abs=1e-9)


def test_symmetric_hip_and_shoulder_width_preserves_midpoint() -> None:
    bones = _sample_bones()
    tol = 0.08
    pts = _nominal_skeleton(bones)
    val = np.ones(26, dtype=bool)

    # Asymmetric offset pelvis midpoint at (0.30, 0.95, 0.10) with overstretched width 0.36m
    pelvis_mid = np.array([0.30, 0.95, 0.10], dtype=np.float64)
    pts[11] = pelvis_mid + [-0.18, 0.0, 0.0]
    pts[12] = pelvis_mid + [0.18, 0.0, 0.0]

    # Compressed shoulder width 0.20m around (0.10, 1.42, -0.05)
    sh_mid = np.array([0.10, 1.42, -0.05], dtype=np.float64)
    pts[5] = sh_mid + [-0.10, 0.0, 0.0]
    pts[6] = sh_mid + [0.10, 0.0, 0.0]

    out = apply_bone_length_constraints(pts, val, bones, tol=tol)

    out_pelvis_mid = 0.5 * (out[11] + out[12])
    out_sh_mid = 0.5 * (out[5] + out[6])
    np.testing.assert_allclose(out_pelvis_mid, pelvis_mid, atol=1e-9)
    np.testing.assert_allclose(out_sh_mid, sh_mid, atol=1e-9)
    assert np.linalg.norm(out[12] - out[11]) == pytest.approx(bones["hip_width"] * (1.0 + tol), abs=1e-9)
    assert np.linalg.norm(out[6] - out[5]) == pytest.approx(bones["shoulder_width"] * (1.0 - tol), abs=1e-9)


def test_invalid_joints_missing_keys_and_zero_vectors_safe() -> None:
    bones = {
        "hip_width": 0.20,
        "left_femur": 0.0,       # non-positive -> skip
        "right_femur": -0.40,    # negative -> skip
        "left_tibia": float("nan"),  # NaN -> skip
        "right_tibia": 0.38,
        "left_upper_arm": 0.26,
        # shoulder_width, right_upper_arm, forearms missing
    }
    pts = _nominal_skeleton(_sample_bones())
    val = np.ones(26, dtype=bool)

    # Zero-length vector: left_elbow == left_shoulder
    pts[7] = pts[5].copy()
    # Invalid child: right_ankle invalid -> skip
    val[16] = False
    pts[16] = [99.0, 99.0, 99.0]
    # NaN coordinate on right_hip while valid_mask=True -> skip safely without spreading NaNs
    pts[12] = [np.nan, 0.95, 0.0]

    out = apply_bone_length_constraints(pts, val, bones, tol=0.08)

    np.testing.assert_allclose(out[7], pts[7], atol=1e-12)
    np.testing.assert_allclose(out[16], pts[16], atol=1e-12)
    np.testing.assert_allclose(out[12, 1:], pts[12, 1:], atol=1e-12)
    assert np.isnan(out[12, 0])
    # All finite inputs must stay finite
    finite_mask = np.isfinite(pts)
    assert np.all(np.isfinite(out[finite_mask]))


def test_noop_when_none_empty_or_negative_tol() -> None:
    bones = _sample_bones()
    pts = _nominal_skeleton(bones)
    pts[13] = pts[11] + [0.0, -0.75, 0.0]  # blatantly stretched
    val = np.ones(26, dtype=bool)

    out_none = apply_bone_length_constraints(pts, val, None, tol=0.08)
    out_empty = apply_bone_length_constraints(pts, val, {}, tol=0.08)
    out_neg = apply_bone_length_constraints(pts, val, bones, tol=-0.01)

    np.testing.assert_array_equal(out_none, pts)
    np.testing.assert_array_equal(out_empty, pts)
    np.testing.assert_array_equal(out_neg, pts)

    # Inside SkeletonFilter with None or tol < 0 -> no constraint clamping applied
    pts_18 = _nominal_skeleton(bones)
    pts_18[13] = pts_18[11] + [0.0, -bones["left_femur"] * 1.18, 0.0]
    flt_none = SkeletonFilter(preset="snappy", bone_lengths_m=None, bone_length_tol=0.08)
    flt_neg = SkeletonFilter(
        preset="snappy",
        bone_lengths_m=bones,
        soft_bone_deadband=0.30,
        bone_length_tol=-1.0,
    )
    flt_pos = SkeletonFilter(
        preset="snappy",
        bone_lengths_m=bones,
        soft_bone_deadband=0.30,
        bone_length_tol=0.08,
    )
    res_none = flt_none.update(pts_18, val, ts=0.0)
    res_neg = flt_neg.update(pts_18, val, ts=0.0)
    res_pos = flt_pos.update(pts_18, val, ts=0.0)
    np.testing.assert_allclose(res_none.points_3d_m[13], pts_18[13], atol=1e-9)
    np.testing.assert_allclose(res_neg.points_3d_m[13], pts_18[13], atol=1e-9)
    assert float(np.linalg.norm(res_pos.points_3d_m[13] - res_pos.points_3d_m[11])) == pytest.approx(
        bones["left_femur"] * 1.08, abs=1e-6
    )


def test_skeleton_filter_dynamic_update_and_cli_flag() -> None:
    bones = _sample_bones()
    pts = _nominal_skeleton(bones)
    val = np.ones(26, dtype=bool)

    flt = SkeletonFilter(preset="snappy", bone_lengths_m=None, bone_length_tol=0.08)
    # First frame: no bone lengths yet -> stretched knee (0.60m vs 0.40m) stays at 0.60m
    pts_stretched = pts.copy()
    pts_stretched[13] = pts_stretched[11] + [0.0, -0.60, 0.0]
    res_before = flt.update(pts_stretched, val, ts=0.0)
    assert np.linalg.norm(res_before.points_3d_m[13] - res_before.points_3d_m[11]) == pytest.approx(0.60, abs=1e-6)

    # Runtime T-Pose alignment updates bone lengths -> next frame clamps to <= 0.40 * 1.08 = 0.432m
    flt.set_bone_lengths(bones)
    res_after = flt.update(pts_stretched, val, ts=1.0 / 30.0)
    femur_after = float(np.linalg.norm(res_after.points_3d_m[13] - res_after.points_3d_m[11]))
    assert femur_after <= bones["left_femur"] * 1.08 + 1e-6

    args_default = parse_args([])
    assert args_default.bone_length_tol == pytest.approx(0.08)

    args_custom = parse_args(["--bone-length-tol", "-0.1"])
    assert args_custom.bone_length_tol == pytest.approx(-0.1)
