"""Unit tests for torso anti-swap/width gate and single-view ray-sphere fallback."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from tracker_stage1.calibration import load_calibration
from tracker_stage2.alignment import WorldAlignment
from tracker_stage2.filtering import (
    SkeletonFilter,
    build_unity_ray,
    extract_single_view_rays,
    intersect_ray_sphere,
    solve_ray_depth,
)


def _base_skeleton(hip_w: float = 0.20, sh_w: float = 0.34) -> np.ndarray:
    pts = np.zeros((26, 3), dtype=np.float64)
    pts[0] = [0.0, 1.62, 0.06]
    pts[17] = [0.0, 1.66, 0.0]
    pts[18] = [0.0, 1.44, 0.0]
    pts[19] = [0.0, 0.96, 0.0]
    pts[5] = [-0.5 * sh_w, 1.40, 0.0]
    pts[6] = [0.5 * sh_w, 1.40, 0.0]
    pts[7] = [-0.26, 1.16, 0.02]
    pts[8] = [0.26, 1.16, 0.02]
    pts[9] = [-0.30, 0.94, 0.08]
    pts[10] = [0.30, 0.94, 0.08]
    pts[11] = [-0.5 * hip_w, 0.95, 0.0]
    pts[12] = [0.5 * hip_w, 0.95, 0.0]
    pts[13] = [-0.11, 0.54, 0.02]
    pts[14] = [0.11, 0.54, 0.02]
    pts[15] = [-0.11, 0.14, 0.0]
    pts[16] = [0.11, 0.14, 0.0]
    return pts


def test_intersect_ray_sphere_two_roots_tangent_miss_and_behind() -> None:
    center = np.array([0.0, 0.50, 0.0], dtype=np.float64)
    radius = 0.40
    ray_origin = np.array([0.0, 0.50, 2.0], dtype=np.float64)
    ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    # 2 roots at z=+0.40 and z=-0.40 -> disambiguate using prev_pos
    near_front = intersect_ray_sphere(ray_origin, ray_dir, center, radius, prev_pos=np.array([0.0, 0.50, 0.35]))
    near_back = intersect_ray_sphere(ray_origin, ray_dir, center, radius, prev_pos=np.array([0.0, 0.50, -0.35]))
    assert near_front is not None and near_front == pytest.approx([0.0, 0.50, 0.40], abs=1e-6)
    assert near_back is not None and near_back == pytest.approx([0.0, 0.50, -0.40], abs=1e-6)

    # Near-tangent miss by 20 mm (<= 35 mm tolerance) projects onto sphere surface at radius
    miss_20mm = intersect_ray_sphere(
        np.array([0.42, 0.50, 2.0]),
        ray_dir,
        center,
        radius,
        miss_tol_m=0.035,
    )
    assert miss_20mm is not None
    assert float(np.linalg.norm(miss_20mm - center)) == pytest.approx(radius, abs=1e-6)
    assert miss_20mm == pytest.approx([0.40, 0.50, 0.0], abs=1e-6)

    # Far miss (60 mm > 35 mm) is rejected
    miss_60mm = intersect_ray_sphere(
        np.array([0.46, 0.50, 2.0]),
        ray_dir,
        center,
        radius,
        miss_tol_m=0.035,
    )
    assert miss_60mm is None

    # Sphere behind camera is rejected
    behind = intersect_ray_sphere(
        np.array([0.0, 0.50, -2.0]),
        np.array([0.0, 0.0, -1.0]),
        center,
        radius,
    )
    assert behind is None


def test_calibrated_ray_sphere_recovery_and_jump_gate_fallback() -> None:
    cal_path = Path("calibration.toml")
    aln_path = Path("tpose_alignment.json")
    if not (cal_path.is_file() and aln_path.is_file()):
        pytest.skip("calibration.toml or tpose_alignment.json missing")

    cams = load_calibration(cal_path)
    cam_a, cam_b = cams[0], cams[1]
    aln, _ = WorldAlignment.load(aln_path)

    flt = SkeletonFilter(
        preset="balanced",
        bone_lengths_m=aln.bone_lengths_m,
        enable_single_view_ray_sphere=True,
    )
    flt_ref = SkeletonFilter(
        preset="balanced",
        bone_lengths_m=aln.bone_lengths_m,
        enable_single_view_ray_sphere=False,
    )

    # Build a skeleton using exact calibrated left_femur & left_tibia lengths
    pts = _base_skeleton(
        hip_w=aln.bone_lengths_m["hip_width"],
        sh_w=aln.bone_lengths_m["shoulder_width"],
    )
    femur_len = aln.bone_lengths_m["left_femur"]
    tibia_len = aln.bone_lengths_m["left_tibia"]
    pts[13] = pts[11] + np.array([0.0, -femur_len, 0.0], dtype=np.float64)
    pts[15] = pts[13] + np.array([0.0, -tibia_len, 0.0], dtype=np.float64)
    val = np.ones(26, dtype=bool)

    # Seed both filters for 3 frames with 2-cam DLT
    t = 0.0
    for _ in range(3):
        flt.update(pts, val, t)
        flt_ref.update(pts, val, t)
        t += 1.0 / 30.0

    # Now simulate 0.50 s (15 frames > 150 ms parent-hold!) where Cam B loses left ankle (15),
    # while Cam A still observes left ankle cleanly as the ankle swings forward slightly.
    for step in range(15):
        angle = 0.03 * (step + 1)
        pts_step = pts.copy()
        pts_step[15] = pts_step[13] + tibia_len * np.array([0.0, -math.cos(angle), math.sin(angle)], dtype=np.float64)

        ankle_cv = aln.unity_to_cv(pts_step[15]).reshape(1, 1, 3)
        proj_a, _ = cv2.projectPoints(ankle_cv, cam_a.rvec, cam_a.tvec, cam_a.K, cam_a.dist)
        kpts_a = np.zeros((26, 2), dtype=np.float64)
        kpts_b = np.zeros((26, 2), dtype=np.float64)
        scores_a = np.full(26, 0.90, dtype=np.float64)
        scores_b = np.full(26, 0.90, dtype=np.float64)
        kpts_a[15] = proj_a.reshape(2)
        scores_b[15] = 0.10  # occluded in Cam B

        # Direct calibrated ray-sphere recovery must match ground-truth 3D < 2 mm
        ro, rd = build_unity_ray(kpts_a[15], cam_a, aln)  # type: ignore[misc]
        cand_raw = intersect_ray_sphere(ro, rd, pts_step[13], tibia_len, prev_pos=pts_step[15])
        assert cand_raw is not None
        assert float(np.linalg.norm(cand_raw - pts_step[15])) < 0.002

        val_dlt = val.copy()
        val_dlt[15] = False
        pts_dlt = pts_step.copy()
        pts_dlt[15] = np.nan

        rays = extract_single_view_rays(kpts_a, scores_a, kpts_b, scores_b, val_dlt, cam_a, cam_b, aln, min_score=0.55)
        assert 15 in rays

        res = flt.update(pts_dlt, val_dlt, t, single_view_rays=rays)
        res_ref = flt_ref.update(pts_step, val, t)
        assert res.valid[15]
        assert res.ray_sphere_joints == 1
        assert float(np.linalg.norm(res.points_3d_m[15] - res_ref.points_3d_m[15])) < 0.025
        t += 1.0 / 30.0

    # Verify strict ray_sphere_max_jump_m rejects a sudden wild single-view ray and falls back to parent-hold
    far_target = pts[13] + np.array([0.0, 0.0, tibia_len], dtype=np.float64)  # >0.4m away from ankle
    far_cv = aln.unity_to_cv(far_target).reshape(1, 1, 3)
    proj_far, _ = cv2.projectPoints(far_cv, cam_a.rvec, cam_a.tvec, cam_a.K, cam_a.dist)
    ray_far = build_unity_ray(proj_far.reshape(2), cam_a, aln)
    assert ray_far is not None

    val_dlt = val.copy()
    val_dlt[15] = False
    pts_dlt = pts.copy()
    pts_dlt[15] = np.nan
    res_jump = flt.update(pts_dlt, val_dlt, t, single_view_rays={15: ray_far})
    assert res_jump.ray_sphere_joints == 0
    assert res_jump.valid[15]  # safely held via parent-relative hold
    assert res_jump.held_joints >= 1


def test_solve_ray_depth_exact_and_stable_near_tangent() -> None:
    parent = np.array([0.0, 0.50, 0.0], dtype=np.float64)
    origin = np.array([0.0, 0.50, 3.0], dtype=np.float64)

    # A well-conditioned ray recovers a joint whose prediction is off along the ray.
    joint = parent + 0.35 * np.array([0.0, -math.sin(0.5), math.cos(0.5)])
    ray = (joint - origin) / np.linalg.norm(joint - origin)
    found = solve_ray_depth(origin, ray, parent, 0.35, joint - 0.03 * ray, pred_sigma_m=0.3)
    assert found is not None
    assert float(np.linalg.norm(found - joint)) < 0.003

    # A bone seen side-on with a 10 mm lateral error: the exact intersection jumps in depth, the solver does not.
    joint = parent + np.array([0.0, -0.35, 0.0])
    ray = joint + np.array([0.0, 0.010, 0.0]) - origin
    ray /= np.linalg.norm(ray)
    sphere = intersect_ray_sphere(origin, ray, parent, 0.35, prev_pos=joint)
    found = solve_ray_depth(origin, ray, parent, 0.35, joint, pred_sigma_m=0.05)
    assert sphere is not None and found is not None
    assert float(np.linalg.norm(sphere - joint)) > 0.05
    assert float(np.linalg.norm(found - joint)) < 0.02

    # Behind the camera is rejected.
    assert solve_ray_depth(origin, -ray, parent, 0.35, joint, pred_sigma_m=0.05) is None


def test_foot_points_follow_one_camera_through_a_long_occlusion() -> None:
    origin = np.array([0.0, 1.0, 3.0], dtype=np.float64)
    feet = {20: np.array([0.02, -0.08, 0.16]), 24: np.array([0.0, -0.07, -0.05])}
    flt = SkeletonFilter(bone_lengths_m={"left_femur": 0.41, "left_tibia": 0.40}, max_hold_ms=150.0)
    pts = _base_skeleton()
    val = np.zeros(26, dtype=bool)
    val[[*range(17), 20, 24]] = True
    t = 0.0
    for step in range(45):
        pts[15] = [-0.11, 0.14, 0.004 * step]
        for j, offset in feet.items():
            pts[j] = pts[15] + offset
        rays = None
        if step >= 20:
            val[[20, 24]] = False
            rays = {j: (origin, (pts[j] - origin) / np.linalg.norm(pts[j] - origin)) for j in feet}
        res = flt.update(np.where(val[:, None], pts, np.nan), val, t, single_view_rays=rays)
        t += 1.0 / 30.0
    assert res.ray_sphere_joints == 2
    for j in feet:
        assert res.valid[j]
        assert float(np.linalg.norm(res.points_3d_m[j] - pts[j])) < 0.03


def test_hold_coasts_then_stops() -> None:
    flt = SkeletonFilter(bone_lengths_m={"left_femur": 0.41, "left_tibia": 0.40}, max_hold_ms=300.0)
    pts = _base_skeleton()
    val = np.ones(26, dtype=bool)
    step_z = 0.04
    for i in range(10):
        pts[15, 2] = step_z * (i - 9)
        last = flt.update(pts, val, i / 30.0).points_3d_m[15].copy()
    val[15] = False
    held = [flt.update(pts, val, i / 30.0).points_3d_m[15].copy() for i in range(10, 18)]
    travel = [float(p[2] - last[2]) for p in held]
    assert 0.25 * step_z < travel[0] < step_z
    assert travel[-1] < 1.25 * step_z
    assert travel[-1] - travel[-2] < 0.002


def test_torso_antiswap_and_width_gate_immune_to_360_spin() -> None:
    bones = {"hip_width": 0.20, "shoulder_width": 0.34}
    flt = SkeletonFilter(preset="balanced", bone_lengths_m=bones, enable_torso_gate=True)
    pts0 = _base_skeleton(hip_w=0.20, sh_w=0.34)
    val = np.ones(26, dtype=bool)

    # 1. Smooth 360-degree spin over 45 frames (1.5 s at 30 Hz -> 8 deg/frame): ZERO false triggers!
    t = 0.0
    for i in range(46):
        ang = math.radians(8.0 * i)
        c, s = math.cos(ang), math.sin(ang)
        R_y = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
        pts_rot = pts0 @ R_y.T
        res = flt.update(pts_rot, val, t)
        assert res.torso_swaps_recovered == 0
        assert res.torso_width_rejects == 0
        assert res.valid[5] and res.valid[6] and res.valid[11] and res.valid[12]
        t += 1.0 / 30.0

    # 2. Sudden L/R swap on hips (11 <-> 12) and shoulders (5 <-> 6) must be recovered cleanly
    pts_swapped = pts0.copy()
    pts_swapped[11], pts_swapped[12] = pts0[12].copy(), pts0[11].copy()
    pts_swapped[5], pts_swapped[6] = pts0[6].copy(), pts0[5].copy()
    res_swap = flt.update(pts_swapped, val, t)
    assert res_swap.torso_swaps_recovered == 2
    assert res_swap.torso_width_rejects == 0
    assert res_swap.points_3d_m[11, 0] < 0.0
    assert res_swap.points_3d_m[12, 0] > 0.0
    assert res_swap.points_3d_m[5, 0] < 0.0
    assert res_swap.points_3d_m[6, 0] > 0.0
    t += 1.0 / 30.0

    # 3. Single-side hip spike (right hip shoots out to +0.42m, width = 0.52m > 1.45*0.20)
    # Must reject only right hip (12) and keep left hip (11) valid!
    pts_spike = pts0.copy()
    pts_spike[12, 0] = 0.42
    res_spike = flt.update(pts_spike, val, t)
    assert res_spike.torso_width_rejects == 1
    assert res_spike.valid[11]
    assert float(abs(res_spike.points_3d_m[11, 0] - (-0.10))) < 0.03
