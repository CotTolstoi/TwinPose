"""Unit tests for calibration intrinsics and alignment floor sanity validators."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from tracker_stage1.calibration import (
    CameraCalibration,
    load_calibration,
    validate_intrinsics_sanity,
)
from tracker_stage2.alignment import WorldAlignment, validate_alignment_sanity


def _make_cam(
    name: str,
    index: int,
    width: int = 1280,
    height: int = 720,
    K: np.ndarray | None = None,
    rvec: np.ndarray | None = None,
    tvec: np.ndarray | None = None,
) -> CameraCalibration:
    if K is None:
        K = np.array([[900.0, 0.0, width / 2.0], [0.0, 900.0, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    if rvec is None:
        rvec = np.zeros((3, 1), dtype=np.float64)
    else:
        rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
    if tvec is None:
        tvec = np.zeros((3, 1), dtype=np.float64)
    else:
        tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
    R, _ = cv2.Rodrigues(rvec)
    P_norm = np.hstack([R, tvec])
    world_pos = (-R.T @ tvec).reshape(3)
    return CameraCalibration(
        name=name,
        index=index,
        width=width,
        height=height,
        K=np.asarray(K, dtype=np.float64).reshape(3, 3),
        dist=np.zeros(5, dtype=np.float64),
        rvec=rvec,
        tvec=tvec,
        R=R,
        P_norm=P_norm,
        world_position=world_pos,
    )


def _identity_unity_alignment(origin_cv_mm: np.ndarray) -> WorldAlignment:
    # OpenCV +X right, +Y down, +Z forward -> Unity +X right, +Y up, +Z forward
    M = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return WorldAlignment(
        M_cv_to_unity=M,
        origin_cv_mm=np.asarray(origin_cv_mm, dtype=np.float64).reshape(3),
        scale_factor=1.0,
    )


def test_clean_intrinsics_and_above_floor_cameras_zero_warnings() -> None:
    K_a = np.array([[980.0, 0.0, 640.0], [0.0, 980.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_b = np.array([[910.0, 0.0, 639.5], [0.0, 910.0, 359.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    assert validate_intrinsics_sanity(K_a, (1280, 720), cam_label="cam_a") == []
    assert validate_intrinsics_sanity(K_b, (1280, 720), cam_label="cam_b") == []

    cam_a = _make_cam("111f", 0, K=K_a)
    # Place cam_b 1000 mm to the right and 200 mm higher in CV frame (smaller Y = higher in Unity)
    cam_b = _make_cam("0002", 1, K=K_b, tvec=np.array([-1000.0, 200.0, 0.0]))
    # Floor at Y_cv = 1200 mm -> cam_a at Y_unity = +1.2 m, cam_b at Y_unity = +1.4 m
    aln = _identity_unity_alignment(np.array([0.0, 1200.0, 2000.0]))
    assert validate_alignment_sanity(aln, [cam_a, cam_b]) == []


def test_intrinsics_sanity_warning_codes() -> None:
    # 1. Non-positive or non-finite K
    K_zero_fx = np.array([[0.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    codes_zero = {w["code"] for w in validate_intrinsics_sanity(K_zero_fx, (1280, 720), "cam_a")}
    assert "fx_fy_non_positive_or_non_finite" in codes_zero

    K_nan = np.array([[900.0, 0.0, 640.0], [0.0, np.nan, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    codes_nan = {w["code"] for w in validate_intrinsics_sanity(K_nan, (1280, 720), "cam_a")}
    assert "fx_fy_non_positive_or_non_finite" in codes_nan

    # 2. Principal point cx > 20% away from W/2 (0.8W > 0.7W)
    K_bad_cx = np.array([[900.0, 0.0, 1024.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    w_cx = validate_intrinsics_sanity(K_bad_cx, (1280, 720), "cam_a")
    assert [w["code"] for w in w_cx] == ["cx_over_20_percent_away_from_center"]

    # 3. Principal point cy > 20% away from H/2 (0.15H < 0.3H)
    K_bad_cy = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 108.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    w_cy = validate_intrinsics_sanity(K_bad_cy, (1280, 720), "cam_b")
    assert [w["code"] for w in w_cy] == ["cy_over_20_percent_away_from_center"]

    # 4. Excessive aspect skew |fx - fy| / max(fx, fy) > 0.20
    K_skew = np.array([[1000.0, 0.0, 640.0], [0.0, 750.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    w_skew = validate_intrinsics_sanity(K_skew, (1280, 720), "cam_b")
    assert [w["code"] for w in w_skew] == ["fx_vs_fy_over_20_percent"]


def test_camera_under_floor_via_r_and_t() -> None:
    # Floor is at Y_cv = 0 mm.
    aln = _identity_unity_alignment(np.array([0.0, 0.0, 2000.0]))

    # Case A: cam_a optical center at [0, 0, 0] -> y_unity = 0.0 (not under floor)
    # Rotate cam_b by 90 deg around Z: R = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    # Want cam_b optical center -R.T @ t = [0, +350, 0] mm (below floor in CV Y-down -> y_unity = -0.35 m)
    # => t = -R @ [0, 350, 0] = [350, 0, 0]
    cam_a = _make_cam("111f", 0)
    rvec_b = np.array([0.0, 0.0, np.pi / 2.0], dtype=np.float64)
    tvec_b = np.array([350.0, 0.0, 0.0], dtype=np.float64)
    cam_b = _make_cam("0002", 1, rvec=rvec_b, tvec=tvec_b)

    warnings = validate_alignment_sanity(aln, [cam_a, cam_b])
    assert len(warnings) == 1
    assert warnings[0]["code"] == "camera_under_floor"
    assert warnings[0]["camera"] == "cam_b (0002)"
    assert warnings[0]["camera_y_m"] == pytest.approx(-0.35, abs=1e-6)

    # Case B: cam_a itself below floor (floor at Y_cv = -500 mm => cam_a at y_unity = -0.50 m)
    aln_high_floor = _identity_unity_alignment(np.array([0.0, -500.0, 2000.0]))
    warnings_both = validate_alignment_sanity(aln_high_floor, [cam_a, cam_b])
    assert [w["code"] for w in warnings_both] == ["camera_under_floor", "camera_under_floor"]
    assert warnings_both[0]["camera"] == "cam_a (111f)"
    assert warnings_both[0]["camera_y_m"] == pytest.approx(-0.50, abs=1e-6)
    assert warnings_both[1]["camera"] == "cam_b (0002)"
    assert warnings_both[1]["camera_y_m"] == pytest.approx(-0.85, abs=1e-6)


def test_workspace_calibration_and_alignment_sanity_readonly() -> None:
    cal_path = Path("calibration.toml")
    aln_path = Path("tpose_alignment.json")
    if not (cal_path.is_file() and aln_path.is_file()):
        pytest.skip("calibration.toml or tpose_alignment.json missing")

    cams = load_calibration(cal_path)
    aln, _ = WorldAlignment.load(aln_path)

    intr_warnings = []
    for idx, cam in enumerate(cams):
        intr_warnings.extend(
            validate_intrinsics_sanity(cam.K, (cam.width, cam.height), cam_label=f"cam_{idx}_{cam.name}")
        )
    aln_warnings = validate_alignment_sanity(aln, cams)
    assert intr_warnings == []
    assert aln_warnings == []
