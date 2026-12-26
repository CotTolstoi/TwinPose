"""Two-step OpenCV ChArUco stereo calibration utility (mono intrinsics + CALIB_FIX_INTRINSIC)."""

from __future__ import annotations

import argparse
import json
import math
import textwrap
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tracker_stage1.calibration import (
    CameraCalibration,
    backup_file,
    calibration_for_source,
    is_stream_url,
    load_calibration,
    parse_camera_source,
    validate_intrinsics_sanity,
)
from tracker_stage1.capture import CameraStream, LatestFrameCapture, SyncBuffer, TimestampedFrame
from tracker_stage1.twincam import is_twincam_url
from tracker_stage2.sync_engine import FreshASyncBuffer

BOARD_SQUARES_X = 5
BOARD_SQUARES_Y = 3
BOARD_SQUARE_LENGTH_MM = 55.0
BOARD_MARKER_LENGTH_MM = 44.0
BOARD_ARUCO_DICT = 2  # cv2.aruco.DICT_4X4_250

CAMERA_PROFILES: dict[str, dict[str, Any]] = {
    "a": {"name": "111f", "index": 0, "width": 640, "height": 480, "fps": 30},
    "b": {"name": "0002", "index": 2, "width": 1280, "height": 720, "fps": 60},
}

# Limits for saving a mono result without asking. In simulation 99% of good sets (board at 0.35-1.2 m, tilted up to
# 30-45 deg) pass both, and sets with the board nearly flat to the camera or beyond 1.5 m do not. On the real rig good
# results differed by up to 14% and the two ruined ones by 60% and 125%.
MONO_MAX_FX_CHANGE = 1.20
MONO_MAX_FX_STD_PCT = 4.0
MONO_DFOV_RANGE_DEG = (35.0, 110.0)

NO_PAIR_HINT_S = 2.0


@dataclass(slots=True)
class BoardConfig:
    """ChArUco board geometry specification in millimeters."""

    squares_x: int = BOARD_SQUARES_X
    squares_y: int = BOARD_SQUARES_Y
    square_length_mm: float = BOARD_SQUARE_LENGTH_MM
    marker_length_mm: float = BOARD_MARKER_LENGTH_MM
    aruco_dictionary_enum: int = BOARD_ARUCO_DICT
    legacy_pattern: bool = False


def create_charuco_detector(
    cfg: BoardConfig | None = None,
) -> tuple[cv2.aruco.CharucoBoard, cv2.aruco.CharucoDetector]:
    """Create OpenCV 5.1 CharucoBoard and CharucoDetector with subpixel refinement."""
    cfg = cfg or BoardConfig()
    dictionary = cv2.aruco.getPredefinedDictionary(cfg.aruco_dictionary_enum)
    board = cv2.aruco.CharucoBoard(
        (cfg.squares_x, cfg.squares_y),
        float(cfg.square_length_mm),
        float(cfg.marker_length_mm),
        dictionary,
    )
    if cfg.legacy_pattern and hasattr(board, "setLegacyPattern"):
        board.setLegacyPattern(True)

    detector = cv2.aruco.CharucoDetector(board)
    det_params = detector.getDetectorParameters()
    det_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector.setDetectorParameters(det_params)
    return board, detector


def detect_charuco(
    detector: cv2.aruco.CharucoDetector,
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect ChArUco corners, normalizing output to (N, 2) float32 and (N,) int32."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    ch_corners, ch_ids, _, _ = detector.detectBoard(gray)
    if ch_corners is None or ch_ids is None or len(ch_ids) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    return (
        np.asarray(ch_corners, dtype=np.float32).reshape(-1, 2),
        np.asarray(ch_ids, dtype=np.int32).reshape(-1),
    )


def compute_corner_motion(
    prev_corners: np.ndarray,
    prev_ids: np.ndarray,
    curr_corners: np.ndarray,
    curr_ids: np.ndarray,
    min_shared: int = 3,
) -> float:
    """Return max pixel displacement of shared ChArUco corners between frames."""
    if prev_ids.size < min_shared or curr_ids.size < min_shared:
        return float("inf")
    common, idx_p, idx_c = np.intersect1d(prev_ids, curr_ids, return_indices=True)
    if common.size < min_shared:
        return float("inf")
    disp = np.linalg.norm(curr_corners[idx_c] - prev_corners[idx_p], axis=1)
    return float(np.max(disp))


def _sample_signature(corners: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute centroid and bounding diagonal of detected corners for spatial diversity."""
    centroid = np.mean(corners, axis=0)
    span = float(np.linalg.norm(np.max(corners, axis=0) - np.min(corners, axis=0)))
    return centroid, max(span, 1.0)


def _is_spatially_distinct(
    corners: np.ndarray,
    prior_sigs: list[tuple[np.ndarray, float]],
    min_centroid_shift_px: float = 35.0,
    min_scale_change: float = 0.25,
) -> bool:
    if not prior_sigs:
        return True
    c_new, span_new = _sample_signature(corners)
    for c_old, span_old in prior_sigs:
        dist = float(np.linalg.norm(c_new - c_old))
        scale_diff = abs(span_new / span_old - 1.0)
        if dist < min_centroid_shift_px and scale_diff < min_scale_change:
            return False
    return True


def _zone_index(centroid: np.ndarray, width: int, height: int) -> tuple[int, int]:
    gx = min(2, max(0, int((centroid[0] / max(1, width)) * 3.0)))
    gy = min(2, max(0, int((centroid[1] / max(1, height)) * 3.0)))
    return gx, gy


def solve_mono_calibration(
    board: cv2.aruco.CharucoBoard,
    samples: list[tuple[np.ndarray, np.ndarray]],
    image_size: tuple[int, int],
    fix_aspect: bool = True,
    zero_tangent: bool = True,
    fix_principal_point: bool = True,
    fix_k2: bool = True,
) -> dict[str, Any]:
    """Calibrate single-camera intrinsics and distortion from ChArUco corner samples."""
    width, height = int(image_size[0]), int(image_size[1])
    obj_list: list[np.ndarray] = []
    img_list: list[np.ndarray] = []

    for corners, ids in samples:
        if len(ids) < 4:
            continue
        obj_pts, img_pts = board.matchImagePoints(
            corners.reshape(-1, 1, 2).astype(np.float32),
            ids.reshape(-1, 1).astype(np.int32),
        )
        if obj_pts is None or img_pts is None or len(obj_pts) < 4:
            continue
        obj_list.append(np.asarray(obj_pts, dtype=np.float32).reshape(-1, 1, 3))
        img_list.append(np.asarray(img_pts, dtype=np.float32).reshape(-1, 1, 2))

    if len(obj_list) < 3:
        raise ValueError(f"Need at least 3 valid ChArUco views for mono calibration, got {len(obj_list)}.")

    cx_init = (width - 1) / 2.0
    cy_init = (height - 1) / 2.0
    f_init = float(max(width, height))
    init_K = np.array(
        [[f_init, 0.0, cx_init], [0.0, f_init, cy_init], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    init_dist = np.zeros(5, dtype=np.float64)

    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3
    if fix_principal_point:
        flags |= cv2.CALIB_FIX_PRINCIPAL_POINT
    if fix_aspect:
        flags |= cv2.CALIB_FIX_ASPECT_RATIO
    if zero_tangent:
        flags |= cv2.CALIB_ZERO_TANGENT_DIST
    if fix_k2:
        flags |= cv2.CALIB_FIX_K2

    rms_err, K, dist, rvecs, tvecs, intr_std, _, _ = cv2.calibrateCameraExtended(
        obj_list,
        img_list,
        (width, height),
        init_K,
        init_dist,
        flags=flags,
    )

    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist_flat = np.zeros(5, dtype=np.float64)
    raw_dist = np.asarray(dist, dtype=np.float64).reshape(-1)
    dist_flat[: min(5, raw_dist.size)] = raw_dist[: min(5, raw_dist.size)]

    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    dfov_deg = 2.0 * math.degrees(math.atan2(math.hypot(width * 0.5, height * 0.5), 0.5 * (fx + fy)))

    # With a fixed aspect ratio OpenCV reports the uncertainty of the focal length for fy only.
    fx_std_pct = 100.0 * float(np.max(np.asarray(intr_std).reshape(-1)[:2])) / fx
    board_center = np.mean(board.getChessboardCorners(), axis=0)
    view_R = [cv2.Rodrigues(rvec)[0] for rvec in rvecs]
    tilts_deg = [math.degrees(math.acos(min(1.0, abs(float(R[2, 2]))))) for R in view_R]
    distances_mm = [float(R[2] @ board_center + np.ravel(tvec)[2]) for R, tvec in zip(view_R, tvecs)]

    all_img_pts = np.vstack(img_list).astype(np.float64)
    frame_corners = np.array(
        [[[0.0, 0.0]], [[width - 1.0, 0.0]], [[0.0, height - 1.0]], [[width - 1.0, height - 1.0]]],
        dtype=np.float64,
    )
    check_pts = np.vstack([all_img_pts, frame_corners])
    undist_px = cv2.undistortPoints(check_pts, K, dist_flat, P=K)
    shifts = np.linalg.norm(undist_px.reshape(-1, 2) - check_pts.reshape(-1, 2), axis=1)
    max_undistort_shift_px = float(np.max(shifts))

    return {
        "size": [width, height],
        "matrix": K.tolist(),
        "distortions": dist_flat.tolist(),
        "reproj_err_px": float(rms_err),
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "dfov_deg": float(dfov_deg),
        "max_undistort_shift_px": max_undistort_shift_px,
        "n_samples": len(obj_list),
        "fx_std_pct": fx_std_pct if math.isfinite(fx_std_pct) else None,
        "view_tilt_deg": float(np.median(tilts_deg)),
        "view_distance_mm": float(np.median(distances_mm)),
        "flags": {
            "use_intrinsic_guess": True,
            "fix_principal_point": bool(fix_principal_point),
            "fix_aspect": bool(fix_aspect),
            "zero_tangent": bool(zero_tangent),
            "fix_k2": bool(fix_k2),
            "fix_k3": True,
        },
        "calibrated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def is_valid_stereo_pair(
    board: cv2.aruco.CharucoBoard,
    ids_a: np.ndarray,
    ids_b: np.ndarray,
    min_common_corners: int = 6,
    min_span_mm: float = 1.0,
) -> bool:
    """Verify enough common corners and non-collinear 2D span on the board."""
    common_ids = np.intersect1d(ids_a, ids_b)
    if common_ids.size < min_common_corners:
        return False
    pts_3d = board.getChessboardCorners()[common_ids]
    x_span = float(np.max(pts_3d[:, 0]) - np.min(pts_3d[:, 0]))
    y_span = float(np.max(pts_3d[:, 1]) - np.min(pts_3d[:, 1]))
    return x_span > min_span_mm and y_span > min_span_mm


def compute_pair_reproj_error(
    img_a: np.ndarray,
    img_b: np.ndarray,
    K_a: np.ndarray,
    dist_a: np.ndarray,
    K_b: np.ndarray,
    dist_b: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> tuple[float, float, float]:
    """Compute symmetric DLT (combined_rms_px, cam_a_rms_px, cam_b_rms_px) for one stereo pair."""
    pts_a = np.asarray(img_a, dtype=np.float64).reshape(-1, 1, 2)
    pts_b = np.asarray(img_b, dtype=np.float64).reshape(-1, 1, 2)

    pts1_norm = cv2.undistortPoints(pts_a, K_a, dist_a).reshape(-1, 2).T
    pts2_norm = cv2.undistortPoints(pts_b, K_b, dist_b).reshape(-1, 2).T

    R_mat = np.asarray(R, dtype=np.float64).reshape(3, 3)
    t_vec = np.asarray(t, dtype=np.float64).reshape(3, 1)
    P1_norm = np.hstack([np.eye(3, dtype=np.float64), np.zeros((3, 1), dtype=np.float64)])
    P2_norm = np.hstack([R_mat, t_vec])

    pts_4d = cv2.triangulatePoints(P1_norm, P2_norm, pts1_norm, pts2_norm)
    w = pts_4d[3, :]
    if not np.all(np.isfinite(pts_4d)) or np.any(np.abs(w) < 1e-12):
        return float("inf"), float("inf"), float("inf")

    pts_3d_a = (pts_4d[:3, :] / w).T
    pts_3d_b = (R_mat @ pts_3d_a.T + t_vec).T
    if np.any(pts_3d_a[:, 2] <= 0.0) or np.any(pts_3d_b[:, 2] <= 0.0):
        return float("inf"), float("inf"), float("inf")

    rvec_a = np.zeros((3, 1), dtype=np.float64)
    tvec_a = np.zeros((3, 1), dtype=np.float64)
    rvec_b, _ = cv2.Rodrigues(R_mat)

    proj_a, _ = cv2.projectPoints(pts_3d_a.reshape(-1, 1, 3), rvec_a, tvec_a, K_a, dist_a)
    proj_b, _ = cv2.projectPoints(pts_3d_a.reshape(-1, 1, 3), rvec_b, t_vec, K_b, dist_b)

    sq_a = np.sum((proj_a.reshape(-1, 2) - pts_a.reshape(-1, 2)) ** 2, axis=1)
    sq_b = np.sum((proj_b.reshape(-1, 2) - pts_b.reshape(-1, 2)) ** 2, axis=1)
    rms_a = float(np.sqrt(np.mean(sq_a)))
    rms_b = float(np.sqrt(np.mean(sq_b)))
    rms_both = float(np.sqrt(0.5 * (np.mean(sq_a) + np.mean(sq_b))))
    return rms_both, rms_a, rms_b


def solve_stereo_calibration(
    board: cv2.aruco.CharucoBoard,
    pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    intr_a: dict[str, Any],
    intr_b: dict[str, Any],
    outlier_thresh_px: float = 2.5,
    min_pairs: int = 8,
    min_common_corners: int = 6,
) -> dict[str, Any]:
    """Solve stereo extrinsics using CALIB_FIX_INTRINSIC with iterative symmetric DLT outlier rejection."""
    K_a = np.asarray(intr_a["matrix"], dtype=np.float64).reshape(3, 3)
    dist_a = np.asarray(intr_a["distortions"], dtype=np.float64).reshape(-1)
    K_b = np.asarray(intr_b["matrix"], dtype=np.float64).reshape(3, 3)
    dist_b = np.asarray(intr_b["distortions"], dtype=np.float64).reshape(-1)
    size_a = (int(intr_a["size"][0]), int(intr_a["size"][1]))

    board_corners_3d = board.getChessboardCorners()
    active_items: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []

    for pair_idx, (c_a, ids_a, c_b, ids_b) in enumerate(pairs):
        if not is_valid_stereo_pair(board, ids_a, ids_b, min_common_corners=min_common_corners):
            continue
        common_ids, idx_a, idx_b = np.intersect1d(ids_a, ids_b, return_indices=True)
        obj_pts = board_corners_3d[common_ids].reshape(-1, 1, 3).astype(np.float32)
        img_a = c_a[idx_a].reshape(-1, 1, 2).astype(np.float32)
        img_b = c_b[idx_b].reshape(-1, 1, 2).astype(np.float32)
        active_items.append((pair_idx, obj_pts, img_a, img_b))

    if len(active_items) < 3:
        raise ValueError(f"Need at least 3 valid stereo pairs, got {len(active_items)}.")

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rejected_indices: list[int] = []

    def _run_calib(items: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]) -> tuple[float, np.ndarray, np.ndarray]:
        obj_l = [it[1] for it in items]
        img_a_l = [it[2] for it in items]
        img_b_l = [it[3] for it in items]
        ret, _, _, _, _, R_mat, t_vec, _, _ = cv2.stereoCalibrate(
            obj_l,
            img_a_l,
            img_b_l,
            K_a.copy(),
            dist_a.copy(),
            K_b.copy(),
            dist_b.copy(),
            size_a,
            flags=cv2.CALIB_FIX_INTRINSIC,
            criteria=criteria,
        )
        return float(ret), np.asarray(R_mat, dtype=np.float64), np.asarray(t_vec, dtype=np.float64).reshape(3, 1)

    rms_stereo, R, t = _run_calib(active_items)

    while len(active_items) > min_pairs:
        pair_metrics = [
            compute_pair_reproj_error(it[2], it[3], K_a, dist_a, K_b, dist_b, R, t)
            for it in active_items
        ]
        pair_errs = [m[0] for m in pair_metrics]
        worst_pos = int(np.argmax(pair_errs))
        if pair_errs[worst_pos] <= outlier_thresh_px:
            break
        dropped = active_items.pop(worst_pos)
        rejected_indices.append(dropped[0])
        rms_stereo, R, t = _run_calib(active_items)

    final_metrics = [
        compute_pair_reproj_error(it[2], it[3], K_a, dist_a, K_b, dist_b, R, t)
        for it in active_items
    ]
    rms_cam_a = float(np.sqrt(np.mean([m[1] ** 2 for m in final_metrics])))
    rms_cam_b = float(np.sqrt(np.mean([m[2] ** 2 for m in final_metrics])))

    rvec_b, _ = cv2.Rodrigues(R)
    rvec_b = rvec_b.reshape(3)
    tvec_b = t.reshape(3)
    world_orientation_b = R.T
    world_position_b = (-R.T @ t.reshape(3, 1)).reshape(3)
    separation_mm = float(np.linalg.norm(world_position_b))
    convergence_deg = float(math.degrees(math.acos(float(np.clip(R[2, 2], -1.0, 1.0)))))

    return {
        "rotation": rvec_b.tolist(),
        "translation": tvec_b.tolist(),
        "R": R.tolist(),
        "world_orientation": world_orientation_b.tolist(),
        "world_position": world_position_b.tolist(),
        "reprojection_error_px": rms_stereo,
        "reprojection_error_cam_a_px": rms_cam_a,
        "reprojection_error_cam_b_px": rms_cam_b,
        "n_pairs_used": len(active_items),
        "n_pairs_rejected": len(rejected_indices),
        "rejected_pair_indices": rejected_indices,
        "separation_mm": separation_mm,
        "convergence_deg": convergence_deg,
    }


def _toml_float_list(vals: list[float]) -> str:
    return "[ " + ", ".join(repr(float(v)) for v in vals) + ",]"


def _toml_matrix(mat: list[list[float]]) -> str:
    rows = [_toml_float_list(row) for row in mat]
    return "[ " + ", ".join(rows) + ",]"


def write_calibration_toml(
    out_path: str | Path,
    intr_a: dict[str, Any],
    intr_b: dict[str, Any],
    stereo_res: dict[str, Any],
    board_cfg: BoardConfig,
    cam_a_index: int = 0,
    cam_b_index: int = 2,
    backup: bool = True,
    cam_a_source: int | str | None = None,
    cam_b_source: int | str | None = None,
) -> Path | None:
    """Write calibration.toml compatible with tracker_stage1.calibration.load_calibration."""
    target = Path(out_path)
    backup_path = backup_file(target) if backup else None

    identity_3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    now_utc = datetime.now(timezone.utc).isoformat()

    lines = [
        "[111f]",
        'name = "111f"',
        'id = "111f"',
        f"index = {int(cam_a_index)}",
    ]
    if cam_a_source is not None and is_stream_url(cam_a_source):
        lines.append(f'source = "{cam_a_source}"')
    lines.extend([
        f"size = [ {int(intr_a['size'][0])}, {int(intr_a['size'][1])},]",
        f"matrix = {_toml_matrix(intr_a['matrix'])}",
        f"distortions = {_toml_float_list(intr_a['distortions'])}",
        f"rotation = {_toml_float_list([0.0, 0.0, 0.0])}",
        f"translation = {_toml_float_list([0.0, 0.0, 0.0])}",
        f"world_orientation = {_toml_matrix(identity_3)}",
        f"world_position = {_toml_float_list([0.0, 0.0, 0.0])}",
        "",
        "[0002]",
        'name = "0002"',
        'id = "0002"',
        f"index = {int(cam_b_index)}",
    ])
    if cam_b_source is not None and is_stream_url(cam_b_source):
        lines.append(f'source = "{cam_b_source}"')
    lines.extend([
        f"size = [ {int(intr_b['size'][0])}, {int(intr_b['size'][1])},]",
        f"matrix = {_toml_matrix(intr_b['matrix'])}",
        f"distortions = {_toml_float_list(intr_b['distortions'])}",
        f"rotation = {_toml_float_list(stereo_res['rotation'])}",
        f"translation = {_toml_float_list(stereo_res['translation'])}",
        f"world_orientation = {_toml_matrix(stereo_res['world_orientation'])}",
        f"world_position = {_toml_float_list(stereo_res['world_position'])}",
        "",
        "[metadata]",
        'solver_method = "opencv_fix_intrinsic"',
        f"reprojection_error_px = {repr(float(stereo_res['reprojection_error_px']))}",
        f"reprojection_error_cam_a_px = {repr(float(stereo_res['reprojection_error_cam_a_px']))}",
        f"reprojection_error_cam_b_px = {repr(float(stereo_res['reprojection_error_cam_b_px']))}",
        f"n_pairs_used = {int(stereo_res['n_pairs_used'])}",
        f"n_pairs_rejected = {int(stereo_res['n_pairs_rejected'])}",
        f"separation_mm = {repr(float(stereo_res['separation_mm']))}",
        f"convergence_deg = {repr(float(stereo_res['convergence_deg']))}",
        f'calibrated_at_utc = "{now_utc}"',
        "",
        "[metadata.board]",
        f"squares_x = {int(board_cfg.squares_x)}",
        f"squares_y = {int(board_cfg.squares_y)}",
        f"square_length_mm = {repr(float(board_cfg.square_length_mm))}",
        f"marker_length_mm = {repr(float(board_cfg.marker_length_mm))}",
        f"aruco_dictionary_enum = {int(board_cfg.aruco_dictionary_enum)}",
        f"legacy_pattern = {'true' if board_cfg.legacy_pattern else 'false'}",
        "",
    ])

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return backup_path


def _draw_coverage_grid(canvas: np.ndarray, zone_counts: np.ndarray) -> None:
    h, w = canvas.shape[:2]
    for gx in range(1, 3):
        x = (w * gx) // 3
        cv2.line(canvas, (x, 0), (x, h), (70, 70, 70), 1)
    for gy in range(1, 3):
        y = (h * gy) // 3
        cv2.line(canvas, (0, y), (w, y), (70, 70, 70), 1)

    for gy in range(3):
        for gx in range(3):
            cnt = int(zone_counts[gy, gx])
            x0 = (w * gx) // 3 + 8
            y0 = (h * gy) // 3 + 24
            color = (80, 230, 120) if cnt > 0 else (90, 120, 230)
            cv2.putText(canvas, f"Z{gy*3+gx+1}:{cnt}", (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def _previous_fx(previous: dict[str, Any], res: dict[str, Any]) -> float | None:
    """Focal length saved earlier for this camera, in the new size and zoom; None when they cannot be compared."""
    try:
        prev = calibration_for_source(_stub_calibration(res["name"], res["index"], previous), res["source"])
    except (KeyError, TypeError, ValueError):
        return None
    return float(prev.K[0, 0]) if [prev.width, prev.height] == res["size"] else None


def mono_result_doubts(res: dict[str, Any], previous: dict[str, Any] | None) -> list[str]:
    """Reasons not to trust a mono result; empty when it can be saved without asking."""
    doubts: list[str] = []
    fx = res["fx"]
    prev_fx = _previous_fx(previous, res) if previous else None
    if prev_fx is not None and not 1.0 / MONO_MAX_FX_CHANGE <= fx / prev_fx <= MONO_MAX_FX_CHANGE:
        doubts.append(
            f"fx={fx:.0f} px is far from fx={prev_fx:.0f} px saved before for this camera. One of them is wrong, "
            f"unless the phone, lens or zoom was changed."
        )
    std_pct = res["fx_std_pct"]
    if std_pct is None or std_pct > MONO_MAX_FX_STD_PCT:
        doubts.append(
            f"The board views do not determine the focal length (uncertainty "
            f"{'unknown' if std_pct is None else f'{std_pct:.1f}%'}, limit {MONO_MAX_FX_STD_PCT:g}%): median tilt "
            f"{res['view_tilt_deg']:.0f} deg, median distance {res['view_distance_mm'] / 1000.0:.1f} m. Tilt the board "
            f"20-45 deg in different directions and hold it 0.4-1.2 m from the camera."
        )
    if not MONO_DFOV_RANGE_DEG[0] <= res["dfov_deg"] <= MONO_DFOV_RANGE_DEG[1]:
        doubts.append(
            f"fx={fx:.2f} implies unrealistic DFOV={res['dfov_deg']:.2f} deg "
            f"(expected {MONO_DFOV_RANGE_DEG[0]:.0f}..{MONO_DFOV_RANGE_DEG[1]:.0f} deg)."
        )
    return doubts


def _confirm_save(win_name: str, doubts: list[str]) -> bool:
    """Ask in a window, because the launcher runs this script without a console. Only Y saves."""
    lines = ["This calibration looks wrong and is NOT saved yet.", ""]
    for doubt in doubts:
        lines += [*textwrap.wrap(doubt, 100), ""]
    lines.append("Y = save it anyway | N / ESC = discard it and keep the previous one")
    canvas = np.full((30 + 26 * len(lines), 960, 3), 18, dtype=np.uint8)
    for row, line in enumerate(lines):
        color = (90, 120, 255) if row == 0 else (215, 215, 215)
        cv2.putText(canvas, line, (12, 32 + 26 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, canvas.shape[1], canvas.shape[0])
    cv2.imshow(win_name, canvas)
    try:
        while True:
            key = cv2.waitKey(50) & 0xFF
            if key in (ord("y"), ord("Y")):
                return True
            closed = cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1
            if closed or key in (ord("n"), ord("N"), ord("q"), ord("Q"), 27):
                return False
    finally:
        cv2.destroyAllWindows()


def run_mono(args: argparse.Namespace) -> int:
    profile = CAMERA_PROFILES[args.cam]
    cam_name = profile["name"]
    raw_source = (
        args.source
        if args.source is not None
        else (args.index if args.index is not None else profile["index"])
    )
    source = parse_camera_source(raw_source)
    if is_stream_url(source):
        req_w = int(args.width) if args.width is not None else None
        req_h = int(args.height) if args.height is not None else None
        cam_index = 0 if args.cam == "a" else 1
    else:
        req_w = profile["width"] if args.width is None else int(args.width)
        req_h = profile["height"] if args.height is None else int(args.height)
        cam_index = int(source)
    fps = profile["fps"]

    board_cfg = BoardConfig(legacy_pattern=bool(args.legacy_pattern))
    board, detector = create_charuco_detector(board_cfg)

    cap = LatestFrameCapture(source, width=req_w, height=req_h, target_fps=fps, label=cam_name)
    width, height = cap.actual_width, cap.actual_height
    win_name = f"Mono Calibration - Cam {args.cam.upper()} ({cam_name})"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    samples: list[tuple[np.ndarray, np.ndarray]] = []
    prior_sigs: list[tuple[np.ndarray, float]] = []
    zone_counts = np.zeros((3, 3), dtype=int)

    auto_capture = False
    prev_c: np.ndarray | None = None
    prev_ids: np.ndarray | None = None
    stable_streak = 0
    last_capture_ts = 0.0
    flash_until = 0.0
    aborted = False

    print(
        f"[mono] Camera {args.cam.upper()} ('{cam_name}', source={source}, {width}x{height}) ready. "
        f"SPACE=capture, A=auto, C=calibrate, Q/ESC=quit."
    )

    try:
        while True:
            ok, frame = cap.read(timeout_s=0.05)
            if not ok or frame is None:
                continue

            corners, ids = detect_charuco(detector, frame)
            motion = float("inf")
            if corners.shape[0] >= args.min_corners and prev_c is not None and prev_ids is not None:
                motion = compute_corner_motion(prev_c, prev_ids, corners, ids)
                if motion < 1.5:
                    stable_streak += 1
                else:
                    stable_streak = 0
            else:
                stable_streak = 0

            prev_c, prev_ids = corners, ids

            now = time.perf_counter()
            vis = frame.copy()
            _draw_coverage_grid(vis, zone_counts)
            if corners.shape[0] > 0:
                cv2.aruco.drawDetectedCornersCharuco(
                    vis,
                    corners.reshape(-1, 1, 2),
                    ids.reshape(-1, 1),
                    (0, 255, 0),
                )

            distinct = corners.shape[0] >= args.min_corners and _is_spatially_distinct(corners, prior_sigs)
            can_auto = (
                auto_capture
                and corners.shape[0] >= args.min_corners
                and stable_streak >= 3
                and distinct
                and (now - last_capture_ts) >= 0.45
            )

            hud_h = 54
            hud = np.full((hud_h, vis.shape[1], 3), 18, dtype=np.uint8)
            stab_txt = f"STABLE({stable_streak})" if stable_streak >= 3 else f"mot={motion:.1f}px" if math.isfinite(motion) else "wait"
            line1 = (
                f"Cam {args.cam.upper()} ({cam_name}) | Samples: {len(samples)}/{args.target_samples} | "
                f"Corners: {corners.shape[0]}/{args.min_corners}+ | {stab_txt} | Auto: {'ON' if auto_capture else 'OFF'}"
            )
            line2 = "Keys: SPACE capture | A toggle auto | C calibrate now | Q/ESC quit"
            cv2.putText(hud, line1, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 240, 140), 1, cv2.LINE_AA)
            cv2.putText(hud, line2, (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 215, 215), 1, cv2.LINE_AA)

            if now < flash_until:
                cv2.rectangle(vis, (0, 0), (vis.shape[1] - 1, vis.shape[0] - 1), (0, 255, 0), 6)

            cv2.imshow(win_name, np.vstack([vis, hud]))
            key = cv2.waitKey(1) & 0xFF

            manual_trigger = key == ord(" ")
            if key in (ord("a"), ord("A")):
                auto_capture = not auto_capture
            elif key in (ord("q"), ord("Q"), 27):
                aborted = True
                break
            elif key in (ord("c"), ord("C")):
                if len(samples) >= 3:
                    break
                print(f"[mono] Need at least 3 samples before calibrating (have {len(samples)}).")

            if (manual_trigger and corners.shape[0] >= args.min_corners) or can_auto:
                samples.append((corners.copy(), ids.copy()))
                sig = _sample_signature(corners)
                prior_sigs.append(sig)
                gx, gy = _zone_index(sig[0], width, height)
                zone_counts[gy, gx] += 1
                last_capture_ts = now
                flash_until = now + 0.15
                print(f"[mono] Captured sample {len(samples)}/{args.target_samples} (corners={corners.shape[0]}, zone={gy*3+gx+1})")
                if len(samples) >= args.target_samples:
                    break
    finally:
        cap.close()
        cv2.destroyAllWindows()

    if aborted or len(samples) < 3:
        print(f"[mono] Calibration cancelled (samples={len(samples)}).")
        return 1

    res = solve_mono_calibration(
        board,
        samples,
        (width, height),
        fix_aspect=args.fix_aspect,
        zero_tangent=args.zero_tangent,
        fix_principal_point=not args.free_principal_point,
        fix_k2=not args.fit_k2,
    )
    res["index"] = cam_index
    res["source"] = source
    res["name"] = cam_name

    out_path = Path(args.out)
    existing: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}

    doubts = mono_result_doubts(res, existing.get(cam_name))
    for doubt in doubts:
        print(f"[mono] WARNING: {doubt}", flush=True)
    if doubts and not args.force and not _confirm_save(win_name, doubts):
        print(f"[mono] NOT saved: {out_path} is unchanged. Capture again, or use --force to save without asking.")
        return 1

    if out_path.is_file():
        bak_path = backup_file(out_path)
        if bak_path is not None:
            print(f"[mono] Backed up previous intrinsics -> {bak_path}")
    existing[cam_name] = res
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    d = res["distortions"]
    print(f"[mono] Saved '{cam_name}' intrinsics -> {out_path}")
    print(
        f"  reproj_err_px={res['reproj_err_px']:.4f} px | "
        f"fx={res['fx']:.2f}, fy={res['fy']:.2f}, cx={res['cx']:.2f}, cy={res['cy']:.2f}"
    )
    print(
        f"  dist(k1,k2,p1,p2,k3)=[{d[0]:.5f}, {d[1]:.5f}, {d[2]:.5f}, {d[3]:.5f}, {d[4]:.5f}] | "
        f"DFOV={res['dfov_deg']:.2f} deg | max_undistort_shift={res['max_undistort_shift_px']:.2f} px"
    )
    if abs(d[0]) > 0.35:
        print(
            f"[mono] WARNING: Fitted |k1|={abs(d[0]):.4f} exceeds 0.35 (k1={d[0]:.5f}); "
            f"check corner spread and pose diversity."
        )
    for w in validate_intrinsics_sanity(res["matrix"], res["size"], cam_label=f"cam_{args.cam} ({cam_name})"):
        print(f"[mono] WARNING [{w['code']}]: {w['message']}")
    return 0


def _stub_calibration(name: str, index: int, intr: dict[str, Any]) -> CameraCalibration:
    w, h = int(intr["size"][0]), int(intr["size"][1])
    return CameraCalibration(
        name=name,
        index=index,
        width=w,
        height=h,
        K=np.asarray(intr["matrix"], dtype=np.float64).reshape(3, 3),
        dist=np.asarray(intr["distortions"], dtype=np.float64).reshape(-1),
        rvec=np.zeros((3, 1), dtype=np.float64),
        tvec=np.zeros((3, 1), dtype=np.float64),
        R=np.eye(3, dtype=np.float64),
        P_norm=np.hstack([np.eye(3, dtype=np.float64), np.zeros((3, 1), dtype=np.float64)]),
        world_position=np.zeros(3, dtype=np.float64),
        source=intr.get("source"),
    )


def _resize_to_height(img: np.ndarray, target_h: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    if h == target_h:
        return img.copy(), 1.0
    scale = target_h / float(h)
    return cv2.resize(img, (max(1, int(round(w * scale))), target_h), interpolation=cv2.INTER_LINEAR), scale


def _draw_stereo_corners(
    canvas: np.ndarray,
    scale: float,
    corners: np.ndarray,
    ids: np.ndarray,
    common_ids: set[int],
) -> None:
    for pt, cid in zip(corners, ids):
        px = (int(round(pt[0] * scale)), int(round(pt[1] * scale)))
        is_common = int(cid) in common_ids
        color = (0, 255, 0) if is_common else (0, 220, 255)
        cv2.circle(canvas, px, 5 if is_common else 3, color, -1, cv2.LINE_AA)
        cv2.putText(canvas, str(int(cid)), (px[0] + 5, px[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


def _no_pair_view(frame_a: TimestampedFrame | None, frame_b: TimestampedFrame | None, hint: str) -> np.ndarray:
    """Latest picture of each camera, so that a stopped one can be seen, with the hint below."""
    panels = [_resize_to_height(frame.image, 480)[0] for frame in (frame_a, frame_b) if frame is not None]
    top_row = np.hstack(panels) if panels else np.zeros((480, 960, 3), dtype=np.uint8)
    hud = np.full((56, top_row.shape[1], 3), 18, dtype=np.uint8)
    cv2.putText(hud, hint, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (90, 120, 255), 1, cv2.LINE_AA)
    cv2.putText(hud, "Q/ESC quit", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (215, 215, 215), 1, cv2.LINE_AA)
    return np.vstack([top_row, hud])


def run_stereo(args: argparse.Namespace) -> int:
    intr_path = Path(args.intrinsics)
    if not intr_path.is_file():
        raise FileNotFoundError(f"Intrinsics file not found: {intr_path}. Run 'mono' for Cam A and Cam B first.")

    intr_data = json.loads(intr_path.read_text(encoding="utf-8"))
    for req_name in ("111f", "0002"):
        if req_name not in intr_data:
            raise KeyError(f"Camera '{req_name}' missing from {intr_path}.")

    intr_a = intr_data["111f"]
    intr_b = intr_data["0002"]

    src_a = (
        args.cam0
        if args.cam0 is not None
        else parse_camera_source(intr_a.get("source", intr_a.get("index", CAMERA_PROFILES["a"]["index"])))
    )
    src_b = (
        args.cam1
        if args.cam1 is not None
        else parse_camera_source(intr_b.get("source", intr_b.get("index", CAMERA_PROFILES["b"]["index"])))
    )
    idx_a = int(src_a) if isinstance(src_a, int) else int(intr_a.get("index", 0))
    idx_b = int(src_b) if isinstance(src_b, int) else int(intr_b.get("index", 1))
    if idx_a == idx_b:
        idx_a, idx_b = 0, 1

    size_a = intr_a.get("size", [])
    size_b = intr_b.get("size", [])
    if len(size_a) != 2 or int(size_a[0]) <= 0 or int(size_a[1]) <= 0:
        raise RuntimeError(f"Cam A ('111f') has invalid intrinsics size: {size_a}.")
    if len(size_b) != 2 or int(size_b[0]) <= 0 or int(size_b[1]) <= 0:
        raise RuntimeError(f"Cam B ('0002') has invalid intrinsics size: {size_b}.")

    stub_a = _stub_calibration("111f", idx_a, intr_a)
    stub_b = _stub_calibration("0002", idx_b, intr_b)
    # calibration.toml keeps the stereo sources, so its matrices must be the ones for their size and zoom.
    stub_a, stub_b = calibration_for_source(stub_a, src_a), calibration_for_source(stub_b, src_b)
    intr_a = {**intr_a, "size": [stub_a.width, stub_a.height], "matrix": stub_a.K.tolist()}
    intr_b = {**intr_b, "size": [stub_b.width, stub_b.height], "matrix": stub_b.K.tolist()}

    board_cfg = BoardConfig(legacy_pattern=bool(args.legacy_pattern))
    board, detector = create_charuco_detector(board_cfg)

    # TwinCam frames carry true capture times in one clock, so there is no delay left to compensate. They can arrive in
    # any order, and only the fresh buffer waits for the later camera.
    exact_sync = is_twincam_url(src_a) and is_twincam_url(src_b)
    if is_twincam_url(src_a) != is_twincam_url(src_b):
        print(
            f"[stereo] WARNING: only one camera is TwinCam, so its frames carry capture time and the other camera's "
            f"arrival time. A delay measured with other apps is wrong here: run cam_sync_probe.py for this pair and use "
            f"its result instead of {args.cam_a_delay_ms:.1f} ms.",
            flush=True,
        )
    sync_buf = SyncBuffer(maxlen=45)
    fresh_buf = FreshASyncBuffer(exact_timestamps=True) if exact_sync else None
    stream_a = CameraStream(
        stub_a,
        target_fps=CAMERA_PROFILES["a"]["fps"],
        buffer_size=45,
        on_frame_buffer=fresh_buf or sync_buf,
        source=src_a,
    )
    stream_b = CameraStream(
        stub_b,
        target_fps=CAMERA_PROFILES["b"]["fps"],
        buffer_size=4,
        on_frame_buffer=fresh_buf.make_b_sink() if fresh_buf else None,
        source=src_b,
    )

    win_name = "Stereo Calibration (CALIB_FIX_INTRINSIC) - 111f | 0002"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    prior_sigs_a: list[tuple[np.ndarray, float]] = []
    prior_sigs_b: list[tuple[np.ndarray, float]] = []

    delay_ms = 0.0 if exact_sync else float(args.cam_a_delay_ms)
    auto_capture = False
    prev_a: tuple[np.ndarray, np.ndarray] | None = None
    prev_b: tuple[np.ndarray, np.ndarray] | None = None
    stable_streak = 0
    last_capture_ts = 0.0
    flash_until = 0.0
    aborted = False
    last_pair_ts = last_ui_ts = time.perf_counter()
    hint_printed = False
    space_waiting = False  # SPACE pressed while no pair was there counts for the next one

    print(
        f"[stereo] Opened 111f (src={src_a}, {stub_a.width}x{stub_a.height}) & "
        f"0002 (src={src_b}, {stub_b.width}x{stub_b.height}) with delay={delay_ms:.1f} ms. "
        f"SPACE=capture, A=auto, C=calibrate, [/]=delay +/-5ms, Q/ESC=quit."
    )

    try:
        while True:
            if fresh_buf is not None:
                pair = fresh_buf.pop_pair(delay_ms=delay_ms, max_sync_err_ms=args.max_sync_err_ms, timeout_s=0.05)
            else:
                frame_b = stream_b.wait_latest(timeout_s=0.05)
                pair = sync_buf.match(frame_b, delay_ms=delay_ms, max_sync_err_ms=args.max_sync_err_ms)

            if pair is None:
                now = time.perf_counter()
                if now - last_ui_ts < 0.1:
                    continue
                pair_valid = can_auto = False
                if now - last_pair_ts >= NO_PAIR_HINT_S:
                    hint = "No synchronized pairs. Check both cameras" + (
                        "." if exact_sync else ", or change the delay with [ and ]."
                    )
                    if not hint_printed:
                        print(f"[stereo] {hint}", flush=True)
                        hint_printed = True
                    cv2.imshow(win_name, _no_pair_view(stream_a.get_latest(), stream_b.get_latest(), hint))
            else:
                last_pair_ts = time.perf_counter()
                hint_printed = False
                c_a, ids_a = detect_charuco(detector, pair.frame_a.image)
                c_b, ids_b = detect_charuco(detector, pair.frame_b.image)
                common_ids = np.intersect1d(ids_a, ids_b)
                common_set = set(int(x) for x in common_ids)
                pair_valid = is_valid_stereo_pair(
                    board,
                    ids_a,
                    ids_b,
                    min_common_corners=args.min_common_corners,
                )

                mot_a = float("inf")
                mot_b = float("inf")
                if pair_valid and prev_a is not None and prev_b is not None:
                    mot_a = compute_corner_motion(prev_a[0], prev_a[1], c_a, ids_a)
                    mot_b = compute_corner_motion(prev_b[0], prev_b[1], c_b, ids_b)
                    if mot_a < 1.5 and mot_b < 1.5:
                        stable_streak += 1
                    else:
                        stable_streak = 0
                else:
                    stable_streak = 0

                prev_a = (c_a, ids_a)
                prev_b = (c_b, ids_b)

                now = time.perf_counter()
                pan_a, sc_a = _resize_to_height(pair.frame_a.image, 480)
                pan_b, sc_b = _resize_to_height(pair.frame_b.image, 480)
                _draw_stereo_corners(pan_a, sc_a, c_a, ids_a, common_set)
                _draw_stereo_corners(pan_b, sc_b, c_b, ids_b, common_set)

                distinct = (
                    pair_valid
                    and (
                        _is_spatially_distinct(c_a, prior_sigs_a, min_centroid_shift_px=25.0, min_scale_change=0.2)
                        or _is_spatially_distinct(c_b, prior_sigs_b, min_centroid_shift_px=35.0, min_scale_change=0.2)
                    )
                )
                can_auto = (
                    auto_capture
                    and pair_valid
                    and stable_streak >= 3
                    and distinct
                    and (now - last_capture_ts) >= 0.5
                )

                top_row = np.hstack([pan_a, pan_b])
                hud = np.full((56, top_row.shape[1], 3), 18, dtype=np.uint8)
                stab_str = f"STABLE({stable_streak})" if stable_streak >= 3 else f"mot=({mot_a:.1f},{mot_b:.1f})px"
                line1 = (
                    f"Pairs: {len(pairs)}/{args.target_pairs} | Common corners: {common_ids.size}/{args.min_common_corners}+ | "
                    f"sync_err: {pair.sync_err_ms:+.1f}ms (delay {delay_ms:.1f}ms) | {stab_str} | Auto: {'ON' if auto_capture else 'OFF'}"
                )
                line2 = "Keys: SPACE capture | A toggle auto | C calibrate now | [/] delay +/-5ms | Q/ESC quit"
                cv2.putText(hud, line1, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (90, 240, 140), 1, cv2.LINE_AA)
                cv2.putText(hud, line2, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (215, 215, 215), 1, cv2.LINE_AA)

                if now < flash_until:
                    cv2.rectangle(top_row, (0, 0), (top_row.shape[1] - 1, top_row.shape[0] - 1), (0, 255, 0), 6)

                cv2.imshow(win_name, np.vstack([top_row, hud]))

            last_ui_ts = now
            key = cv2.waitKey(1) & 0xFF

            manual_trigger = key == ord(" ") or space_waiting
            space_waiting = manual_trigger and pair is None
            if key in (ord("a"), ord("A")):
                auto_capture = not auto_capture
            elif key == ord("["):
                delay_ms -= 5.0
            elif key == ord("]"):
                delay_ms += 5.0
            elif key in (ord("q"), ord("Q"), 27):
                aborted = True
                break
            elif key in (ord("c"), ord("C")):
                if len(pairs) >= 3:
                    break
                print(f"[stereo] Need at least 3 pairs before calibrating (have {len(pairs)}).")

            if (manual_trigger and pair_valid) or can_auto:
                pairs.append((c_a.copy(), ids_a.copy(), c_b.copy(), ids_b.copy()))
                prior_sigs_a.append(_sample_signature(c_a))
                prior_sigs_b.append(_sample_signature(c_b))
                last_capture_ts = now
                flash_until = now + 0.15
                print(
                    f"[stereo] Captured pair {len(pairs)}/{args.target_pairs} "
                    f"(common={common_ids.size}, sync_err={pair.sync_err_ms:+.1f}ms)"
                )
                if len(pairs) >= args.target_pairs:
                    break
    finally:
        cv2.destroyAllWindows()
        stream_b.close()
        stream_a.close()

    if aborted or len(pairs) < 3:
        print(f"[stereo] Calibration cancelled (pairs={len(pairs)}).")
        return 1

    stereo_res = solve_stereo_calibration(
        board,
        pairs,
        intr_a,
        intr_b,
        outlier_thresh_px=args.outlier_px,
        min_pairs=8,
        min_common_corners=args.min_common_corners,
    )
    backup_path = write_calibration_toml(
        args.out,
        intr_a,
        intr_b,
        stereo_res,
        board_cfg,
        cam_a_index=idx_a,
        cam_b_index=idx_b,
        backup=True,
        cam_a_source=src_a,
        cam_b_source=src_b,
    )
    if backup_path is not None:
        print(f"[stereo] Backed up previous calibration -> {backup_path}")

    loaded = load_calibration(args.out)
    cam_a_loaded, cam_b_loaded = loaded[0], loaded[1]
    sep_m = float(np.linalg.norm(cam_a_loaded.world_position - cam_b_loaded.world_position)) / 1000.0
    conv_deg = float(math.degrees(math.acos(float(np.clip(cam_b_loaded.R[2, 2], -1.0, 1.0)))))

    print(f"[stereo] Saved and verified via load_calibration() -> {args.out}")
    print(
        f"  reprojection_error_px = {stereo_res['reprojection_error_px']:.4f} px "
        f"(camA={stereo_res['reprojection_error_cam_a_px']:.4f} px, "
        f"camB={stereo_res['reprojection_error_cam_b_px']:.4f} px, "
        f"pairs_used={stereo_res['n_pairs_used']}, rejected={stereo_res['n_pairs_rejected']})"
    )
    print(f"  camera_separation     = {sep_m:.4f} m ({sep_m * 1000.0:.1f} mm)")
    print(f"  convergence_angle     = {conv_deg:.2f} deg")
    print(f"  Cam A (111f): fx={cam_a_loaded.K[0, 0]:.2f}, k1={cam_a_loaded.dist[0]:.5f}")
    print(f"  Cam B (0002): fx={cam_b_loaded.K[0, 0]:.2f}, k1={cam_b_loaded.dist[0]:.5f}")
    for cam_loaded, cam_label in ((cam_a_loaded, "cam_a (111f)"), (cam_b_loaded, "cam_b (0002)")):
        for w in validate_intrinsics_sanity(
            cam_loaded.K,
            (cam_loaded.width, cam_loaded.height),
            cam_label=cam_label,
        ):
            print(f"[stereo] WARNING [{w['code']}]: {w['message']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Two-step OpenCV ChArUco stereo calibration utility (mono + CALIB_FIX_INTRINSIC)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_mono = sub.add_parser("mono", help="Calibrate single camera intrinsics and save to intrinsics.json")
    p_mono.add_argument("--cam", choices=("a", "b"), required=True, help="Camera to calibrate: a (111f) or b (0002)")
    p_mono.add_argument("--index", type=parse_camera_source, default=None, help="Camera index or stream URL (default: 0 for a, 2 for b)")
    p_mono.add_argument("--source", type=parse_camera_source, default=None, help="Camera source: integer index (0, 1) or stream URL (http://..., rtsp://...)")
    p_mono.add_argument("--width", type=int, default=None, help="Capture width (default: 640 for a, 1280 for b, auto for URL)")
    p_mono.add_argument("--height", type=int, default=None, help="Capture height (default: 480 for a, 720 for b, auto for URL)")
    p_mono.add_argument("--out", type=Path, default=Path("intrinsics.json"), help="Output intrinsics JSON path")
    p_mono.add_argument("--min-corners", type=int, default=6, help="Minimum ChArUco corners per sample (default: 6)")
    p_mono.add_argument("--target-samples", type=int, default=25, help="Target sample count (default: 25)")
    p_mono.add_argument(
        "--fix-aspect",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply cv2.CALIB_FIX_ASPECT_RATIO (default: enabled)",
    )
    p_mono.add_argument(
        "--zero-tangent",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply cv2.CALIB_ZERO_TANGENT_DIST (default: enabled)",
    )
    p_mono.add_argument(
        "--free-principal-point",
        action="store_true",
        help="Diagnostic opt-out: allow cx, cy to float instead of locking image center",
    )
    p_mono.add_argument(
        "--fit-k2",
        action="store_true",
        help="Diagnostic opt-out: fit k2 in addition to k1",
    )
    p_mono.add_argument("--force", action="store_true", help="Save a doubtful result without asking")
    p_mono.add_argument("--legacy-pattern", action="store_true", help="Use legacy OpenCV ChArUco chessboard pattern")

    p_stereo = sub.add_parser("stereo", help="Compute stereo extrinsics with CALIB_FIX_INTRINSIC -> calibration.toml")
    p_stereo.add_argument("--cam0", "--cam-a", dest="cam0", type=parse_camera_source, default=None, help="Override Cam A source (integer index or stream URL)")
    p_stereo.add_argument("--cam1", "--cam-b", dest="cam1", type=parse_camera_source, default=None, help="Override Cam B source (integer index or stream URL)")
    p_stereo.add_argument("--intrinsics", type=Path, default=Path("intrinsics.json"), help="Input intrinsics JSON path")
    p_stereo.add_argument("--out", type=Path, default=Path("calibration.toml"), help="Output calibration.toml path")
    p_stereo.add_argument("--cam-a-delay-ms", type=float, default=79.0, help="Cam B lag relative to Cam A in ms (default: 79.0)")
    p_stereo.add_argument("--max-sync-err-ms", type=float, default=40.0, help="Max allowed sync error in ms (default: 40.0)")
    p_stereo.add_argument("--min-common-corners", type=int, default=6, help="Min shared corners per pair (default: 6)")
    p_stereo.add_argument("--outlier-px", type=float, default=2.5, help="Max symmetric reprojection RMS per pair in px (default: 2.5)")
    p_stereo.add_argument("--target-pairs", type=int, default=20, help="Target stereo pair count (default: 20)")
    p_stereo.add_argument("--legacy-pattern", action="store_true", help="Use legacy OpenCV ChArUco chessboard pattern")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "mono":
        return run_mono(args)
    if args.command == "stereo":
        return run_stereo(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
