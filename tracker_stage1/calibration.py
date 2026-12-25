"""Calibration loader, coordinate rotation transforms, and DLT triangulation."""

from __future__ import annotations

import math
import shutil
import tomllib
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .twincam import is_twincam_url, parse_twincam_url

ROTATION_MODES: tuple[str, ...] = ("none", "cw90", "ccw90", "180")
ROTATION_CYCLE: tuple[str, ...] = ("cw90", "ccw90", "180", "none")

_CV2_ROTATE_CODES = {
    "cw90": cv2.ROTATE_90_CLOCKWISE,
    "ccw90": cv2.ROTATE_90_COUNTERCLOCKWISE,
    "180": cv2.ROTATE_180,
}

HALPE26_KEYPOINT_NAMES: tuple[str, ...] = (
    "nose",            # 0
    "left_eye",        # 1
    "right_eye",       # 2
    "left_ear",        # 3
    "right_ear",       # 4
    "left_shoulder",   # 5
    "right_shoulder",  # 6
    "left_elbow",      # 7
    "right_elbow",     # 8
    "left_wrist",      # 9
    "right_wrist",     # 10
    "left_hip",        # 11
    "right_hip",       # 12
    "left_knee",       # 13
    "right_knee",      # 14
    "left_ankle",      # 15
    "right_ankle",     # 16
    "head",            # 17
    "neck",            # 18
    "hip",             # 19
    "left_big_toe",    # 20
    "right_big_toe",   # 21
    "left_small_toe",  # 22
    "right_small_toe", # 23
    "left_heel",       # 24
    "right_heel",      # 25
)

HALPE26_SKELETON_LINKS: tuple[tuple[int, int, tuple[int, int, int]], ...] = (
    (15, 13, (0, 255, 0)),     # left_ankle - left_knee
    (13, 11, (0, 255, 0)),     # left_knee - left_hip
    (11, 19, (0, 255, 0)),     # left_hip - hip
    (16, 14, (255, 128, 0)),   # right_ankle - right_knee
    (14, 12, (255, 128, 0)),   # right_knee - right_hip
    (12, 19, (255, 128, 0)),   # right_hip - hip
    (17, 18, (51, 153, 255)),  # head - neck
    (18, 19, (51, 153, 255)),  # neck - hip
    (18, 5, (0, 255, 0)),      # neck - left_shoulder
    (5, 7, (0, 255, 0)),       # left_shoulder - left_elbow
    (7, 9, (0, 255, 0)),       # left_elbow - left_wrist
    (18, 6, (255, 128, 0)),    # neck - right_shoulder
    (6, 8, (255, 128, 0)),     # right_shoulder - right_elbow
    (8, 10, (255, 128, 0)),    # right_elbow - right_wrist
    (15, 20, (0, 255, 0)),     # left_ankle - left_big_toe
    (15, 22, (0, 255, 0)),     # left_ankle - left_small_toe
    (15, 24, (0, 255, 0)),     # left_ankle - left_heel
    (16, 21, (255, 128, 0)),   # right_ankle - right_big_toe
    (16, 23, (255, 128, 0)),   # right_ankle - right_small_toe
    (16, 25, (255, 128, 0)),   # right_ankle - right_heel
    (0, 1, (51, 153, 255)),    # nose - left_eye
    (0, 2, (51, 153, 255)),    # nose - right_eye
    (1, 3, (51, 153, 255)),    # left_eye - left_ear
    (2, 4, (51, 153, 255)),    # right_eye - right_ear
)

FBT_JOINT_INDICES: dict[str, int] = {
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
    "left_big_toe": 20,
    "right_big_toe": 21,
    "left_small_toe": 22,
    "right_small_toe": 23,
    "left_heel": 24,
    "right_heel": 25,
}

BONE_PAIRS: dict[str, tuple[int, int]] = {
    "left_femur": (11, 13),
    "right_femur": (12, 14),
    "left_tibia": (13, 15),
    "right_tibia": (14, 16),
}


@dataclass(slots=True)
class CameraCalibration:
    """Intrinsic and extrinsic calibration for a single camera."""

    name: str
    index: int
    width: int
    height: int
    K: np.ndarray
    dist: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    R: np.ndarray
    P_norm: np.ndarray
    world_position: np.ndarray
    source: int | str | None = None

    @property
    def effective_source(self) -> int | str:
        """Return explicit stream/device source if configured, else integer index."""
        return self.source if self.source is not None else self.index


def is_stream_url(source: int | str) -> bool:
    """Return True when source represents a network stream URL rather than a device index."""
    return isinstance(source, str) and "://" in source


def parse_camera_source(value: int | str) -> int | str:
    """Parse a CLI/config camera source as a non-negative device index or http(s)/rtsp(s)/twincam URL."""
    if isinstance(value, int) and not isinstance(value, bool):
        if value < 0:
            raise ValueError(f"Camera index must be >= 0, got {value}.")
        return value
    if isinstance(value, str):
        s = value.strip()
        if not s:
            raise ValueError("Camera source cannot be empty.")
        if s.isdigit():
            return int(s)
        lowered = s.lower()
        if lowered.startswith(("http://", "https://", "rtsp://", "rtsps://")):
            return s
        if is_twincam_url(s):
            parse_twincam_url(s)  # reports bad options before any camera is opened
            return s
        raise ValueError(
            f"Unsupported camera source {value!r}: expected non-negative integer index or http(s)/rtsp(s)/twincam URL."
        )
    raise ValueError(f"Unsupported camera source type: {type(value).__name__}")


def backup_file(path: str | Path) -> Path | None:
    """Create a non-clobbering .bak copy of an existing file before overwriting."""
    target = Path(path)
    if not target.exists():
        return None
    dst = target.with_suffix(target.suffix + ".bak")
    if dst.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dst = target.with_name(f"{target.name}.{stamp}.bak")
        if dst.exists():
            dst = target.with_name(f"{target.name}.{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.bak")
    shutil.copy2(target, dst)
    return dst


@dataclass(slots=True)
class TriangulationResult:
    """Triangulated 3D keypoints and per-camera reprojection diagnostics."""

    points_3d: np.ndarray
    valid: np.ndarray
    reproj_err_px: np.ndarray
    reproj_err_a: np.ndarray
    reproj_err_b: np.ndarray
    proj_a: np.ndarray
    proj_b: np.ndarray


def load_calibration(path: str | Path) -> list[CameraCalibration]:
    """Load camera calibration entries from an Anipose-style calibration.toml file."""
    cal_path = Path(path)
    if not cal_path.is_file():
        raise FileNotFoundError(f"Calibration file not found: {cal_path}")

    with cal_path.open("rb") as f:
        data = tomllib.load(f)

    cameras: list[CameraCalibration] = []
    for key, section in data.items():
        if not isinstance(section, dict):
            continue
        if "index" not in section or "matrix" not in section or "size" not in section:
            continue

        size = section["size"]
        width, height = int(size[0]), int(size[1])
        K = np.asarray(section["matrix"], dtype=np.float64).reshape(3, 3)
        dist = np.asarray(section.get("distortions", [0.0] * 5), dtype=np.float64).reshape(-1)
        rvec = np.asarray(section["rotation"], dtype=np.float64).reshape(3, 1)
        tvec = np.asarray(section["translation"], dtype=np.float64).reshape(3, 1)
        R, _ = cv2.Rodrigues(rvec)
        P_norm = np.hstack([R, tvec])
        world_pos = (-R.T @ tvec).reshape(3)

        source = parse_camera_source(section["source"]) if "source" in section else None

        cameras.append(
            CameraCalibration(
                name=str(section.get("name", key)),
                index=int(section["index"]),
                width=width,
                height=height,
                K=K,
                dist=dist,
                rvec=rvec,
                tvec=tvec,
                R=R,
                P_norm=P_norm,
                world_position=world_pos,
                source=source,
            )
        )

    cameras.sort(key=lambda cam: cam.index)
    if len(cameras) < 2:
        raise ValueError(
            f"Expected at least 2 cameras in {cal_path}, found {len(cameras)}."
        )
    return cameras


def calibration_for_source(cam: CameraCalibration, source: int | str | None) -> CameraCalibration:
    """Convert a calibration made with TwinCam to the frame size and zoom that another TwinCam source asks for.

    TwinCam sizes show the same part of a 4:3 sensor: 4:3 sizes all of it, 16:9 sizes its full width with the top and
    bottom cut off, and zoom crops around the centre. Each of them is therefore a uniform scale around the frame
    centre. Distortion works on normalized coordinates and the camera pose is metric, so only K and the size change.
    Rates above 30 FPS use another sensor mode with its own crop (measured: 1% wider on a Redmi Note 8 2021, 9% on a
    OnePlus 10 Pro), so nothing is converted between them and 30 FPS.

    Raises ValueError when both sources are TwinCam but the relation between their pictures is not known. Any other
    source is returned as it is, and opening the stream then refuses a different size.
    """
    if not is_twincam_url(source):
        return cam
    want = parse_twincam_url(str(source))[2]
    want_size = (int(want["width"]), int(want["height"]))
    if not is_twincam_url(cam.source):
        if want["zoom"] > 1.0:
            raise ValueError(
                f"Camera '{cam.name}': the source asks for zoom {want['zoom']:g}, but the calibration was not made with "
                f"TwinCam and does not say which zoom it is for. Calibrate again or use zoom=1."
            )
        return cam

    made = parse_twincam_url(str(cam.source))[2]
    if made["camera_id"] != want["camera_id"]:
        raise ValueError(
            f"Camera '{cam.name}': calibrated with camera_id={made['camera_id']}, but the source asks for "
            f"camera_id={want['camera_id']}. That is another lens and needs its own calibration."
        )
    size = (cam.width, cam.height)
    made_zoom, want_zoom = (max(1.0, float(c["zoom"])) for c in (made, want))  # the phone does not go below 1
    # Without zoom there is nothing to shift, whatever pan says.
    made_crop, want_crop = (
        (z, c["pan_x"], c["pan_y"]) if z > 1.0 else (z, 0.0, 0.0) for z, c in ((made_zoom, made), (want_zoom, want))
    )
    if made_crop != want_crop and any(made_crop[1:] + want_crop[1:]):
        raise ValueError(
            f"Camera '{cam.name}': zoom or shift differs from the calibration, and phones do not agree on what "
            f"pan_x / pan_y do. Calibrate again or remove the shift."
        )
    made_fast, want_fast = (float(c["fps"]) > 30.0 for c in (made, want))
    if made_fast != want_fast or (made_fast and size[0] * want_size[1] != size[1] * want_size[0]):
        raise ValueError(
            f"Camera '{cam.name}': calibrated at {size[0]}x{size[1]} {made['fps']:g} FPS, but the source asks for "
            f"{want_size[0]}x{want_size[1]} {want['fps']:g} FPS. Phones show a different part of the scene above 30 FPS, "
            f"so calibrate again in the mode you want to use."
        )
    if size == want_size and made_zoom == want_zoom:
        return cam
    if size != want_size:
        for w, h in (size, want_size):
            if w * 3 != h * 4 and w * 9 != h * 16:
                raise ValueError(
                    f"Camera '{cam.name}': cannot convert the calibration from {size[0]}x{size[1]} to "
                    f"{want_size[0]}x{want_size[1]}, because {w}x{h} is neither 4:3 nor 16:9. Calibrate at this size."
                )

    scale = want_size[0] / size[0] * want_zoom / made_zoom
    K = cam.K.copy()
    K[:2, :2] *= scale
    # Pixel (0, 0) is the centre of the first pixel, so a frame's centre is at (size - 1) / 2.
    for axis in (0, 1):
        K[axis, 2] = (cam.K[axis, 2] - (size[axis] - 1) / 2) * scale + (want_size[axis] - 1) / 2
    print(
        f"[cal] '{cam.name}': calibration converted from {size[0]}x{size[1]} zoom {made_zoom:g} to "
        f"{want_size[0]}x{want_size[1]} zoom {want_zoom:g}: "
        f"fx {cam.K[0, 0]:.1f} -> {K[0, 0]:.1f}, cx {cam.K[0, 2]:.1f} -> {K[0, 2]:.1f}, "
        f"cy {cam.K[1, 2]:.1f} -> {K[1, 2]:.1f}"
    )
    return replace(cam, width=want_size[0], height=want_size[1], K=K, source=source)


def validate_intrinsics_sanity(
    K: np.ndarray,
    image_size: tuple[int, int] | list[int],
    cam_label: str = "cam",
) -> list[dict[str, Any]]:
    """Validate camera intrinsics matrix K against image dimensions and return structured warnings."""
    warnings: list[dict[str, Any]] = []
    K_arr = np.asarray(K, dtype=np.float64)
    if K_arr.size != 9:
        warnings.append(
            {
                "code": "fx_fy_non_positive_or_non_finite",
                "camera": cam_label,
                "message": f"{cam_label}: expected 3x3 intrinsic matrix K, got shape {K_arr.shape}.",
            }
        )
        return warnings

    K_mat = K_arr.reshape(3, 3)
    fx = float(K_mat[0, 0])
    fy = float(K_mat[1, 1])
    cx = float(K_mat[0, 2])
    cy = float(K_mat[1, 2])
    width = float(image_size[0])
    height = float(image_size[1])

    if not np.all(np.isfinite(K_mat)) or fx <= 0.0 or fy <= 0.0:
        warnings.append(
            {
                "code": "fx_fy_non_positive_or_non_finite",
                "camera": cam_label,
                "fx": fx,
                "fy": fy,
                "message": (
                    f"{cam_label}: intrinsic matrix has non-finite values or non-positive focal lengths "
                    f"(fx={fx}, fy={fy})."
                ),
            }
        )

    if math.isfinite(cx) and width > 0.0:
        cx_offset_ratio = abs(cx - width / 2.0) / width
        if cx_offset_ratio > 0.20:
            warnings.append(
                {
                    "code": "cx_over_20_percent_away_from_center",
                    "camera": cam_label,
                    "cx": cx,
                    "width": width,
                    "offset_ratio": cx_offset_ratio,
                    "message": (
                        f"{cam_label}: principal point cx={cx:.2f} is {cx_offset_ratio * 100.0:.1f}% "
                        f"away from image center ({width / 2.0:.1f} px for W={int(width)})."
                    ),
                }
            )

    if math.isfinite(cy) and height > 0.0:
        cy_offset_ratio = abs(cy - height / 2.0) / height
        if cy_offset_ratio > 0.20:
            warnings.append(
                {
                    "code": "cy_over_20_percent_away_from_center",
                    "camera": cam_label,
                    "cy": cy,
                    "height": height,
                    "offset_ratio": cy_offset_ratio,
                    "message": (
                        f"{cam_label}: principal point cy={cy:.2f} is {cy_offset_ratio * 100.0:.1f}% "
                        f"away from image center ({height / 2.0:.1f} px for H={int(height)})."
                    ),
                }
            )

    if math.isfinite(fx) and math.isfinite(fy) and fx > 0.0 and fy > 0.0:
        aspect_diff_ratio = abs(fx - fy) / max(fx, fy)
        if aspect_diff_ratio > 0.20:
            warnings.append(
                {
                    "code": "fx_vs_fy_over_20_percent",
                    "camera": cam_label,
                    "fx": fx,
                    "fy": fy,
                    "diff_ratio": aspect_diff_ratio,
                    "message": (
                        f"{cam_label}: excessive focal aspect skew |fx - fy| / max(fx, fy) = "
                        f"{aspect_diff_ratio * 100.0:.1f}% (fx={fx:.2f}, fy={fy:.2f})."
                    ),
                }
            )

    return warnings


def validate_rotation_mode(mode: str) -> str:
    """Validate that rotation mode is one of ROTATION_MODES."""
    if mode not in ROTATION_MODES:
        raise ValueError(f"Unsupported rotation mode {mode!r}; expected one of {ROTATION_MODES}")
    return mode


def rotate_image(image: np.ndarray, mode: str) -> np.ndarray:
    """Rotate raw camera frame according to mode ('none', 'cw90', 'ccw90', '180')."""
    validate_rotation_mode(mode)
    if mode == "none":
        return image
    return cv2.rotate(image, _CV2_ROTATE_CODES[mode])


def rotate_points(pts: np.ndarray, raw_w: int, raw_h: int, mode: str) -> np.ndarray:
    """Map raw pixel coordinates (x_raw, y_raw) into rotated image coordinates."""
    validate_rotation_mode(mode)
    pts_arr = np.asarray(pts, dtype=np.float64)
    if pts_arr.size == 0 or mode == "none":
        return pts_arr.copy()

    out = np.empty_like(pts_arr)
    x_raw = pts_arr[..., 0]
    y_raw = pts_arr[..., 1]
    if mode == "cw90":
        out[..., 0] = (raw_h - 1) - y_raw
        out[..., 1] = x_raw
    elif mode == "ccw90":
        out[..., 0] = y_raw
        out[..., 1] = (raw_w - 1) - x_raw
    elif mode == "180":
        out[..., 0] = (raw_w - 1) - x_raw
        out[..., 1] = (raw_h - 1) - y_raw
    return out


def unrotate_points(pts_rot: np.ndarray, raw_w: int, raw_h: int, mode: str) -> np.ndarray:
    """Analytically map rotated image coordinates (x_rot, y_rot) back to raw pixel space."""
    validate_rotation_mode(mode)
    pts_arr = np.asarray(pts_rot, dtype=np.float64)
    if pts_arr.size == 0 or mode == "none":
        return pts_arr.copy()

    out = np.empty_like(pts_arr)
    x_rot = pts_arr[..., 0]
    y_rot = pts_arr[..., 1]
    if mode == "cw90":
        out[..., 0] = y_rot
        out[..., 1] = (raw_h - 1) - x_rot
    elif mode == "ccw90":
        out[..., 0] = (raw_w - 1) - y_rot
        out[..., 1] = x_rot
    elif mode == "180":
        out[..., 0] = (raw_w - 1) - x_rot
        out[..., 1] = (raw_h - 1) - y_rot
    return out


def triangulate_keypoints(
    kpts_a: np.ndarray,
    scores_a: np.ndarray,
    kpts_b: np.ndarray,
    scores_b: np.ndarray,
    cam_a: CameraCalibration,
    cam_b: CameraCalibration,
    min_score: float = 0.35,
    max_reproj_px: float = 12.0,
) -> TriangulationResult:
    """Undistort 2D keypoints, triangulate via DLT, and validate depth & reprojection error."""
    pts_a = np.asarray(kpts_a, dtype=np.float64).reshape(-1, 2)
    pts_b = np.asarray(kpts_b, dtype=np.float64).reshape(-1, 2)
    sc_a = np.asarray(scores_a, dtype=np.float64).reshape(-1)
    sc_b = np.asarray(scores_b, dtype=np.float64).reshape(-1)

    n_kpts = pts_a.shape[0]
    points_3d = np.full((n_kpts, 3), np.nan, dtype=np.float64)
    valid = np.zeros(n_kpts, dtype=bool)
    reproj_err_px = np.full(n_kpts, np.nan, dtype=np.float64)
    reproj_err_a = np.full(n_kpts, np.nan, dtype=np.float64)
    reproj_err_b = np.full(n_kpts, np.nan, dtype=np.float64)
    proj_a = np.full((n_kpts, 2), np.nan, dtype=np.float64)
    proj_b = np.full((n_kpts, 2), np.nan, dtype=np.float64)

    candidate_mask = (
        (sc_a >= min_score)
        & (sc_b >= min_score)
        & np.all(np.isfinite(pts_a), axis=1)
        & np.all(np.isfinite(pts_b), axis=1)
    )
    cand_idx = np.flatnonzero(candidate_mask)
    if cand_idx.size == 0:
        return TriangulationResult(
            points_3d=points_3d,
            valid=valid,
            reproj_err_px=reproj_err_px,
            reproj_err_a=reproj_err_a,
            reproj_err_b=reproj_err_b,
            proj_a=proj_a,
            proj_b=proj_b,
        )

    sel_a = pts_a[cand_idx].reshape(-1, 1, 2)
    sel_b = pts_b[cand_idx].reshape(-1, 1, 2)
    norm_a = cv2.undistortPoints(sel_a, cam_a.K, cam_a.dist).reshape(-1, 2)
    norm_b = cv2.undistortPoints(sel_b, cam_b.K, cam_b.dist).reshape(-1, 2)

    hom_4d = cv2.triangulatePoints(cam_a.P_norm, cam_b.P_norm, norm_a.T, norm_b.T)
    w_coord = hom_4d[3]
    non_deg = np.abs(w_coord) > 1e-9

    tri_3d = np.full((cand_idx.size, 3), np.nan, dtype=np.float64)
    tri_3d[non_deg] = (hom_4d[:3, non_deg] / w_coord[non_deg]).T

    finite_3d = non_deg & np.all(np.isfinite(tri_3d), axis=1)
    if not np.any(finite_3d):
        return TriangulationResult(
            points_3d=points_3d,
            valid=valid,
            reproj_err_px=reproj_err_px,
            reproj_err_a=reproj_err_a,
            reproj_err_b=reproj_err_b,
            proj_a=proj_a,
            proj_b=proj_b,
        )

    fin_idx = cand_idx[finite_3d]
    pts3d_fin = tri_3d[finite_3d]

    z_a = (pts3d_fin @ cam_a.R[2, :]) + cam_a.tvec[2, 0]
    z_b = (pts3d_fin @ cam_b.R[2, :]) + cam_b.tvec[2, 0]
    pos_depth = (z_a > 0.0) & (z_b > 0.0)

    rep_a, _ = cv2.projectPoints(
        pts3d_fin.reshape(-1, 1, 3), cam_a.rvec, cam_a.tvec, cam_a.K, cam_a.dist
    )
    rep_b, _ = cv2.projectPoints(
        pts3d_fin.reshape(-1, 1, 3), cam_b.rvec, cam_b.tvec, cam_b.K, cam_b.dist
    )
    rep_a = rep_a.reshape(-1, 2)
    rep_b = rep_b.reshape(-1, 2)

    err_a = np.linalg.norm(rep_a - pts_a[fin_idx], axis=1)
    err_b = np.linalg.norm(rep_b - pts_b[fin_idx], axis=1)
    mean_err = 0.5 * (err_a + err_b)
    max_err = np.maximum(err_a, err_b)

    pass_mask = pos_depth & (max_err <= max_reproj_px)

    reproj_err_a[fin_idx] = err_a
    reproj_err_b[fin_idx] = err_b
    reproj_err_px[fin_idx] = mean_err
    proj_a[fin_idx] = rep_a
    proj_b[fin_idx] = rep_b

    ok_idx = fin_idx[pass_mask]
    points_3d[ok_idx] = pts3d_fin[pass_mask]
    valid[ok_idx] = True

    return TriangulationResult(
        points_3d=points_3d,
        valid=valid,
        reproj_err_px=reproj_err_px,
        reproj_err_a=reproj_err_a,
        reproj_err_b=reproj_err_b,
        proj_a=proj_a,
        proj_b=proj_b,
    )
