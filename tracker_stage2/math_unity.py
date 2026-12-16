"""Unity left-handed coordinate math, ZXY Euler extraction, and quaternion SLERP."""

from __future__ import annotations

import math

import numpy as np


def normalize(vec: np.ndarray, fallback: np.ndarray | None = None, eps: float = 1e-9) -> np.ndarray:
    """Return unit-length vector, falling back safely if norm is near zero."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n < eps:
        if fallback is not None:
            fb = np.asarray(fallback, dtype=np.float64).reshape(-1)
            fn = float(np.linalg.norm(fb))
            if math.isfinite(fn) and fn >= eps:
                return fb / fn
        out = np.zeros_like(v, dtype=np.float64)
        if out.size > 0:
            out[0] = 1.0
        return out
    return v / n


def euler_zxy_to_rotmat(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Build 3x3 rotation matrix matching Unity Quaternion.Euler(rx, ry, rz): Ry @ Rx @ Rz."""
    ax = math.radians(rx_deg)
    ay = math.radians(ry_deg)
    az = math.radians(rz_deg)

    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)

    rx_m = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry_m = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz_m = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return ry_m @ rx_m @ rz_m


def rotmat_to_euler_zxy(R: np.ndarray) -> np.ndarray:
    """Extract Unity ZXY Euler angles (rx, ry, rz) in degrees from a 3x3 rotation matrix."""
    mat = np.asarray(R, dtype=np.float64).reshape(3, 3)
    s_x = float(np.clip(-mat[1, 2], -1.0, 1.0))
    rx = math.degrees(math.asin(s_x))

    if abs(mat[1, 2]) > 0.999999:
        rz = 0.0
        ry = math.degrees(math.atan2(-mat[2, 0], mat[0, 0]))
    else:
        ry = math.degrees(math.atan2(mat[0, 2], mat[2, 2]))
        rz = math.degrees(math.atan2(mat[1, 0], mat[1, 1]))

    return np.array([rx, ry, rz], dtype=np.float64)


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to unit quaternion [x, y, z, w]."""
    m = np.asarray(R, dtype=np.float64).reshape(3, 3)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])

    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s

    q = np.array([x, y, z, w], dtype=np.float64)
    return normalize(q, fallback=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [x, y, z, w] to a 3x3 rotation matrix."""
    qn = normalize(q, fallback=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
    x, y, z, w = float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def quat_slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Hemisphere-aligned SLERP between two [x, y, z, w] quaternions."""
    t = float(np.clip(alpha, 0.0, 1.0))
    a = normalize(q0, fallback=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
    b = normalize(q1, fallback=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))

    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot

    if dot > 0.9995:
        return normalize((1.0 - t) * a + t * b)

    theta_0 = math.acos(min(1.0, max(-1.0, dot)))
    sin_theta_0 = math.sin(theta_0)
    if abs(sin_theta_0) < 1e-9:
        return a

    theta = theta_0 * t
    sin_theta = math.sin(theta)
    s0 = math.cos(theta) - dot * (sin_theta / sin_theta_0)
    s1 = sin_theta / sin_theta_0
    return normalize(s0 * a + s1 * b)


def make_basis_right_up(right_hint: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    """Build orthonormal right-handed 3x3 basis [b_right, b_up, b_forward] in Unity coords."""
    b_up = normalize(up_hint, fallback=np.array([0.0, 1.0, 0.0], dtype=np.float64))
    r_ortho = np.asarray(right_hint, dtype=np.float64) - float(np.dot(right_hint, b_up)) * b_up
    b_right = normalize(r_ortho, fallback=np.array([1.0, 0.0, 0.0], dtype=np.float64))
    if abs(float(np.dot(b_right, b_up))) > 0.99:
        fallback_r = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(fallback_r, b_up))) > 0.9:
            fallback_r = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        b_right = normalize(fallback_r - float(np.dot(fallback_r, b_up)) * b_up)
    b_forward = normalize(np.cross(b_right, b_up))
    b_right = normalize(np.cross(b_up, b_forward))
    return np.column_stack([b_right, b_up, b_forward])


def make_basis_forward_up(forward_hint: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    """Build orthonormal 3x3 basis [b_right, b_up, b_forward] prioritizing forward and up."""
    b_forward = normalize(forward_hint, fallback=np.array([0.0, 0.0, 1.0], dtype=np.float64))
    up_vec = normalize(up_hint, fallback=np.array([0.0, 1.0, 0.0], dtype=np.float64))
    right_raw = np.cross(up_vec, b_forward)
    if float(np.linalg.norm(right_raw)) < 1e-6:
        alt_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(alt_up, b_forward))) > 0.95:
            alt_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        right_raw = np.cross(alt_up, b_forward)
    b_right = normalize(right_raw)
    b_up = normalize(np.cross(b_forward, b_right))
    return np.column_stack([b_right, b_up, b_forward])
