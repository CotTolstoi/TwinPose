"""Non-blocking UDP telemetry streamer for the real-time Blender 3D FBT viewer."""

from __future__ import annotations

import json
import socket
import time
from typing import Any, Mapping

import numpy as np

from .math_unity import normalize, rotmat_to_quat
from .rig import TrackerPose

DEFAULT_BLENDER_HOST = "127.0.0.1"
DEFAULT_BLENDER_PORT = 9870
MAX_DATAGRAM_BYTES = 4096

# Change-of-basis C between Unity left-handed (+X right, +Y up, +Z forward)
# and Blender right-handed Z-up (+X right, +Y forward, +Z up).
_UNITY_TO_BLENDER = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

RIG_ID_TO_TRACKER_NAME: dict[str, str] = {
    "1": "waist",
    "2": "left_foot",
    "3": "right_foot",
    "4": "chest",
    "5": "left_knee",
    "6": "right_knee",
    "7": "left_elbow",
    "8": "right_elbow",
    "head": "head",
}

KEY_JOINT_INDICES: dict[str, int] = {
    "nose": 0,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
    "head": 17,
    "neck": 18,
    "hip": 19,
    "left_big_toe": 20,
    "right_big_toe": 21,
    "left_small_toe": 22,
    "right_small_toe": 23,
    "left_heel": 24,
    "right_heel": 25,
}


def unity_pos_to_blender(pos_u: np.ndarray) -> np.ndarray:
    """Convert Unity left-handed meters (X right, Y up, Z fwd) to Blender Z-up (X right, Y fwd, Z up)."""
    arr = np.asarray(pos_u, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != 3:
            raise ValueError(f"Expected 3-element vector, got {arr.shape}")
        return np.array([arr[0], arr[2], arr[1]], dtype=np.float64)
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected last dimension 3, got {arr.shape}")
    out = np.empty_like(arr, dtype=np.float64)
    out[..., 0] = arr[..., 0]
    out[..., 1] = arr[..., 2]
    out[..., 2] = arr[..., 1]
    return out


def unity_rotmat_to_blender(R_u: np.ndarray) -> np.ndarray:
    """Convert a 3x3 Unity rotation matrix [b_right, b_up, b_fwd] to Blender [b_right, b_fwd, b_up]."""
    mat = np.asarray(R_u, dtype=np.float64).reshape(3, 3)
    return _UNITY_TO_BLENDER @ mat @ _UNITY_TO_BLENDER


def unity_rotmat_to_blender_quat_wxyz(R_u: np.ndarray) -> np.ndarray:
    """Convert a 3x3 Unity rotation matrix to Blender unit quaternion [w, x, y, z]."""
    R_b = unity_rotmat_to_blender(R_u)
    q_xyzw = normalize(rotmat_to_quat(R_b), fallback=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def _round_vec(vec: np.ndarray, decimals: int = 4) -> list[float]:
    return [round(float(x), decimals) for x in vec]


class BlenderUDPSender:
    """Fire-and-forget non-blocking UDP telemetry sender for the Blender 3D viewer."""

    def __init__(
        self,
        host: str = DEFAULT_BLENDER_HOST,
        port: int = DEFAULT_BLENDER_PORT,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self._sock: socket.socket | None = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self.packets_sent: int = 0
        self.send_errors: int = 0
        self.last_send_ms: float = 0.0
        self.last_packet_bytes: int = 0
        self.frame_id: int = 0

    def build_packet(
        self,
        ts: float,
        points_unity_m: np.ndarray,
        valid: np.ndarray,
        poses: Mapping[str, TrackerPose] | None = None,
        frame_id: int | None = None,
    ) -> dict[str, Any]:
        """Build JSON-serializable telemetry dict in Blender right-handed Z-up coordinates."""
        pts_u = np.asarray(points_unity_m, dtype=np.float64).reshape(26, 3)
        val = np.asarray(valid, dtype=bool).reshape(26)

        if frame_id is None:
            self.frame_id += 1
            fid = self.frame_id
        else:
            fid = int(frame_id)
            self.frame_id = fid

        joints_out: dict[str, list[float]] = {}
        for name, idx in KEY_JOINT_INDICES.items():
            if bool(val[idx]) and bool(np.all(np.isfinite(pts_u[idx]))):
                p_b = unity_pos_to_blender(pts_u[idx])
                joints_out[name] = _round_vec(p_b)

        trackers_out: dict[str, dict[str, Any]] = {}
        if poses:
            for rig_id, tp in poses.items():
                name = RIG_ID_TO_TRACKER_NAME.get(str(rig_id))
                if name is None or not tp.valid:
                    continue
                if not (np.all(np.isfinite(tp.position_m)) and np.all(np.isfinite(tp.rotation_matrix))):
                    continue
                p_b = unity_pos_to_blender(tp.position_m)
                q_wxyz = unity_rotmat_to_blender_quat_wxyz(tp.rotation_matrix)
                trackers_out[name] = {
                    "p": _round_vec(p_b),
                    "q": _round_vec(q_wxyz, decimals=5),
                    "v": 1,
                }

        return {
            "v": 1,
            "ts": round(float(ts), 4),
            "frame_id": fid,
            "valid_mask": [1 if bool(v) else 0 for v in val],
            "joints": joints_out,
            "trackers": trackers_out,
        }

    @staticmethod
    def encode_packet(packet: Mapping[str, Any]) -> bytes:
        """Encode telemetry packet as compact UTF-8 JSON bytes."""
        return json.dumps(packet, separators=(",", ":"), ensure_ascii=True).encode("utf-8")

    def send_frame(
        self,
        ts: float,
        points_unity_m: np.ndarray,
        valid: np.ndarray,
        poses: Mapping[str, TrackerPose] | None = None,
        frame_id: int | None = None,
    ) -> bool:
        """Serialize and send a single non-blocking UDP datagram; never raises on network errors."""
        if self._sock is None:
            return False
        t0 = time.perf_counter()
        try:
            packet = self.build_packet(ts, points_unity_m, valid, poses=poses, frame_id=frame_id)
            data = self.encode_packet(packet)
            self.last_packet_bytes = len(data)
            self._sock.sendto(data, (self.host, self.port))
            self.packets_sent += 1
            self.last_send_ms = (time.perf_counter() - t0) * 1000.0
            return True
        except OSError:
            self.send_errors += 1
            self.last_send_ms = (time.perf_counter() - t0) * 1000.0
            return False
        except Exception:
            self.send_errors += 1
            self.last_send_ms = (time.perf_counter() - t0) * 1000.0
            return False

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def __enter__(self) -> BlenderUDPSender:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
