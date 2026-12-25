"""Native SteamVR tracker output backend via SlimeVR-OpenVR-Driver Named Pipe."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import math
import os
import struct
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

import numpy as np

from .math_unity import normalize, rotmat_to_quat
from .rig import TrackerPose

DEFAULT_STEAMVR_PIPE = r"\\.\pipe\SlimeVRDriver"
VRBRIDGE_MAX_MESSAGE_SIZE = 1024
# The driver resets the connection if it reads more than 8192 bytes at once, so do not enlarge the outgoing buffer.
PIPE_OUT_BUFFER_SIZE = 8192
# The driver reports every other SteamVR device about 500 times a second.
PIPE_IN_BUFFER_SIZE = 65536
CLOSE_GRACE_S = 0.2
SLIMEVR_PROTOCOL_VERSION = 2

# SlimeVR TrackerRole enum (src/TrackerRole.hpp)
ROLE_NONE = 0
ROLE_WAIST = 1
ROLE_LEFT_FOOT = 2
ROLE_RIGHT_FOOT = 3
ROLE_CHEST = 4
ROLE_LEFT_KNEE = 5
ROLE_RIGHT_KNEE = 6
ROLE_LEFT_ELBOW = 7
ROLE_RIGHT_ELBOW = 8

# Position.DataSource enum (ProtobufMessages.proto)
DATA_SOURCE_NONE = 0
DATA_SOURCE_IMU = 1
DATA_SOURCE_PRECISION = 2
DATA_SOURCE_FULL = 3

# TrackerStatus.Status enum (ProtobufMessages.proto)
STATUS_DISCONNECTED = 0
STATUS_OK = 1
STATUS_BUSY = 2
STATUS_ERROR = 3
STATUS_OCCLUDED = 4

# ProtobufMessage oneof field numbers (ProtobufMessages.proto)
FIELD_POSITION = 1
FIELD_USER_ACTION = 2
FIELD_TRACKER_ADDED = 3
FIELD_TRACKER_STATUS = 4
FIELD_BATTERY = 5
FIELD_VERSION = 6


@dataclass(frozen=True, slots=True)
class SlimeTrackerSpec:
    """Mapping from rig tracker key ('1'..'8') to SlimeVR-OpenVR-Driver fields."""

    rig_id: str
    tracker_id: int
    tracker_role: int
    serial: str
    name: str


TRACKER_SPECS: dict[str, SlimeTrackerSpec] = {
    "1": SlimeTrackerSpec("1", 1, ROLE_WAIST, "VRCT_Waist", "VRChatTracker Waist"),
    "2": SlimeTrackerSpec("2", 2, ROLE_LEFT_FOOT, "VRCT_LeftFoot", "VRChatTracker Left Foot"),
    "3": SlimeTrackerSpec("3", 3, ROLE_RIGHT_FOOT, "VRCT_RightFoot", "VRChatTracker Right Foot"),
    "4": SlimeTrackerSpec("4", 4, ROLE_CHEST, "VRCT_Chest", "VRChatTracker Chest"),
    "5": SlimeTrackerSpec("5", 5, ROLE_LEFT_KNEE, "VRCT_LeftKnee", "VRChatTracker Left Knee"),
    "6": SlimeTrackerSpec("6", 6, ROLE_RIGHT_KNEE, "VRCT_RightKnee", "VRChatTracker Right Knee"),
    "7": SlimeTrackerSpec("7", 7, ROLE_LEFT_ELBOW, "VRCT_LeftElbow", "VRChatTracker Left Elbow"),
    "8": SlimeTrackerSpec("8", 8, ROLE_RIGHT_ELBOW, "VRCT_RightElbow", "VRChatTracker Right Elbow"),
}

_UNITY_TO_OPENVR_DIAG = np.diag([1.0, 1.0, -1.0])


# ---------------------------------------------------------------------------
# Pure-Python Protobuf3 wire encoder/decoder matching ProtobufMessages.proto
# ---------------------------------------------------------------------------

def _encode_varint(value: int) -> bytes:
    """Encode an unsigned/twos-complement int32 varint."""
    v = int(value)
    if v < 0:
        v &= 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        byte = v & 0x7F
        v >>= 7
        if v:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _decode_varint(buf: bytes, offset: int) -> tuple[int, int]:
    result = 0
    shift = 0
    idx = offset
    while idx < len(buf):
        b = buf[idx]
        idx += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, idx
        shift += 7
        if shift >= 64:
            raise ValueError("Malformed protobuf varint")
    raise ValueError("Truncated protobuf varint")


def _tag(field_number: int, wire_type: int) -> bytes:
    return _encode_varint((field_number << 3) | wire_type)


def _field_varint(field_number: int, value: int) -> bytes:
    return _tag(field_number, 0) + _encode_varint(value)


def _field_bytes(field_number: int, payload: bytes) -> bytes:
    return _tag(field_number, 2) + _encode_varint(len(payload)) + payload


def _field_string(field_number: int, text: str) -> bytes:
    return _field_bytes(field_number, text.encode("utf-8"))


def _field_float(field_number: int, value: float) -> bytes:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float for field {field_number}: {val!r}")
    return _tag(field_number, 5) + struct.pack("<f", val)


def encode_version(protocol_version: int = SLIMEVR_PROTOCOL_VERSION) -> bytes:
    """Encode ProtobufMessage{version: Version{protocol_version}}."""
    inner = _field_varint(1, int(protocol_version))
    return _field_bytes(FIELD_VERSION, inner)


def encode_tracker_added(
    tracker_id: int,
    tracker_serial: str,
    tracker_name: str,
    tracker_role: int,
    manufacturer: str = "VRChatTracker",
) -> bytes:
    """Encode ProtobufMessage{tracker_added: TrackerAdded{...}}."""
    inner = b"".join(
        (
            _field_varint(1, int(tracker_id)),
            _field_string(2, str(tracker_serial)),
            _field_string(3, str(tracker_name)),
            _field_varint(4, int(tracker_role)),
            _field_string(5, str(manufacturer)),
        )
    )
    return _field_bytes(FIELD_TRACKER_ADDED, inner)


def encode_tracker_status(tracker_id: int, status: int) -> bytes:
    """Encode ProtobufMessage{tracker_status: TrackerStatus{tracker_id, status}}."""
    inner = _field_varint(1, int(tracker_id)) + _field_varint(2, int(status))
    return _field_bytes(FIELD_TRACKER_STATUS, inner)


def encode_position(
    tracker_id: int,
    x: float,
    y: float,
    z: float,
    qx: float,
    qy: float,
    qz: float,
    qw: float,
    data_source: int = DATA_SOURCE_FULL,
) -> bytes:
    """Encode ProtobufMessage{position: Position{...}}."""
    inner = b"".join(
        (
            _field_varint(1, int(tracker_id)),
            _field_float(2, x),
            _field_float(3, y),
            _field_float(4, z),
            _field_float(5, qx),
            _field_float(6, qy),
            _field_float(7, qz),
            _field_float(8, qw),
            _field_varint(9, int(data_source)),
        )
    )
    return _field_bytes(FIELD_POSITION, inner)


def frame_bridge_message(payload: bytes) -> bytes:
    """Frame serialized ProtobufMessage with SlimeVR BridgeTransport 4-byte LE header (len + 4)."""
    wrapped_size = len(payload) + 4
    if wrapped_size > VRBRIDGE_MAX_MESSAGE_SIZE:
        raise ValueError(f"ProtobufMessage exceeds VRBRIDGE_MAX_MESSAGE_SIZE ({wrapped_size} > {VRBRIDGE_MAX_MESSAGE_SIZE})")
    return struct.pack("<I", wrapped_size) + payload


def decode_bridge_frames(stream: bytes) -> list[bytes]:
    """Split one or more BridgeTransport length-prefixed frames into raw ProtobufMessage payloads."""
    frames: list[bytes] = []
    idx = 0
    total = len(stream)
    while idx < total:
        if idx + 4 > total:
            raise ValueError("Truncated BridgeTransport length header")
        (wrapped_size,) = struct.unpack("<I", stream[idx : idx + 4])
        if wrapped_size < 4 or wrapped_size > VRBRIDGE_MAX_MESSAGE_SIZE:
            raise ValueError(f"Invalid BridgeTransport wrapped_size={wrapped_size}")
        payload_len = wrapped_size - 4
        start = idx + 4
        end = start + payload_len
        if end > total:
            raise ValueError("Truncated BridgeTransport frame payload")
        frames.append(stream[start:end])
        idx = end
    return frames


def _decode_wire_fields(buf: bytes) -> dict[int, list[tuple[int, int | bytes]]]:
    fields: dict[int, list[tuple[int, int | bytes]]] = {}
    idx = 0
    while idx < len(buf):
        key, idx = _decode_varint(buf, idx)
        field_num = key >> 3
        wire_type = key & 0x07
        if wire_type == 0:
            val, idx = _decode_varint(buf, idx)
            fields.setdefault(field_num, []).append((wire_type, val))
        elif wire_type == 2:
            length, idx = _decode_varint(buf, idx)
            end = idx + length
            if end > len(buf):
                raise ValueError("Truncated length-delimited field")
            fields.setdefault(field_num, []).append((wire_type, buf[idx:end]))
            idx = end
        elif wire_type == 5:
            end = idx + 4
            if end > len(buf):
                raise ValueError("Truncated fixed32 field")
            fields.setdefault(field_num, []).append((wire_type, buf[idx:end]))
            idx = end
        elif wire_type == 1:
            end = idx + 8
            if end > len(buf):
                raise ValueError("Truncated fixed64 field")
            fields.setdefault(field_num, []).append((wire_type, buf[idx:end]))
            idx = end
        else:
            raise ValueError(f"Unsupported protobuf wire_type={wire_type}")
    return fields


def decode_protobuf_message(payload: bytes) -> tuple[str, dict[str, object]]:
    """Decode a serialized ProtobufMessage into (variant_name, fields_dict) for verification."""
    top = _decode_wire_fields(payload)
    if FIELD_POSITION in top:
        sub = _decode_wire_fields(top[FIELD_POSITION][-1][1])  # type: ignore[arg-type]
        out: dict[str, object] = {}
        if 1 in sub:
            out["tracker_id"] = int(sub[1][-1][1])  # type: ignore[arg-type]
        for fnum, name in ((2, "x"), (3, "y"), (4, "z"), (5, "qx"), (6, "qy"), (7, "qz"), (8, "qw"), (10, "vx"), (11, "vy"), (12, "vz")):
            if fnum in sub:
                out[name] = struct.unpack("<f", sub[fnum][-1][1])[0]  # type: ignore[arg-type]
        if 9 in sub:
            out["data_source"] = int(sub[9][-1][1])  # type: ignore[arg-type]
        return "position", out
    if FIELD_TRACKER_ADDED in top:
        sub = _decode_wire_fields(top[FIELD_TRACKER_ADDED][-1][1])  # type: ignore[arg-type]
        return "tracker_added", {
            "tracker_id": int(sub[1][-1][1]) if 1 in sub else 0,  # type: ignore[arg-type]
            "tracker_serial": bytes(sub[2][-1][1]).decode("utf-8") if 2 in sub else "",  # type: ignore[arg-type]
            "tracker_name": bytes(sub[3][-1][1]).decode("utf-8") if 3 in sub else "",  # type: ignore[arg-type]
            "tracker_role": int(sub[4][-1][1]) if 4 in sub else 0,  # type: ignore[arg-type]
            "manufacturer": bytes(sub[5][-1][1]).decode("utf-8") if 5 in sub else "",  # type: ignore[arg-type]
        }
    if FIELD_TRACKER_STATUS in top:
        sub = _decode_wire_fields(top[FIELD_TRACKER_STATUS][-1][1])  # type: ignore[arg-type]
        return "tracker_status", {
            "tracker_id": int(sub[1][-1][1]) if 1 in sub else 0,  # type: ignore[arg-type]
            "status": int(sub[2][-1][1]) if 2 in sub else 0,  # type: ignore[arg-type]
        }
    if FIELD_VERSION in top:
        sub = _decode_wire_fields(top[FIELD_VERSION][-1][1])  # type: ignore[arg-type]
        return "version", {
            "protocol_version": int(sub[1][-1][1]) if 1 in sub else 0,  # type: ignore[arg-type]
        }
    return "unknown", {}


# ---------------------------------------------------------------------------
# Coordinate conversion: Unity (LH +X right, +Y up, +Z fwd) -> OpenVR (RH -Z fwd)
# ---------------------------------------------------------------------------

def unity_pose_to_openvr(
    position_m: np.ndarray,
    rotation_matrix: np.ndarray,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Convert Unity LH pose (meters, 3x3 rotmat) to OpenVR RH pose (pos_xyz, quat_xyzw)."""
    pos = np.asarray(position_m, dtype=np.float64).reshape(3)
    R_unity = np.asarray(rotation_matrix, dtype=np.float64).reshape(3, 3)
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(R_unity))):
        raise ValueError("Non-finite Unity pose passed to unity_pose_to_openvr")

    pos_ovr = (float(pos[0]), float(pos[1]), float(-pos[2]))
    R_ovr = _UNITY_TO_OPENVR_DIAG @ R_unity @ _UNITY_TO_OPENVR_DIAG
    q = normalize(rotmat_to_quat(R_ovr), fallback=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
    if float(q[3]) < 0.0:
        q = -q
    return pos_ovr, (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


# ---------------------------------------------------------------------------
# Windows Named Pipe server (SlimeVR-OpenVR-Driver connects as BridgeClient)
# ---------------------------------------------------------------------------

if os.name == "nt":
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _PIPE_ACCESS_DUPLEX = 0x00000003
    _FILE_FLAG_OVERLAPPED = 0x40000000
    _PIPE_TYPE_BYTE = 0x00000000
    _PIPE_READMODE_BYTE = 0x00000000
    _PIPE_WAIT = 0x00000000
    _INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value
    _ERROR_IO_PENDING = 997
    _ERROR_PIPE_CONNECTED = 535
    _WAIT_OBJECT_0 = 0
    _WAIT_TIMEOUT = 258
    _WAIT_FAILED = 0xFFFFFFFF

    class _OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    _kernel32.CreateNamedPipeW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
    ]
    _kernel32.CreateNamedPipeW.restype = wintypes.HANDLE

    _kernel32.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    _kernel32.CreateEventW.restype = wintypes.HANDLE

    _kernel32.SetEvent.argtypes = [wintypes.HANDLE]
    _kernel32.SetEvent.restype = wintypes.BOOL

    _kernel32.ResetEvent.argtypes = [wintypes.HANDLE]
    _kernel32.ResetEvent.restype = wintypes.BOOL

    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL

    _kernel32.ConnectNamedPipe.argtypes = [wintypes.HANDLE, ctypes.POINTER(_OVERLAPPED)]
    _kernel32.ConnectNamedPipe.restype = wintypes.BOOL

    _kernel32.CancelIoEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(_OVERLAPPED)]
    _kernel32.CancelIoEx.restype = wintypes.BOOL

    _kernel32.WaitForMultipleObjects.argtypes = [
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
        wintypes.BOOL,
        wintypes.DWORD,
    ]
    _kernel32.WaitForMultipleObjects.restype = wintypes.DWORD

    _kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _kernel32.WaitForSingleObject.restype = wintypes.DWORD

    _kernel32.GetOverlappedResult.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_OVERLAPPED),
        ctypes.POINTER(wintypes.DWORD),
        wintypes.BOOL,
    ]
    _kernel32.GetOverlappedResult.restype = wintypes.BOOL

    _kernel32.WriteFile.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(_OVERLAPPED),
    ]
    _kernel32.WriteFile.restype = wintypes.BOOL

    _kernel32.ReadFile.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(_OVERLAPPED),
    ]
    _kernel32.ReadFile.restype = wintypes.BOOL

    _kernel32.PeekNamedPipe.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
    ]
    _kernel32.PeekNamedPipe.restype = wintypes.BOOL
else:  # pragma: no cover - Windows target only
    _kernel32 = None


def is_named_pipe_available(pipe_name: str = DEFAULT_STEAMVR_PIPE) -> bool:
    """Return True if a Windows Named Pipe server is currently listening at pipe_name."""
    if os.name != "nt":
        return False
    # os.path.exists() would open the pipe and take the connection meant for the driver.
    prefix = "\\\\.\\pipe\\"
    wanted = pipe_name.lower().removeprefix(prefix)
    return any(name.lower() == wanted for name in os.listdir(prefix))


class SteamVRSlimeSender:
    """Non-blocking Named Pipe server speaking SlimeVR-OpenVR-Driver Protobuf."""

    def __init__(
        self,
        pipe_name: str = DEFAULT_STEAMVR_PIPE,
        dry_run: bool = False,
        manufacturer: str = "VRChatTracker",
        auto_start: bool = True,
        write_timeout_ms: int = 100,
        on_driver_message: Callable[[str, dict[str, object]], None] | None = None,
    ) -> None:
        self.pipe_name = str(pipe_name)
        self.dry_run = bool(dry_run)
        self.manufacturer = str(manufacturer)
        self.write_timeout_ms = max(10, int(write_timeout_ms))
        # Called on the worker thread with (variant, fields) of each driver message; must not raise.
        self.on_driver_message = on_driver_message
        self._rx_buf = bytearray()

        self._lock = threading.Lock()
        self._stop_flag = False
        self._started = False
        self._thread: threading.Thread | None = None

        self._stop_event: wintypes.HANDLE | None = None
        self._wake_event: wintypes.HANDLE | None = None

        self._desired_ids: tuple[str, ...] = ()
        self._pending_batch: bytes | None = None
        self._pending_msg_count: int = 0
        self._has_connected_once = False

        # Telemetry (read from main thread / HUD / summary)
        self.connected = False
        self.packets_sent = 0
        self.frames_sent = 0
        self.packets_dropped = 0
        self.reconnect_count = 0
        self.last_send_ms = 0.0
        self.last_packet_bytes = b""
        self._last_err_log_ts = 0.0

        if auto_start and not self.dry_run:
            self.start()

    def _log_error_rl(self, msg: str, interval_s: float = 5.0) -> None:
        now = time.monotonic()
        if (now - self._last_err_log_ts) >= interval_s:
            self._last_err_log_ts = now
            print(f"[steamvr] {msg}", file=sys.stderr)

    def start(self) -> None:
        """Start the background Named Pipe server thread (no-op on dry_run or non-Windows)."""
        if self.dry_run or self._started:
            return
        if os.name != "nt" or _kernel32 is None:
            self._log_error_rl("Named Pipe server is only supported on Windows.")
            return

        self._stop_flag = False
        self._stop_event = _kernel32.CreateEventW(None, True, False, None)
        self._wake_event = _kernel32.CreateEventW(None, False, False, None)
        self._started = True
        self._thread = threading.Thread(
            target=self._pipe_server_loop,
            name="SteamVRSlimePipe",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        """Report the trackers as disconnected and stop the background Named Pipe server thread."""
        self._stop_flag = True
        if os.name == "nt" and _kernel32 is not None and self._stop_event is not None:
            _kernel32.SetEvent(self._stop_event)
        if self._thread is not None:
            # The worker may still have to finish three writes: control, poses and the disconnect report.
            self._thread.join(timeout=1.5 + 3.0 * self.write_timeout_ms / 1000.0)
            if self._thread.is_alive():
                self._log_error_rl("Pipe thread did not stop in time.", interval_s=0.0)
                return  # it still uses the events below
            self._thread = None
        if os.name == "nt" and _kernel32 is not None:
            if self._stop_event is not None:
                _kernel32.CloseHandle(self._stop_event)
                self._stop_event = None
            if self._wake_event is not None:
                _kernel32.CloseHandle(self._wake_event)
                self._wake_event = None
        self.connected = False
        self._started = False

    def send_poses(
        self,
        poses: Mapping[str, TrackerPose],
        tracker_ids: Iterable[str],
    ) -> bool:
        """Encode current tracker poses and queue them without blocking the 30 Hz loop."""
        t0 = time.perf_counter()
        active_ids: list[str] = []
        frames: list[bytes] = []

        for tid in tracker_ids:
            spec = TRACKER_SPECS.get(tid)
            if spec is None:
                continue
            active_ids.append(tid)
            tp = poses.get(tid)
            if tp is None or not tp.valid:
                continue
            try:
                pos_ovr, quat_ovr = unity_pose_to_openvr(tp.position_m, tp.rotation_matrix)
                msg = encode_position(
                    tracker_id=spec.tracker_id,
                    x=pos_ovr[0],
                    y=pos_ovr[1],
                    z=pos_ovr[2],
                    qx=quat_ovr[0],
                    qy=quat_ovr[1],
                    qz=quat_ovr[2],
                    qw=quat_ovr[3],
                    data_source=DATA_SOURCE_FULL,
                )
                frames.append(frame_bridge_message(msg))
            except ValueError:
                with self._lock:
                    self.packets_dropped += 1

        desired_tuple = tuple(active_ids)
        batch = b"".join(frames)
        msg_count = len(frames)

        if self.dry_run:
            with self._lock:
                self._desired_ids = desired_tuple
                self.last_packet_bytes = batch
                if msg_count > 0:
                    self.packets_sent += msg_count
                    self.frames_sent += 1
                self.last_send_ms = (time.perf_counter() - t0) * 1000.0
            return msg_count > 0

        with self._lock:
            self._desired_ids = desired_tuple
            if self.connected:
                self.packets_dropped += self._pending_msg_count  # replaced before the worker sent them
            self._pending_batch = batch if msg_count > 0 else None
            self._pending_msg_count = msg_count
            if batch:
                self.last_packet_bytes = batch
            self.last_send_ms = (time.perf_counter() - t0) * 1000.0

        if os.name == "nt" and _kernel32 is not None and self._wake_event is not None:
            _kernel32.SetEvent(self._wake_event)

        return msg_count > 0 and self.connected

    def get_telemetry(self) -> dict[str, object]:
        """Return a snapshot of SteamVR pipe sender counters."""
        with self._lock:
            return {
                "pipe_name": self.pipe_name,
                "connected": bool(self.connected),
                "ever_connected": bool(self._has_connected_once),  # still true in the summary written after close()
                "packets_sent": int(self.packets_sent),
                "frames_sent": int(self.frames_sent),
                "packets_dropped": int(self.packets_dropped),
                "reconnect_count": int(self.reconnect_count),
                "last_send_ms": round(float(self.last_send_ms), 3),
            }

    # ------------------------------------------------------------------
    # Windows Overlapped Named Pipe internals (runs only on worker thread)
    # ------------------------------------------------------------------

    def _finish_overlapped(
        self,
        h_pipe: wintypes.HANDLE,
        ov: _OVERLAPPED,
        timeout_ms: int,
        stop_event: wintypes.HANDLE | None = None,
    ) -> int | None:
        """Wait for a pending operation and return its byte count, or None if it failed or was cancelled."""
        events = [ov.hEvent] if stop_event is None else [ov.hEvent, stop_event]
        handles = (wintypes.HANDLE * len(events))(*events)
        if _kernel32.WaitForMultipleObjects(len(events), handles, False, timeout_ms) != _WAIT_OBJECT_0:
            _kernel32.CancelIoEx(h_pipe, ctypes.byref(ov))
        # Wait for the cancellation too: until then the kernel still writes into ov and the data buffer.
        count = wintypes.DWORD(0)
        if not _kernel32.GetOverlappedResult(h_pipe, ctypes.byref(ov), ctypes.byref(count), True):
            return None
        return int(count.value)

    def _write_overlapped(self, h_pipe: wintypes.HANDLE, data: bytes) -> bool:
        if not data or _kernel32 is None:
            return True
        ov = _OVERLAPPED()
        ov.hEvent = _kernel32.CreateEventW(None, True, False, None)
        if not ov.hEvent:
            return False
        try:
            buf = ctypes.create_string_buffer(data, len(data))
            written = wintypes.DWORD(0)
            ok = _kernel32.WriteFile(
                h_pipe,
                buf,
                len(data),
                ctypes.byref(written),
                ctypes.byref(ov),
            )
            if ok:
                return int(written.value) == len(data)
            if ctypes.get_last_error() != _ERROR_IO_PENDING:
                return False
            # close() does not interrupt a write: half a message would spoil the disconnect report after it.
            return self._finish_overlapped(h_pipe, ov, self.write_timeout_ms) == len(data)
        finally:
            _kernel32.CloseHandle(ov.hEvent)

    def _drain_incoming(self, h_pipe: wintypes.HANDLE) -> bool:
        """Read everything the SlimeVR driver has sent so its writes never stall. False if the driver is gone."""
        if _kernel32 is None:
            return False
        for _ in range(16):  # bounded, so that a flood cannot hold back our poses
            avail = wintypes.DWORD(0)
            if not _kernel32.PeekNamedPipe(h_pipe, None, 0, None, ctypes.byref(avail), None):
                return False
            if avail.value == 0:
                return True
            data = self._read_overlapped(h_pipe, min(PIPE_IN_BUFFER_SIZE, int(avail.value)))
            if data is None:
                return False
            if self.on_driver_message is not None:
                self._dispatch_incoming(data)
        return True

    def _read_overlapped(self, h_pipe: wintypes.HANDLE, size: int) -> bytes | None:
        ov = _OVERLAPPED()
        ov.hEvent = _kernel32.CreateEventW(None, True, False, None)
        if not ov.hEvent:
            return None
        try:
            buf = ctypes.create_string_buffer(size)
            count = wintypes.DWORD(0)
            if _kernel32.ReadFile(h_pipe, buf, size, ctypes.byref(count), ctypes.byref(ov)):
                return buf.raw[: count.value]
            if ctypes.get_last_error() != _ERROR_IO_PENDING:
                return None
            done = self._finish_overlapped(h_pipe, ov, 20)
            return None if done is None else buf.raw[:done]
        finally:
            _kernel32.CloseHandle(ov.hEvent)

    def _dispatch_incoming(self, data: bytes) -> None:
        """Pass complete driver messages to on_driver_message; keep an unfinished one for the next read."""
        self._rx_buf += data
        while len(self._rx_buf) >= 4:
            (size,) = struct.unpack_from("<I", self._rx_buf)
            if not 4 <= size <= VRBRIDGE_MAX_MESSAGE_SIZE:
                self._log_error_rl(f"Unexpected message size from the driver: {size}")
                self._rx_buf.clear()
                return
            if len(self._rx_buf) < size:
                return
            payload = bytes(self._rx_buf[4:size])
            del self._rx_buf[:size]
            try:
                variant, fields = decode_protobuf_message(payload)
            except ValueError as exc:
                self._log_error_rl(f"Unreadable message from the driver: {exc}")
                continue
            self.on_driver_message(variant, fields)

    def _wait_for_connect(self, h_pipe: wintypes.HANDLE) -> bool:
        if _kernel32 is None or self._stop_event is None:
            return False
        ov = _OVERLAPPED()
        ov.hEvent = _kernel32.CreateEventW(None, True, False, None)
        if not ov.hEvent:
            return False
        try:
            ok = _kernel32.ConnectNamedPipe(h_pipe, ctypes.byref(ov))
            if ok:
                return True
            err = ctypes.get_last_error()
            if err == _ERROR_PIPE_CONNECTED:
                return True
            if err != _ERROR_IO_PENDING:
                self._log_error_rl(f"ConnectNamedPipe failed (winerr={err})")
                return False
            return self._finish_overlapped(h_pipe, ov, 0xFFFFFFFF, self._stop_event) is not None
        finally:
            _kernel32.CloseHandle(ov.hEvent)

    def _pipe_server_loop(self) -> None:
        assert _kernel32 is not None
        assert self._stop_event is not None
        assert self._wake_event is not None

        while not self._stop_flag:
            h_pipe = _kernel32.CreateNamedPipeW(
                self.pipe_name,
                _PIPE_ACCESS_DUPLEX | _FILE_FLAG_OVERLAPPED,
                _PIPE_TYPE_BYTE | _PIPE_READMODE_BYTE | _PIPE_WAIT,
                4,
                PIPE_OUT_BUFFER_SIZE,
                PIPE_IN_BUFFER_SIZE,
                0,
                None,
            )
            if h_pipe == _INVALID_HANDLE_VALUE or not h_pipe:
                err = ctypes.get_last_error()
                self._log_error_rl(f"CreateNamedPipeW('{self.pipe_name}') failed (winerr={err})")
                _kernel32.WaitForSingleObject(self._stop_event, 250)
                continue

            try:
                if not self._wait_for_connect(h_pipe):
                    continue

                with self._lock:
                    if self._has_connected_once:
                        self.reconnect_count += 1
                    self._has_connected_once = True
                    self.connected = True
                print(f"[steamvr] Connected -> {self.pipe_name}")

                self._rx_buf.clear()
                registered_ids: set[str] = set()
                handles = (wintypes.HANDLE * 2)(self._stop_event, self._wake_event)

                while True:
                    stopping = self._stop_flag
                    if not self._drain_incoming(h_pipe):
                        break

                    with self._lock:
                        desired = set(self._desired_ids)
                        batch = self._pending_batch
                        msg_count = self._pending_msg_count
                        self._pending_batch = None
                        self._pending_msg_count = 0
                    if stopping:
                        # Only report every tracker as disconnected; a pose after that would revive it.
                        desired, batch, msg_count = set(), None, 0

                    # Register newly requested trackers and mark removed trackers disconnected
                    control_frames: list[bytes] = []
                    added_now: list[str] = []
                    removed_now: list[str] = []

                    for tid in sorted(desired - registered_ids):
                        spec = TRACKER_SPECS.get(tid)
                        if spec is None:
                            continue
                        control_frames.append(
                            frame_bridge_message(
                                encode_tracker_added(
                                    tracker_id=spec.tracker_id,
                                    tracker_serial=spec.serial,
                                    tracker_name=spec.name,
                                    tracker_role=spec.tracker_role,
                                    manufacturer=self.manufacturer,
                                )
                            )
                        )
                        control_frames.append(
                            frame_bridge_message(encode_tracker_status(spec.tracker_id, STATUS_OK))
                        )
                        added_now.append(tid)

                    for tid in sorted(registered_ids - desired):
                        spec = TRACKER_SPECS.get(tid)
                        if spec is not None:
                            control_frames.append(
                                frame_bridge_message(encode_tracker_status(spec.tracker_id, STATUS_DISCONNECTED))
                            )
                        removed_now.append(tid)

                    if control_frames:
                        t_w0 = time.perf_counter()
                        if not self._write_overlapped(h_pipe, b"".join(control_frames)):
                            with self._lock:
                                self.packets_dropped += msg_count
                            break
                        with self._lock:
                            self.packets_sent += len(control_frames)
                            self.last_send_ms = (time.perf_counter() - t_w0) * 1000.0
                        registered_ids.update(added_now)
                        registered_ids.difference_update(removed_now)

                    if batch:
                        t_w0 = time.perf_counter()
                        if not self._write_overlapped(h_pipe, batch):
                            with self._lock:
                                self.packets_dropped += msg_count
                            break
                        with self._lock:
                            self.packets_sent += msg_count
                            self.frames_sent += 1
                            self.last_send_ms = (time.perf_counter() - t_w0) * 1000.0

                    if stopping:
                        # Give the driver time to read the report: closing the pipe can make it drop unread data.
                        deadline = time.monotonic() + CLOSE_GRACE_S
                        while control_frames and time.monotonic() < deadline and self._drain_incoming(h_pipe):
                            time.sleep(0.01)
                        break
                    if _kernel32.WaitForMultipleObjects(2, handles, False, 50) == _WAIT_FAILED:
                        break
            finally:
                with self._lock:
                    was_conn = self.connected
                    self.connected = False
                if was_conn and not self._stop_flag:
                    self._log_error_rl(f"Pipe disconnected ({self.pipe_name}); waiting for SteamVR reconnect...")
                # No DisconnectNamedPipe: it always discards what the driver has not read yet.
                _kernel32.CloseHandle(h_pipe)
