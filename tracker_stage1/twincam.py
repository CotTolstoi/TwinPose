"""PC client for the TwinCam Android app: H.264 over TCP with capture times expressed in the PC clock.

Source format: twincam://HOST[:PORT][?exposure_ns=10000000&iso=3200&focus_distance=0.3&bitrate=8000000]

Unlike an MJPEG stream, every frame carries the moment it was exposed. The phone clock is mapped to
time.perf_counter() with UDP pings, so stereo pairing does not depend on network delay. With sync_period_us set to
the same value for two phones, both are steered onto one time grid and expose at (almost) the same moment; this only
works when both sensors can run at that frame period.
"""

from __future__ import annotations

import json
import math
import socket
import struct
import threading
import time
from collections import deque
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import cv2
import numpy as np

TWINCAM_SCHEME = "twincam"
DEFAULT_PORT = 8090
DEFAULT_CONFIG: dict[str, int | float] = {
    "width": 1280,
    "height": 720,
    "fps": 30,
    "bitrate": 8_000_000,
    "exposure_ns": 10_000_000,
    "iso": 3200,
    "focus_distance": 0.30,
    "sync_period_us": 0,
}

_FRAME_MAGIC = 0x31435054
_PING_MAGIC = 0x47505054
# magic, key, reserved, reserved, seq, size, mid-exposure ns, sent ns, exposure us, rolling shutter us
_HEADER = struct.Struct("<IBBHIIqqII")
_MAX_FRAME_BYTES = 8 * 1024 * 1024


def is_twincam_url(source: object) -> bool:
    return isinstance(source, str) and source.lower().startswith(f"{TWINCAM_SCHEME}://")


def parse_twincam_url(url: str) -> tuple[str, int, dict[str, int | float]]:
    """Split a twincam:// URL into host, port and the camera settings sent to the phone."""
    parts = urlsplit(url)
    if parts.scheme.lower() != TWINCAM_SCHEME or not parts.hostname:
        raise ValueError(f"Invalid TwinCam source {url!r}; expected twincam://HOST[:PORT]")
    config = dict(DEFAULT_CONFIG)
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        if key not in config:
            raise ValueError(f"Unknown TwinCam option {key!r}; expected one of {sorted(config)}")
        config[key] = float(value) if key == "focus_distance" else int(value)
    return parts.hostname, parts.port or DEFAULT_PORT, config


class ClockSync:
    """Maps the phone's monotonic clock to time.perf_counter() using the lowest-latency recent ping."""

    def __init__(self, host: str, port: int, window_s: float = 10.0) -> None:
        self._addr = (host, port)
        self._window_s = window_s
        self._samples: deque[tuple[float, int, int]] = deque()  # (pc time, rtt ns, phone - pc offset ns)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="twincam-clock", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def add_sample(self, sent_ns: int, phone_ns: int, received_ns: int) -> None:
        rtt = received_ns - sent_ns
        if rtt < 0:
            return
        now_s = received_ns * 1e-9
        with self._lock:
            self._samples.append((now_s, rtt, phone_ns - (sent_ns + received_ns) // 2))
            while self._samples and self._samples[0][0] < now_s - self._window_s:
                self._samples.popleft()

    def _best(self) -> tuple[float, int, int] | None:
        with self._lock:
            return min(self._samples, key=lambda s: s[1]) if self._samples else None

    @property
    def ready(self) -> bool:
        with self._lock:
            return len(self._samples) >= 8

    @property
    def rtt_ms(self) -> float:
        best = self._best()
        return best[1] * 1e-6 if best else math.nan

    def to_pc_seconds(self, phone_ns: int) -> float | None:
        best = self._best()
        return None if best is None else (phone_ns - best[2]) * 1e-9

    def _loop(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(0.15)
            count = 0
            while not self._stop.is_set():
                count += 1
                sent = time.perf_counter_ns()
                try:
                    sock.sendto(struct.pack("<IIq", _PING_MAGIC, count, sent), self._addr)
                    while True:
                        data, _ = sock.recvfrom(64)
                        received = time.perf_counter_ns()
                        if len(data) == 24:
                            magic, seq, echoed, phone_ns = struct.unpack("<IIqq", data)
                            if magic == _PING_MAGIC and seq == count:
                                self.add_sample(echoed, phone_ns, received)
                                break
                except OSError:
                    pass  # lost ping or the phone is unreachable; keep trying
                self._stop.wait(0.01 if count < 20 else 0.2)


def phase_shift_ns(capture_times_s: list[float], period_s: float, tolerance_s: float) -> int:
    """Extra frame duration that moves exposures onto multiples of period_s, or 0 when already within tolerance."""
    if not capture_times_s or period_s <= 0.0:
        return 0
    angles = np.asarray(capture_times_s, dtype=np.float64) % period_s * (2.0 * math.pi / period_s)
    late_s = math.atan2(float(np.sin(angles).mean()), float(np.cos(angles).mean())) * period_s / (2.0 * math.pi)
    if abs(late_s) <= tolerance_s:
        return 0
    return int(round((-late_s % period_s) * 1e9))  # a frame can only be delayed, never advanced


class TwinCamCapture:
    """cv2.VideoCapture-like reader; last_frame_ts is the mid-exposure time in time.perf_counter() seconds."""

    def __init__(self, url: str, connect_timeout_s: float = 8.0) -> None:
        self.host, self.port, self.config = parse_twincam_url(url)
        self._connect_timeout_s = connect_timeout_s
        self._sync_period_s = float(self.config["sync_period_us"]) * 1e-6
        self._sock: socket.socket | None = None
        self._decoder: Any = None
        self._released = False
        self.hello: dict[str, Any] = {}
        self.last_frame_ts: float | None = None
        self.last_encode_ms = math.nan  # exposure -> encoded on the phone
        self.last_latency_ms = math.nan  # exposure -> decoded on the PC
        self.frames_lost = 0
        self._last_seq: int | None = None
        self._recent_ts: deque[float] = deque(maxlen=15)
        self._settle_frames = 0
        self.phase_shifts = 0
        self.exposure_ms = math.nan
        self.rolling_shutter_ms = math.nan
        self.clock = ClockSync(self.host, self.port)
        self.clock.start()
        try:
            self._connect()
        except BaseException:
            self.clock.close()
            raise
        deadline = time.perf_counter() + 1.0
        while not self.clock.ready and time.perf_counter() < deadline:
            time.sleep(0.01)

    def _connect(self) -> None:
        import av  # optional dependency, only needed for TwinCam sources

        self._disconnect()
        sock = socket.create_connection((self.host, self.port), timeout=self._connect_timeout_s)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.sendall((json.dumps(self.config) + "\n").encode("utf-8"))
            line = bytearray()
            while not line.endswith(b"\n"):
                chunk = sock.recv(1)
                if not chunk or len(line) > 4096:
                    raise ConnectionError(f"TwinCam at {self.host}:{self.port} closed the connection")
                line += chunk
            self.hello = json.loads(line)
            if "error" in self.hello:
                raise RuntimeError(f"TwinCam at {self.host}:{self.port}: {self.hello['error']}")
        except BaseException:
            sock.close()
            raise
        sock.settimeout(2.0)
        self._sock = sock
        self._decoder = av.CodecContext.create("h264", "r")
        self._decoder.thread_count = 1  # frame threading would add a delay of several frames
        self._decoder.flags |= av.codec.context.Flags.low_delay
        self._last_seq = None
        self._recent_ts.clear()

    def _disconnect(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def _receive(self, size: int) -> bytearray:
        assert self._sock is not None
        data = bytearray(size)
        view = memoryview(data)
        got = 0
        while got < size:
            n = self._sock.recv_into(view[got:])
            if n == 0:
                raise ConnectionError("TwinCam closed the stream")
            got += n
        return data

    def send_command(self, cmd: str, **values: int | float) -> None:
        if self._sock is not None:
            self._sock.sendall((json.dumps({"cmd": cmd, **values}) + "\n").encode("utf-8"))

    def isOpened(self) -> bool:  # noqa: N802 - mirrors cv2.VideoCapture
        return not self._released and self._sock is not None

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FPS:
            return float(self.config["fps"])
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.config["width"])
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.config["height"])
        return 0.0

    def set(self, _prop: int, _value: float) -> bool:
        return False

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Block until the next frame; on a broken connection reconnect and return (False, None)."""
        if self._released:
            return False, None
        try:
            if self._sock is None:
                self._connect()
            while True:
                frame = self._read_packet()
                if frame is not None:
                    return True, frame
        except (OSError, RuntimeError, ValueError):
            self._disconnect()
            if not self._released:
                time.sleep(0.3)
            return False, None

    def _read_packet(self) -> np.ndarray | None:
        import av

        (
            magic, _key, _, _, seq, size, capture_ns, sent_ns, exposure_us, skew_us,
        ) = _HEADER.unpack(self._receive(_HEADER.size))
        if magic != _FRAME_MAGIC or not 0 < size <= _MAX_FRAME_BYTES:
            raise ConnectionError("TwinCam stream is out of step")
        payload = self._receive(size)
        if self._last_seq is not None:
            self.frames_lost += max(0, seq - self._last_seq - 1)
        self._last_seq = seq
        try:
            frames = self._decoder.decode(av.Packet(bytes(payload)))
        except av.error.InvalidDataError:
            self.send_command("key")
            return None
        if not frames or exposure_us * 1e-6 >= 1.0 / float(self.config["fps"]):
            return None  # an over-exposed frame only exists to shift the camera phase
        image = frames[-1].to_ndarray(format="bgr24")
        now = time.perf_counter()
        ts = self.clock.to_pc_seconds(capture_ns)
        # Before the first ping (or if UDP is blocked) fall back to arrival time, like an ordinary network camera.
        self.last_frame_ts = now if ts is None else min(ts, now)
        self.last_latency_ms = math.nan if ts is None else (now - ts) * 1000.0
        self.last_encode_ms = (sent_ns - capture_ns) * 1e-6
        self.exposure_ms = exposure_us * 1e-3
        self.rolling_shutter_ms = skew_us * 1e-3
        if ts is not None and self._sync_period_s > 0.0:
            self._steer_phase(ts)
        return image

    def _steer_phase(self, ts: float) -> None:
        if self._settle_frames > 0:  # frames already in the camera pipeline still have the old phase
            self._settle_frames -= 1
            return
        self._recent_ts.append(ts)
        if len(self._recent_ts) < self._recent_ts.maxlen or not self.clock.ready:
            return
        shift = phase_shift_ns(list(self._recent_ts), self._sync_period_s, tolerance_s=0.0015)
        self._recent_ts.clear()
        if shift:
            self.send_command("shift", ns=shift, period_ns=int(self._sync_period_s * 1e9))
            self.phase_shifts += 1
            self._settle_frames = 15

    def release(self) -> None:
        self._released = True
        self.clock.close()
        self._disconnect()


__all__ = [
    "ClockSync",
    "DEFAULT_CONFIG",
    "TwinCamCapture",
    "is_twincam_url",
    "parse_twincam_url",
    "phase_shift_ns",
]
