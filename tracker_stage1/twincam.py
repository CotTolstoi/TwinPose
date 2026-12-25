"""PC client for the TwinCam Android app: H.264 over TCP with capture times expressed in the PC clock.

Source formats:
    twincam://HOST[:PORT][?exposure_ns=10000000&iso=3200&focus_distance=0.3&...]   Wi-Fi
    twincam://usb[/SERIAL][?...]                                                   USB cable, needs USB debugging
All options are the keys of DEFAULT_CONFIG; twincam_control.py builds such a URL from sliders and a live picture.

Unlike an MJPEG stream, every frame carries the moment it was exposed. The phone clock is mapped to
time.perf_counter() with pings (UDP, or TCP over USB), so stereo pairing does not depend on network delay. With sync_period_us set to
the same value for two phones, both are steered onto one time grid and expose at (almost) the same moment; this only
works when both sensors can run at that frame period.

fps above 30 uses the fastest mode the phone offers for that size; the phone answers with an error if it has none.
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
from urllib.parse import parse_qsl, urlencode, urlsplit

import cv2
import numpy as np

from . import twincam_usb

TWINCAM_SCHEME = "twincam"
DEFAULT_PORT = 8090
USB_HOST = "usb"
DEFAULT_CONFIG: dict[str, int | float | str] = {
    "width": 1280,
    "height": 720,
    "fps": 30,
    "bitrate": 8_000_000,
    "exposure_ns": 10_000_000,
    "iso": 3200,
    "focus_distance": 0.30,
    "sync_period_us": 0,
    "camera_id": "0",
    "zoom": 1.0,
    "pan_x": 0.0,
    "pan_y": 0.0,
    # The remaining values are Android's CONTROL_AWB_MODE, NOISE_REDUCTION_MODE and EDGE_MODE numbers.
    "white_balance": 1,
    "white_balance_lock": 0,
    "noise_reduction": 1,
    "sharpening": 1,
    "torch": 0,
}

_FRAME_MAGIC = 0x31435054
_PING_MAGIC = 0x47505054
# magic, key, reserved, reserved, seq, size, mid-exposure ns, sent ns, exposure us, rolling shutter us
_HEADER = struct.Struct("<IBBHIIqqII")
_MAX_FRAME_BYTES = 8 * 1024 * 1024


def default_bitrate(fps: int) -> int:
    return int(DEFAULT_CONFIG["bitrate"]) * (2 if fps > 30 else 1)


def is_twincam_url(source: object) -> bool:
    return isinstance(source, str) and source.lower().startswith(f"{TWINCAM_SCHEME}://")


def parse_twincam_url(url: str) -> tuple[str, int, dict[str, int | float | str]]:
    """Split a twincam:// URL into host, port and the camera settings sent to the phone."""
    parts = urlsplit(url)
    if parts.scheme.lower() != TWINCAM_SCHEME or not parts.hostname:
        raise ValueError(f"Invalid TwinCam source {url!r}; expected twincam://HOST[:PORT]")
    config = dict(DEFAULT_CONFIG)
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        if key not in config:
            raise ValueError(f"Unknown TwinCam option {key!r}; expected one of {sorted(config)}")
        config[key] = type(config[key])(value)
    if config["fps"] <= 0:
        raise ValueError("TwinCam option 'fps' must be positive")
    if config["fps"] > 30:
        if config["sync_period_us"]:
            raise ValueError("TwinCam option 'sync_period_us' only works up to 30 FPS")
        if "bitrate" not in dict(parse_qsl(parts.query)):
            config["bitrate"] = default_bitrate(int(config["fps"]))
    return parts.hostname, parts.port or DEFAULT_PORT, config


def build_twincam_url(address: str, config: dict[str, Any]) -> str:
    """URL for an address such as "192.168.1.5:8090" or "usb/SERIAL"; only settings that differ from the defaults."""
    options = {k: v for k, v in config.items() if k in DEFAULT_CONFIG and v != DEFAULT_CONFIG[k]}
    if int(config.get("fps", 30)) > 30 and "bitrate" in config:
        options["bitrate"] = config["bitrate"]  # its default depends on the frame rate
    return f"{TWINCAM_SCHEME}://{address}" + (f"?{urlencode(options)}" if options else "")


def usb_serial(url: str) -> str | None:
    """Serial number of a USB source, "" for "the only phone connected", None for a network source."""
    parts = urlsplit(url)
    return parts.path.strip("/") if parts.hostname == USB_HOST else None


class Endpoint:
    """Where a source can be reached right now. A USB tunnel is made on demand and survives replugging the phone."""

    def __init__(self, url: str) -> None:
        self.host, self.port, _ = parse_twincam_url(url)
        self.serial = usb_serial(url)

    @property
    def is_usb(self) -> bool:
        return self.serial is not None

    def address(self) -> tuple[str, int]:
        if self.serial is None:
            return self.host, self.port
        self.serial = twincam_usb.select_device(self.serial)
        return "127.0.0.1", twincam_usb.forward(self.serial, self.port)

    def open(self, timeout_s: float, request: dict[str, Any]) -> tuple[socket.socket, dict[str, Any]]:
        """Connect, send the first line and return the socket with the phone's JSON answer."""
        try:
            return self._open(timeout_s, request)
        except ConnectionError:
            if not self.is_usb:
                raise
        # The tunnel accepts connections even when the app is not running.
        twincam_usb.start_app(str(self.serial))
        deadline = time.perf_counter() + 6.0
        while True:
            time.sleep(0.4)
            try:
                return self._open(timeout_s, request)
            except ConnectionError:
                if time.perf_counter() > deadline:
                    raise

    def _open(self, timeout_s: float, request: dict[str, Any]) -> tuple[socket.socket, dict[str, Any]]:
        sock = socket.create_connection(self.address(), timeout=timeout_s)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.sendall((json.dumps(request) + "\n").encode("utf-8"))
            return sock, read_json_line(sock)
        except BaseException:
            sock.close()
            raise


def read_json_line(sock: socket.socket) -> dict[str, Any]:
    line = bytearray()
    while not line.endswith(b"\n"):
        chunk = sock.recv(1)  # what follows may be binary data for another reader
        if not chunk or len(line) > 65536:
            raise ConnectionError("TwinCam closed the connection")
        line += chunk
    answer = json.loads(line)
    if "error" in answer:
        raise RuntimeError(f"TwinCam: {answer['error']}")
    return answer


class TwinCamControl:
    """Second connection that changes settings and reads the phone's status, also while the tracker is streaming."""

    def __init__(self, url: str, timeout_s: float = 4.0, camera_id: str = "0") -> None:
        self._sock, self.status = Endpoint(url).open(
            timeout_s, {"role": "control", "describe": 1, "camera_id": camera_id}
        )
        if self.status.get("role") != "control":  # version 1 takes this connection for a video stream
            self.close()
            raise RuntimeError("TwinCam on this phone is too old; install it again with android/twincam/build.ps1")

    def request(self, **values: Any) -> dict[str, Any]:
        self._sock.sendall((json.dumps(values) + "\n").encode("utf-8"))
        self.status = read_json_line(self._sock)
        return self.status

    def close(self) -> None:
        self._sock.close()


def frame_to_bgr(frame: Any) -> np.ndarray:
    """Convert a decoded av.VideoFrame to an OpenCV image."""
    return frame.to_ndarray(format="bgr24")


class ClockSync:
    """Maps the phone's monotonic clock to time.perf_counter() using the lowest-latency recent ping."""

    def __init__(self, endpoint: Endpoint, window_s: float = 10.0) -> None:
        self._endpoint = endpoint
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
        if self._endpoint.is_usb:
            while not self._stop.is_set():
                try:
                    with socket.create_connection(self._endpoint.address(), timeout=2.0) as sock:
                        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        sock.sendall(b'{"role": "clock"}\n')
                        self._ping(sock, None)
                except (OSError, twincam_usb.UsbError):
                    self._stop.wait(0.5)  # the app is starting or the cable is unplugged
            return
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(0.15)
            self._ping(sock, self._endpoint.address())

    def _ping(self, sock: socket.socket, udp_address: tuple[str, int] | None) -> None:
        count = 0
        while not self._stop.is_set():
            count += 1
            sent = time.perf_counter_ns()
            ping = struct.pack("<IIq", _PING_MAGIC, count, sent)
            try:
                if udp_address is None:
                    sock.sendall(ping)
                else:
                    sock.sendto(ping, udp_address)
                while True:
                    data = b""
                    while len(data) < 24:
                        chunk = sock.recv(24 - len(data) if udp_address is None else 64)
                        if not chunk:
                            raise ConnectionError("TwinCam closed the clock connection")
                        data += chunk
                        if udp_address is not None:
                            break
                    received = time.perf_counter_ns()
                    if len(data) == 24:
                        magic, seq, echoed, phone_ns = struct.unpack("<IIqq", data)
                        if magic == _PING_MAGIC and seq == count:
                            self.add_sample(echoed, phone_ns, received)
                            break
            except OSError:
                if udp_address is None:
                    raise
                # A lost ping, or the phone is unreachable; keep trying.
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

    def __init__(self, url: str, connect_timeout_s: float = 8.0, reconnect: bool = True) -> None:
        self.host, self.port, self.config = parse_twincam_url(url)
        self._endpoint = Endpoint(url)
        self._reconnect = reconnect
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
        self.clock = ClockSync(self._endpoint)
        self._connect()
        self.clock.start()
        deadline = time.perf_counter() + 1.0
        while not self.clock.ready and time.perf_counter() < deadline:
            time.sleep(0.01)

    def _connect(self) -> None:
        import av  # optional dependency, only needed for TwinCam sources

        self._disconnect()
        sock, self.hello = self._endpoint.open(self._connect_timeout_s, self.config)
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

    def send_command(self, cmd: str, **values: int | float | str) -> None:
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
        frame = self.read_frame()
        return (False, None) if frame is None else (True, frame_to_bgr(frame))

    def read_frame(self) -> Any | None:
        """Like read(), but return the decoded av.VideoFrame, or None instead of (False, None)."""
        if self._released:
            return None
        try:
            if self._sock is None:
                if not self._reconnect:
                    return None
                self._connect()
            while True:
                frame = self._read_packet()
                if frame is not None:
                    return frame
        except (OSError, RuntimeError, ValueError):
            self._disconnect()
            if not self._released and self._reconnect:
                time.sleep(0.3)
            return None

    def _read_packet(self) -> Any | None:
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
        now = time.perf_counter()
        # Rows are read out one after another. Use the middle row's time: the readout takes 7 ms on one phone and
        # 31 ms on another, so first-row times of two cameras would not describe the same moment.
        capture_ns += skew_us * 500
        ts = self.clock.to_pc_seconds(capture_ns)
        # Before the first ping (or if UDP is blocked) fall back to arrival time, like an ordinary network camera.
        self.last_frame_ts = now if ts is None else min(ts, now)
        self.last_latency_ms = math.nan if ts is None else (now - ts) * 1000.0
        self.last_encode_ms = (sent_ns - capture_ns) * 1e-6
        self.exposure_ms = exposure_us * 1e-3
        self.rolling_shutter_ms = skew_us * 1e-3
        if ts is not None and self._sync_period_s > 0.0:
            self._steer_phase(ts)
        return frames[-1]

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
    "TwinCamControl",
    "build_twincam_url",
    "default_bitrate",
    "frame_to_bgr",
    "is_twincam_url",
    "parse_twincam_url",
    "phase_shift_ns",
]
