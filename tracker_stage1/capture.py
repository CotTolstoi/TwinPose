"""Threaded OpenCV DirectShow/FFmpeg capture and timestamp ring-buffer synchronization."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

from .calibration import CameraCalibration, is_stream_url, parse_camera_source
from .twincam import TwinCamCapture, frame_to_bgr, is_twincam_url


class TimestampedFrame:
    """Single captured frame with monotonic timestamp and sequence ID.

    A TwinCam frame arrives as decoded YUV and becomes BGR on first use: a 120 FPS camera delivers far more frames
    than are ever looked at.
    """

    __slots__ = ("frame_id", "ts", "_image")

    def __init__(self, frame_id: int, ts: float, image: Any) -> None:
        self.frame_id = frame_id
        self.ts = ts
        self._image = image

    @property
    def image(self) -> np.ndarray:
        if not isinstance(self._image, np.ndarray):
            self._image = frame_to_bgr(self._image)
        return self._image


@dataclass(slots=True)
class SyncedPair:
    """Synchronized frame pair with signed sync offset and lookup duration."""

    frame_a: TimestampedFrame
    frame_b: TimestampedFrame
    sync_err_ms: float
    sync_lookup_ms: float


class SyncBuffer:
    """Bounded Camera A ring buffer that pairs Camera B frames with delay compensation."""

    def __init__(self, maxlen: int = 45) -> None:
        self._buf_a: deque[TimestampedFrame] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._last_b_frame_id: int = -1

    def push_a(self, frame: TimestampedFrame) -> None:
        """Append a Camera A frame to the bounded ring buffer."""
        with self._lock:
            self._buf_a.append(frame)

    def snapshot_a(self) -> list[TimestampedFrame]:
        """Return a shallow list snapshot of buffered Camera A frames."""
        with self._lock:
            return list(self._buf_a)

    def match(
        self,
        frame_b: TimestampedFrame | None,
        delay_ms: float = 79.0,
        max_sync_err_ms: float = 40.0,
    ) -> SyncedPair | None:
        """Pair a fresh Camera B frame with the closest Camera A frame near t_b - delay."""
        t0 = time.perf_counter()
        if frame_b is None or frame_b.frame_id == self._last_b_frame_id:
            return None
        self._last_b_frame_id = frame_b.frame_id

        with self._lock:
            if not self._buf_a:
                return None
            target_ts = frame_b.ts - (delay_ms * 0.001)
            best_a: TimestampedFrame | None = None
            best_abs_diff = float("inf")
            best_signed_diff = 0.0
            # Iterate newest-to-oldest so recent matches are checked first.
            for cand in reversed(self._buf_a):
                signed_diff = cand.ts - target_ts
                abs_diff = abs(signed_diff)
                if abs_diff < best_abs_diff:
                    best_abs_diff = abs_diff
                    best_signed_diff = signed_diff
                    best_a = cand
                elif cand.ts < target_ts and abs_diff > best_abs_diff:
                    break

        lookup_ms = (time.perf_counter() - t0) * 1000.0
        if best_a is None or (best_abs_diff * 1000.0) > max_sync_err_ms:
            return None

        return SyncedPair(
            frame_a=best_a,
            frame_b=frame_b,
            sync_err_ms=best_signed_diff * 1000.0,
            sync_lookup_ms=lookup_ms,
        )


def _read_frame(cap: cv2.VideoCapture | TwinCamCapture) -> tuple[bool, Any]:
    """Like cap.read(), but a TwinCam frame stays unconverted for TimestampedFrame."""
    if isinstance(cap, TwinCamCapture):
        frame = cap.read_frame()
        return frame is not None, frame
    return cap.read()


def _frame_timestamp(cap: object) -> float:
    """Capture time in the perf_counter clock: exact for TwinCam, arrival time for every other camera."""
    if isinstance(cap, TwinCamCapture) and cap.last_frame_ts is not None:
        return cap.last_frame_ts
    return time.perf_counter()


def _open_twincam(url: str, label: str) -> TwinCamCapture:
    try:
        return TwinCamCapture(url)
    except (OSError, RuntimeError, ValueError) as exc:
        # The phone's own errors and those of adb already say what to do.
        hint = " Open TwinCam on that phone and check its address." if isinstance(exc, OSError) else ""
        raise RuntimeError(f"Failed to open TwinCam '{label}' ({url}): {exc}.{hint}") from exc


def _open_capture_device(
    source: int | str,
    width: int | None,
    height: int | None,
    target_fps: int,
    label: str,
    startup_timeout_s: float = 5.0,
) -> tuple[cv2.VideoCapture | TwinCamCapture, np.ndarray, float]:
    """Open either a network stream via FFmpeg or a local UVC index via DirectShow."""
    parsed = parse_camera_source(source)
    has_expected_size = (
        width is not None and height is not None and int(width) > 0 and int(height) > 0
    )

    if is_stream_url(parsed):
        if is_twincam_url(parsed):
            cap = _open_twincam(str(parsed), label)
        else:
            cap = cv2.VideoCapture(str(parsed), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise RuntimeError(
                f"Failed to open stream '{label}' ({parsed}) via FFmpeg. "
                f"Ensure the stream is running and reachable."
            )
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ok = False
        first_frame: np.ndarray | None = None
        deadline = time.perf_counter() + startup_timeout_s
        while time.perf_counter() < deadline:
            ok, first_frame = cap.read()
            if ok and first_frame is not None:
                break
            time.sleep(0.01)

        if not ok or first_frame is None:
            cap.release()
            raise RuntimeError(
                f"Stream '{label}' ({parsed}) opened but returned no frames "
                f"within {startup_timeout_s:.1f}s."
            )

        actual_h, actual_w = first_frame.shape[:2]
        if has_expected_size and (actual_w != int(width) or actual_h != int(height)):
            cap.release()
            raise RuntimeError(
                f"Decoded frame resolution mismatch on stream '{label}' ({parsed}): "
                f"expected {int(width)}x{int(height)}, but received {actual_w}x{actual_h}."
            )

        reported_fps = float(cap.get(cv2.CAP_PROP_FPS))
        return cap, first_frame, reported_fps

    index = int(parsed)
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(
            f"Failed to open camera '{label}' (index={index}) via DirectShow."
        )

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if has_expected_size:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    if target_fps > 0:
        cap.set(cv2.CAP_PROP_FPS, target_fps)

    prop_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    prop_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_fps = float(cap.get(cv2.CAP_PROP_FPS))

    if has_expected_size and (prop_w != int(width) or prop_h != int(height)):
        cap.release()
        raise RuntimeError(
            f"Resolution mismatch on camera '{label}' (index={index}): "
            f"calibration.toml requires {int(width)}x{int(height)}, "
            f"but DirectShow reported {prop_w}x{prop_h}."
        )

    # Verify actual decoded frame dimensions before entering the hot loop.
    ok = False
    first_frame = None
    deadline = time.perf_counter() + startup_timeout_s
    while time.perf_counter() < deadline:
        ok, first_frame = cap.read()
        if ok and first_frame is not None:
            break
        time.sleep(0.01)

    if not ok or first_frame is None:
        cap.release()
        raise RuntimeError(
            f"Camera '{label}' (index={index}) opened but returned no frames "
            f"within {startup_timeout_s:.1f}s."
        )

    actual_h, actual_w = first_frame.shape[:2]
    if has_expected_size and (actual_w != int(width) or actual_h != int(height)):
        cap.release()
        raise RuntimeError(
            f"Decoded frame resolution mismatch on camera '{label}' (index={index}): "
            f"calibration.toml requires {int(width)}x{int(height)}, "
            f"but received {actual_w}x{actual_h}."
        )
    return cap, first_frame, reported_fps


class LatestFrameCapture:
    """Lightweight threaded capture that continuously drains frames to keep only the latest."""

    def __init__(
        self,
        source: int | str,
        width: int | None = None,
        height: int | None = None,
        target_fps: int = 30,
        label: str = "cam",
        startup_timeout_s: float = 5.0,
        on_frame: Callable[[TimestampedFrame], None] | None = None,
    ) -> None:
        self.source = parse_camera_source(source)
        self.label = label
        self._on_frame = on_frame
        self._cap, first_frame, self.reported_fps = _open_capture_device(
            self.source,
            width,
            height,
            target_fps,
            label,
            startup_timeout_s=startup_timeout_s,
        )
        self.actual_height, self.actual_width = first_frame.shape[:2]

        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._frame_seq = 1
        self._read_failures = 0
        self._latest = TimestampedFrame(
            frame_id=self._frame_seq,
            ts=_frame_timestamp(self._cap),
            image=first_frame,
        )
        if self._on_frame is not None:
            self._on_frame(self._latest)
        self._new_frame_event.set()

        self._thread = threading.Thread(
            target=self._reader_loop,
            name=f"latest-{label}",
            daemon=True,
        )
        self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = _read_frame(self._cap)
            ts = _frame_timestamp(self._cap)
            if not ok or frame is None:
                self._read_failures += 1
                time.sleep(0.002)
                continue
            with self._lock:
                self._frame_seq += 1
                item = TimestampedFrame(
                    frame_id=self._frame_seq,
                    ts=ts,
                    image=frame,
                )
                self._latest = item
            if self._on_frame is not None:
                self._on_frame(item)
            self._new_frame_event.set()

    def wait_latest(self, timeout_s: float = 0.05) -> TimestampedFrame | None:
        """Wait briefly for a new frame and return the latest captured frame."""
        if not self._new_frame_event.wait(timeout=timeout_s):
            return None
        self._new_frame_event.clear()
        with self._lock:
            return self._latest

    def get_latest(self) -> TimestampedFrame | None:
        """Return the latest captured frame without blocking."""
        with self._lock:
            return self._latest

    def read(self, timeout_s: float = 0.05) -> tuple[bool, np.ndarray | None]:
        """cv2.VideoCapture-like read returning the freshest frame within timeout."""
        item = self.wait_latest(timeout_s=timeout_s)
        if item is None:
            return False, None
        return True, item.image

    @property
    def read_failures(self) -> int:
        return self._read_failures

    def close(self) -> None:
        """Stop the background reader thread and release the capture device."""
        self._stop_event.set()
        self._new_frame_event.set()
        self._thread.join(timeout=1.5)
        self._cap.release()

    def release(self) -> None:
        """Alias for close() matching cv2.VideoCapture."""
        self.close()


class CameraStream:
    """Dedicated capture thread enforcing exact calibration resolution (DirectShow or FFmpeg)."""

    def __init__(
        self,
        calib: CameraCalibration,
        target_fps: int = 30,
        buffer_size: int = 45,
        on_frame_buffer: SyncBuffer | None = None,
        startup_timeout_s: float = 5.0,
        source: int | str | None = None,
    ) -> None:
        self.calib = calib
        self.target_fps = target_fps
        self._on_frame_buffer = on_frame_buffer
        self.source = parse_camera_source(source) if source is not None else calib.effective_source

        self._cap, first_frame, self.reported_fps = _open_capture_device(
            self.source,
            calib.width,
            calib.height,
            target_fps,
            calib.name,
            startup_timeout_s=startup_timeout_s,
        )
        self.actual_height, self.actual_width = first_frame.shape[:2]

        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._frames: deque[TimestampedFrame] = deque(maxlen=max(1, buffer_size))
        self._frame_seq = 1
        self._read_failures = 0

        initial_ts = _frame_timestamp(self._cap)
        initial_item = TimestampedFrame(frame_id=self._frame_seq, ts=initial_ts, image=first_frame)
        self._frames.append(initial_item)
        if self._on_frame_buffer is not None:
            self._on_frame_buffer.push_a(initial_item)
        self._new_frame_event.set()

        self._thread = threading.Thread(
            target=self._reader_loop,
            name=f"cam-{calib.name}",
            daemon=True,
        )
        self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = _read_frame(self._cap)
            ts = _frame_timestamp(self._cap)
            if not ok or frame is None:
                self._read_failures += 1
                time.sleep(0.002)
                continue

            with self._lock:
                self._frame_seq += 1
                item = TimestampedFrame(frame_id=self._frame_seq, ts=ts, image=frame)
                self._frames.append(item)
            if self._on_frame_buffer is not None:
                self._on_frame_buffer.push_a(item)
            self._new_frame_event.set()

    def wait_latest(self, timeout_s: float = 0.05) -> TimestampedFrame | None:
        """Wait briefly for a fresh frame and return the latest buffered item."""
        triggered = self._new_frame_event.wait(timeout=timeout_s)
        if not triggered:
            return None
        self._new_frame_event.clear()
        with self._lock:
            return self._frames[-1] if self._frames else None

    def get_latest(self) -> TimestampedFrame | None:
        """Return the latest captured frame without blocking."""
        with self._lock:
            return self._frames[-1] if self._frames else None

    @property
    def read_failures(self) -> int:
        return self._read_failures

    def close(self) -> None:
        """Stop the reader thread and release the DirectShow capture device."""
        self._stop_event.set()
        self._new_frame_event.set()
        self._thread.join(timeout=1.5)
        self._cap.release()
