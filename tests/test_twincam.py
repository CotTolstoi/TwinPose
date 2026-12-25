"""Tests for the TwinCam client against an in-process fake phone."""

from __future__ import annotations

import json
import math
import socket
import struct
import threading
import time
from fractions import Fraction

import numpy as np
import pytest

from tracker_stage1.calibration import parse_camera_source
from tracker_stage1.capture import LatestFrameCapture
from tracker_stage1.twincam import DEFAULT_PORT, ClockSync, parse_twincam_url, phase_shift_ns
from tracker_stage2.sync_engine import KeypointTimeAligner

PHONE_CLOCK_AHEAD_NS = 5_000_000_000_123


def test_url_parsing_and_validation() -> None:
    host, port, cfg = parse_twincam_url("twincam://192.168.1.7?iso=800&focus_distance=0.5")
    assert (host, port, cfg["iso"], cfg["focus_distance"]) == ("192.168.1.7", DEFAULT_PORT, 800, 0.5)
    assert parse_camera_source(" twincam://10.0.0.2:9000 ") == "twincam://10.0.0.2:9000"
    for bad in ("twincam://", "twincam://10.0.0.2?colour=1", "twincam://10.0.0.2?iso=abc"):
        with pytest.raises(ValueError):
            parse_camera_source(bad)


def test_clock_sync_prefers_the_fastest_ping() -> None:
    clock = ClockSync("127.0.0.1", 1)
    assert clock.to_pc_seconds(0) is None
    offset = 777_000_000
    clock.add_sample(1_000_000_000, 1_060_000_000 + offset, 1_080_000_000)  # slow and asymmetric
    clock.add_sample(1_100_000_000, 1_101_000_000 + offset, 1_102_000_000)  # 2 ms round trip
    assert clock.rtt_ms == pytest.approx(2.0)
    assert clock.to_pc_seconds(1_500_000_000 + offset) == pytest.approx(1.5)


@pytest.mark.parametrize(("late_ms", "expected_ms"), [(0.5, 0.0), (-0.5, 0.0), (5.0, 28.0), (-5.0, 5.0)])
def test_phase_shift_only_ever_delays(late_ms: float, expected_ms: float) -> None:
    period = 0.033
    times = [100 * period + i * period + late_ms * 1e-3 for i in range(15)]
    assert phase_shift_ns(times, period, tolerance_s=0.0015) * 1e-6 == pytest.approx(expected_ms, abs=0.01)


def test_keypoint_aligner_moves_joints_to_the_other_exposure_time() -> None:
    aligner = KeypointTimeAligner()
    scores = np.full(26, 0.9)
    scores[3] = 0.1
    velocity = np.tile([600.0, -300.0], (26, 1))
    at = lambda t: 400.0 + velocity * t  # noqa: E731
    np.testing.assert_allclose(aligner.align(at(0.0), scores, 0.0, 0.010), at(0.0))  # no history yet
    out = aligner.align(at(0.033), scores, 0.033, 0.045)
    np.testing.assert_allclose(out[15], at(0.045)[15])
    np.testing.assert_allclose(out[3], at(0.033)[3])  # low-confidence joints are not extrapolated
    np.testing.assert_allclose(aligner.align(at(0.033), scores, 0.033, 0.023)[15], at(0.023)[15])  # reused frame
    np.testing.assert_allclose(aligner.align(at(0.5), scores, 0.5, 0.51), at(0.5))  # gap too long


class _FakePhone:
    def __init__(self, frames: int = 40) -> None:
        self.tcp = socket.create_server(("127.0.0.1", 0))
        self.port = self.tcp.getsockname()[1]
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.bind(("127.0.0.1", self.port))
        self.frames = frames
        self.config: dict[str, object] = {}
        self.capture_times: list[float] = []
        threading.Thread(target=self._pings, daemon=True).start()
        threading.Thread(target=self._stream, daemon=True).start()

    def _pings(self) -> None:
        while True:
            try:
                data, addr = self.udp.recvfrom(64)
            except OSError:
                return
            self.udp.sendto(data + struct.pack("<q", time.perf_counter_ns() + PHONE_CLOCK_AHEAD_NS), addr)

    def _stream(self) -> None:
        import av

        conn, _ = self.tcp.accept()
        with conn:
            self.config = json.loads(conn.makefile("rb").readline())
            conn.sendall(b'{"model": "fake"}\n')
            enc = av.CodecContext.create("libx264", "w")
            enc.width, enc.height, enc.pix_fmt = 320, 240, "yuv420p"
            enc.framerate = 30
            enc.time_base = Fraction(1, 30)
            enc.options = {"preset": "ultrafast", "tune": "zerolatency"}
            for i in range(self.frames):
                image = np.full((240, 320, 3), 40 + 4 * i, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(image, format="bgr24").reformat(format="yuv420p")
                frame.pts = i
                captured = time.perf_counter() - 0.060
                self.capture_times.append(captured)
                payload = b"".join(bytes(p) for p in enc.encode(frame))
                stamp = int(captured * 1e9) + PHONE_CLOCK_AHEAD_NS
                exposure_us = 40_000 if i == 5 else 10_000  # frame 5 is a phase-shift frame
                header = struct.pack(
                    "<IBBHIIqqII", 0x31435054, i == 0, 0, 0, i, len(payload), stamp, stamp + 50_000_000, exposure_us, 0
                )
                try:
                    conn.sendall(header + payload)
                except OSError:
                    return
                time.sleep(0.02)
            time.sleep(1.0)

    def close(self) -> None:
        self.tcp.close()
        self.udp.close()


def test_stream_delivers_frames_with_capture_times_in_the_pc_clock() -> None:
    pytest.importorskip("av")
    phone = _FakePhone()
    got = []
    cap = LatestFrameCapture(
        f"twincam://127.0.0.1:{phone.port}?iso=500", width=320, height=240, label="fake", on_frame=got.append
    )
    try:
        deadline = time.perf_counter() + 5.0
        while len(got) < phone.frames - 1 and time.perf_counter() < deadline:
            time.sleep(0.02)
    finally:
        cap.close()
        phone.close()
    assert phone.config["iso"] == 500
    assert len(got) == phone.frames - 1  # every frame except the phase-shift one, with no decoder delay
    expected = [t for i, t in enumerate(phone.capture_times) if i != 5]
    np.testing.assert_allclose([f.ts for f in got], expected, atol=0.002)
    assert got[-1].image.mean() == pytest.approx(40 + 4 * (phone.frames - 1), abs=4)
    assert not math.isnan(cap._cap.last_latency_ms)
