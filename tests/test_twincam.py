"""Tests for the TwinCam client against an in-process fake phone."""

from __future__ import annotations

import json
import math
import socket
import struct
import threading
import time
from fractions import Fraction
from typing import Callable

import numpy as np
import pytest

from tracker_stage1.calibration import parse_camera_source
from tracker_stage1.capture import LatestFrameCapture, TimestampedFrame
from tracker_stage1 import capture, twincam_usb
from tracker_stage1.twincam import (
    DEFAULT_CONFIG,
    DEFAULT_PORT,
    ClockSync,
    Endpoint,
    TwinCamCapture,
    TwinCamControl,
    build_twincam_url,
    parse_twincam_url,
    phase_shift_ns,
    usb_serial,
)
from tracker_stage2.sync_engine import FreshASyncBuffer, KeypointTimeAligner

PHONE_CLOCK_AHEAD_NS = 5_000_000_000_123
READOUT_US = 8_000


def test_url_parsing_and_validation() -> None:
    host, port, cfg = parse_twincam_url("twincam://192.168.1.7?iso=800&focus_distance=0.5")
    assert (host, port, cfg["iso"], cfg["focus_distance"]) == ("192.168.1.7", DEFAULT_PORT, 800, 0.5)
    assert parse_camera_source(" twincam://10.0.0.2:9000 ") == "twincam://10.0.0.2:9000"
    for bad in ("twincam://", "twincam://10.0.0.2?colour=1", "twincam://10.0.0.2?iso=abc"):
        with pytest.raises(ValueError):
            parse_camera_source(bad)


def test_high_frame_rate_options() -> None:
    assert parse_twincam_url("twincam://10.0.0.2")[2]["bitrate"] == 8_000_000
    fast = parse_twincam_url("twincam://10.0.0.2?fps=120")[2]
    assert (fast["fps"], fast["bitrate"]) == (120, 16_000_000)
    assert parse_twincam_url("twincam://10.0.0.2?fps=120&bitrate=5000000")[2]["bitrate"] == 5_000_000
    for bad in ("fps=0", "fps=120&sync_period_us=33782"):
        with pytest.raises(ValueError):
            parse_twincam_url(f"twincam://10.0.0.2?{bad}")


def test_built_url_gives_the_same_settings_back() -> None:
    config = {**DEFAULT_CONFIG, "fps": 60, "bitrate": 8_000_000, "zoom": 1.5, "camera_id": "2", "torch": 1}
    url = build_twincam_url("usb/AbC123", config)
    assert usb_serial(url) == "AbC123"  # serial numbers are case-sensitive
    assert parse_twincam_url(url)[2] == config
    assert build_twincam_url("10.0.0.2", dict(DEFAULT_CONFIG)) == "twincam://10.0.0.2"
    assert usb_serial("twincam://usb?iso=400") == ""
    assert usb_serial("twincam://10.0.0.2") is None


def test_usb_device_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    listing = "List of devices attached\nAAA device product:x model:Note_8 device:y\n{}\n"
    monkeypatch.setattr(twincam_usb, "_adb", lambda *a: listing.format("BBB unauthorized usb:1"))
    assert twincam_usb.list_devices() == [("AAA", "device", "Note 8"), ("BBB", "unauthorized", "BBB")]
    assert twincam_usb.select_device() == "AAA"
    for serial in ("BBB", "CCC"):
        with pytest.raises(twincam_usb.UsbError):
            twincam_usb.select_device(serial)
    monkeypatch.setattr(twincam_usb, "_adb", lambda *a: listing.format("BBB device"))
    with pytest.raises(twincam_usb.UsbError, match="several"):
        twincam_usb.select_device()


def test_usb_tunnel_is_reused(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def adb(*args: str) -> str:
        calls.append(args)
        return "AAA tcp:5000 tcp:8090\nBBB tcp:5001 tcp:1\n" if "--list" in args else "6000\n"

    monkeypatch.setattr(twincam_usb, "_adb", adb)
    assert twincam_usb.forward("AAA", 8090) == 5000
    assert twincam_usb.forward("BBB", 8090) == 6000
    assert calls[-1] == ("-s", "BBB", "forward", "tcp:0", "tcp:8090")


def test_clock_sync_prefers_the_fastest_ping() -> None:
    clock = ClockSync(Endpoint("twincam://127.0.0.1:1"))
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


_PIXEL = np.zeros((1, 1, 3), dtype=np.uint8)


def _simulate_pairs(
    exact: bool, fps_a: int, fps_b: int, phase_ms: float, busy_ms: float = 0.0, lost_b: tuple[int, ...] = ()
) -> list[tuple[float, float, float]]:
    """Feed two cameras in capture order; return (time the pair left, A capture time, B capture time) in ms."""
    buf = FreshASyncBuffer(max_backlog_age_s=0.25, exact_timestamps=exact)
    events = [(1000.0 + i * 1000.0 / fps_a, "a", i) for i in range(fps_a)]
    events += [(1000.0 + phase_ms + i * 1000.0 / fps_b, "b", i) for i in range(fps_b) if i not in lost_b]
    pairs, free_at = [], 0.0
    for now, camera, i in sorted(events):
        frame = TimestampedFrame(i, now * 1e-3, _PIXEL)
        buf.push_a(frame) if camera == "a" else buf.push_b(frame)
        if now >= free_at and (pair := buf.try_pop_pair(delay_ms=0.0)) is not None:
            pairs.append((now, pair.frame_a.ts * 1e3, pair.frame_b.ts * 1e3))
            free_at = now + busy_ms
    return pairs


def test_exact_pairs_leave_early_but_stay_the_same_pairs() -> None:
    for phase_ms in (-14.0, -1.0, 1.0, 14.0):
        early = _simulate_pairs(True, 30, 30, phase_ms, lost_b=(12,))
        late = _simulate_pairs(False, 30, 30, phase_ms, lost_b=(12,))
        steady = slice(3, 11)  # the frame interval has to be seen once, and a lost frame changes the wait
        assert [p[1:] for p in early[steady]] == [p[1:] for p in late[steady]]
        wait = [left - a for left, a, _ in early[steady]]
        np.testing.assert_allclose(wait, max(0.0, phase_ms), atol=1e-6)
        assert max(abs(a - b) for _, a, b in early if b < 1350.0 or b > 1450.0) < 17.0
    waited = [left - a for left, a, _ in _simulate_pairs(False, 30, 30, -1.0)]
    np.testing.assert_allclose(waited, 1000.0 / 30 - 1.0, atol=1e-6)


def test_busy_consumer_gets_the_newest_exact_pair() -> None:
    age = lambda pairs: max(left - a for left, a, _ in pairs[-20:])  # noqa: E731
    assert age(_simulate_pairs(False, 120, 120, 2.0, busy_ms=20.0)) > 200.0
    assert age(_simulate_pairs(True, 120, 120, 2.0, busy_ms=20.0)) < 9.0
    assert age(_simulate_pairs(True, 120, 30, 2.0, busy_ms=20.0)) < 25.0


def _bind_phone_port() -> tuple[socket.socket, socket.socket, int]:
    while True:  # Windows reserves some UDP ports, so the number has to be free for both protocols
        tcp = socket.create_server(("127.0.0.1", 0))
        port = tcp.getsockname()[1]
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            udp.bind(("127.0.0.1", port))
            return tcp, udp, port
        except OSError:
            tcp.close()
            udp.close()


class _FakePhone:
    def __init__(self, frames: int = 40) -> None:
        self.tcp, self.udp, self.port = _bind_phone_port()
        self.frames = frames
        self.config: dict[str, object] = {}
        self.capture_times: list[float] = []
        self.commands: list[dict[str, object]] = []
        threading.Thread(target=self._pings, daemon=True).start()
        threading.Thread(target=self._stream, daemon=True).start()

    def _pings(self) -> None:
        while True:
            try:
                data, addr = self.udp.recvfrom(64)
            except OSError:
                return
            self.udp.sendto(data + struct.pack("<q", time.perf_counter_ns() + PHONE_CLOCK_AHEAD_NS), addr)

    @staticmethod
    def _line(conn: socket.socket) -> bytes:
        line = b""
        while not line.endswith(b"\n"):
            chunk = conn.recv(1)
            if not chunk:
                raise ConnectionError
            line += chunk
        return line

    def _accept_more(self) -> None:
        while True:
            try:
                conn, _ = self.tcp.accept()
                request = json.loads(self._line(conn))
            except OSError:
                return
            threading.Thread(target=getattr(self, f"_{request['role']}"), args=(conn, request), daemon=True).start()

    def _clock(self, conn: socket.socket, _request: dict) -> None:
        with conn:
            while len(data := conn.recv(16)) == 16:
                conn.sendall(data + struct.pack("<q", time.perf_counter_ns() + PHONE_CLOCK_AHEAD_NS))

    def _control(self, conn: socket.socket, request: dict) -> None:
        with conn:
            while True:
                self.commands.append(request)
                conn.sendall(b'{"role": "control", "streaming": true}\n')
                try:
                    request = json.loads(self._line(conn))
                except ConnectionError:
                    return

    def _stream(self) -> None:
        import av

        while True:
            try:
                conn, _ = self.tcp.accept()
            except OSError:
                return
            request = json.loads(self._line(conn))
            role = request.get("role", "stream")
            if role == "stream":
                break
            threading.Thread(target=getattr(self, f"_{role}"), args=(conn, request), daemon=True).start()
        with conn:
            self.config = request
            threading.Thread(target=self._accept_more, daemon=True).start()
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
                    "<IBBHIIqqII", 0x31435054, i == 0, 0, 0, i, len(payload), stamp, stamp + 50_000_000, exposure_us, READOUT_US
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
    middle_row_s = READOUT_US * 0.5e-6
    expected = [t + middle_row_s for i, t in enumerate(phone.capture_times) if i != 5]
    np.testing.assert_allclose([f.ts for f in got], expected, atol=0.002)
    # Converted only now, long after the decoder moved on: every frame must still hold its own picture.
    brightness = [40 + 4 * i for i in range(phone.frames) if i != 5]
    np.testing.assert_allclose([f.image.mean() for f in got], brightness, atol=4)
    assert got[0].image is got[0].image
    assert not math.isnan(cap._cap.last_latency_ms)


def test_usb_source_uses_the_tunnel_for_video_and_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("av")
    phone = _FakePhone()
    phone.udp.close()  # adb cannot carry UDP
    monkeypatch.setattr(twincam_usb, "select_device", lambda serial: serial or "AAA")
    monkeypatch.setattr(twincam_usb, "forward", lambda serial, port: phone.port)
    cap = TwinCamCapture("twincam://usb/AAA", reconnect=False)
    try:
        times = []
        while len(times) < 20:
            ok, _ = cap.read()
            assert ok
            times.append(cap.last_frame_ts)
    finally:
        cap.release()
        phone.close()
    middle_row_s = READOUT_US * 0.5e-6
    expected = [t + middle_row_s for i, t in enumerate(phone.capture_times) if i != 5][:20]
    np.testing.assert_allclose(times[-10:], expected[-10:], atol=0.002)


def test_control_connection_changes_settings_during_a_stream() -> None:
    phone = _FakePhone()
    control = TwinCamControl(f"twincam://127.0.0.1:{phone.port}")
    try:
        assert control.status["streaming"]
        control.request(cmd="set", iso=800)
    finally:
        control.close()
        phone.close()
    assert phone.commands[0]["describe"] == 1
    assert phone.commands[1] == {"cmd": "set", "iso": 800}


class _AppPhone:
    """Follows StreamServer.java: any number of connections, and a new stream replaces the old one."""

    def __init__(self, udp: bool = True, exposure_us: int = 10_000, latency_s: float = 0.0) -> None:
        av = pytest.importorskip("av")
        enc = av.CodecContext.create("libx264", "w")
        enc.width, enc.height, enc.pix_fmt = 320, 240, "yuv420p"
        enc.time_base = Fraction(1, 30)
        enc.options = {"preset": "ultrafast", "tune": "zerolatency"}
        image = av.VideoFrame.from_ndarray(np.zeros((240, 320, 3), dtype=np.uint8), format="bgr24")
        self._key_frame = b"".join(bytes(p) for p in enc.encode(image.reformat(format="yuv420p")))
        self.tcp, self._udp, self.port = _bind_phone_port()
        self.url = f"twincam://127.0.0.1:{self.port}"
        self.udp_answers = udp
        self.protocol = 2
        self.exposure_us = exposure_us
        self.latency_s = latency_s
        self.hello_delay_s = 0.0
        self.requests: list[dict] = []
        self.owner: socket.socket | None = None
        self.settings: dict | None = None
        self._lock = threading.Lock()
        self._camera = threading.Lock()
        threading.Thread(target=self._pings, daemon=True).start()
        threading.Thread(target=self._accept, daemon=True).start()

    def __enter__(self) -> _AppPhone:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.tcp.close()
        self._udp.close()
        self.break_stream()

    def streams(self) -> int:
        return sum("role" not in r for r in self.requests)

    def break_stream(self) -> None:
        if self.owner is not None:
            self._shut(self.owner)

    @staticmethod
    def _shut(conn: socket.socket) -> None:
        try:
            conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def _pings(self) -> None:
        while True:
            try:
                data, addr = self._udp.recvfrom(64)
                if self.udp_answers:
                    self._udp.sendto(data + struct.pack("<q", time.perf_counter_ns() + PHONE_CLOCK_AHEAD_NS), addr)
            except ConnectionResetError:  # Windows: an earlier reader closed its socket
                continue
            except OSError:
                return

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self.tcp.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        try:
            with conn, conn.makefile("rb") as lines:
                request = json.loads(lines.readline())
                self.requests.append(request)
                role = request.get("role", "stream")
                if role == "clock":
                    while len(data := lines.read(16)) == 16:
                        conn.sendall(data + struct.pack("<q", time.perf_counter_ns() + PHONE_CLOCK_AHEAD_NS))
                elif role == "control":
                    status = {"role": "control", "streaming": self.owner is not None}
                    if self.settings is not None:
                        status |= {"client": "10.0.0.9", "settings": self.settings}
                    conn.sendall((json.dumps(status) + "\n").encode())
                    lines.readline()
                else:
                    self._video(conn, request)
        except OSError:
            pass

    def _video(self, conn: socket.socket, request: dict) -> None:
        with self._lock:
            self.break_stream()
            self.owner = conn
        with self._camera:
            try:
                time.sleep(self.hello_delay_s)
                conn.sendall((json.dumps({"model": "fake", "protocol": self.protocol}) + "\n").encode())
                self.settings = request
                seq = 0
                while True:
                    stamp = int((time.perf_counter() - self.latency_s) * 1e9) + PHONE_CLOCK_AHEAD_NS
                    header = struct.pack(
                        "<IBBHIIqqII", 0x31435054, 1, 0, 0, seq, len(self._key_frame), stamp, stamp, self.exposure_us, 0
                    )
                    conn.sendall(header + self._key_frame)
                    seq += 1
                    time.sleep(0.01)
            finally:
                self.settings = None
                with self._lock:
                    if self.owner is conn:
                        self.owner = None


def _wait_until(condition: Callable[[], bool], timeout_s: float = 5.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while not condition():
        if time.perf_counter() > deadline:
            return False
        time.sleep(0.01)
    return True


def _next_frame(cap: LatestFrameCapture, timeout_s: float = 5.0) -> bool:
    seen = cap.get_latest().frame_id
    return _wait_until(lambda: cap.get_latest().frame_id > seen + 5, timeout_s)


def test_second_program_does_not_fight_for_the_phone(capfd: pytest.CaptureFixture[str]) -> None:
    with _AppPhone() as phone:
        first = LatestFrameCapture(phone.url, label="first")
        second = LatestFrameCapture(phone.url, label="second")  # the first connect may take the phone over
        try:
            time.sleep(2.0)
            assert phone.streams() == 2
            assert _next_frame(second)
            assert second.read_failures == 0
            assert "another program (10.0.0.9)" in capfd.readouterr().err
            second.close()
            assert _next_frame(first)  # the phone is free again
            assert "free again" in capfd.readouterr().err
        finally:
            first.close()
            second.close()


@pytest.mark.parametrize("delay_s", [0.0, 0.2, 0.4])
def test_waiting_program_leaves_the_phone_to_a_short_reconnect(
    delay_s: float, capfd: pytest.CaptureFixture[str]
) -> None:
    with _AppPhone() as phone:
        first = LatestFrameCapture(phone.url, label="first")
        second = LatestFrameCapture(phone.url, label="second")
        try:
            time.sleep(1.2 + delay_s)
            assert "waiting until it stops" in capfd.readouterr().err
            owner = phone.settings["client_id"]
            phone.break_stream()
            time.sleep(1.5)
            assert _next_frame(second)
            assert phone.settings["client_id"] == owner
        finally:
            first.close()
            second.close()


def test_dead_connection_of_the_same_reader_is_replaced_at_once() -> None:
    with _AppPhone() as phone:
        cap = LatestFrameCapture(phone.url)
        try:
            # Wi-Fi went away: the PC gives up its socket, but the phone does not know and still streams to it.
            lost_socket, cap._cap._sock = cap._cap._sock, None
            old = phone.owner
            started = time.perf_counter()
            assert _wait_until(lambda: phone.owner not in (old, None), 1.5)
            assert _next_frame(cap, 1.5)
            assert time.perf_counter() - started < 1.5
        finally:
            cap.close()
            lost_socket.close()


def test_a_reader_with_the_same_id_or_none_does_not_block_a_reconnect() -> None:
    with _AppPhone() as phone:
        cap = TwinCamCapture(phone.url)
        preview = None
        try:
            phone.settings = {"client_id": cap._client_id}
            assert not cap._used_by_another_program()
            preview = TwinCamCapture(phone.url, reconnect=False)  # TwinCam Control gives way to a tracker
            assert preview.read()[0]
            assert _wait_until(lambda: cap.read()[0])
            assert not cap._waiting_for_phone
        finally:
            cap.release()
            if preview is not None:
                preview.release()


def test_old_app_is_not_asked_who_is_streaming() -> None:
    with _AppPhone() as phone:
        phone.protocol = 1  # would take the question for a new video stream
        cap = LatestFrameCapture(phone.url)
        try:
            phone.break_stream()
            assert _next_frame(cap)
            assert not any("role" in r for r in phone.requests)
        finally:
            cap.close()


def test_clock_moves_to_tcp_when_udp_is_blocked() -> None:
    with _AppPhone(udp=False, latency_s=0.095) as phone:
        cap = TwinCamCapture(phone.url)
        try:
            assert cap.clock.ready
            for _ in range(150):  # frames that queued up while the clock was being set
                assert cap.read()[0]
            assert cap.last_latency_ms == pytest.approx(95.0, abs=25.0)
        finally:
            cap.release()


def test_clock_moves_to_tcp_when_udp_stops_later() -> None:
    with _AppPhone() as phone:
        cap = TwinCamCapture(phone.url)
        try:
            assert cap.clock.ready
            assert phone.streams() == len(phone.requests) == 1
            phone.udp_answers = False
            assert _wait_until(lambda: {"role": "clock"} in phone.requests)
            assert _wait_until(lambda: cap.clock.silent_s < 0.1)
        finally:
            cap.release()


def test_missing_clock_is_reported_once(capfd: pytest.CaptureFixture[str]) -> None:
    with _AppPhone(udp=False) as phone:
        phone.protocol = 1  # no TCP clock either
        cap = TwinCamCapture(phone.url)
        try:
            assert cap.read()[0]
            assert capfd.readouterr().err == ""
            cap._connected_s = 0.0  # long ago
            for _ in range(3):
                assert cap.read()[0]
            err = capfd.readouterr().err
            assert err.count("no answer to clock pings") == 1 and f"127.0.0.1:{phone.port}" in err
        finally:
            cap.release()


def test_release_during_a_reconnect_leaves_no_stream_behind() -> None:
    with _AppPhone() as phone:
        cap = LatestFrameCapture(phone.url)
        phone.hello_delay_s = 2.5
        phone.break_stream()
        assert _wait_until(lambda: phone.streams() == 2)
        cap.close()
        assert _wait_until(lambda: phone.owner is None)
        assert cap._cap._sock is None


def test_cancel_stops_waiting_for_the_app_over_usb(monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.create_server(("127.0.0.1", 0)) as closed:
        port = closed.getsockname()[1]
    cancel = threading.Event()
    monkeypatch.setattr(twincam_usb, "select_device", lambda serial: "AAA")
    monkeypatch.setattr(twincam_usb, "forward", lambda serial, phone_port: port)
    monkeypatch.setattr(twincam_usb, "start_app", lambda serial: cancel.set())
    monkeypatch.setattr(socket, "create_connection", _refuse)
    started = time.perf_counter()
    with pytest.raises(ConnectionError, match="cancelled"):
        Endpoint("twincam://usb").open(1.0, {}, cancel)
    assert time.perf_counter() - started < 1.0


def _refuse(*_args: object, **_kwargs: object) -> None:
    raise ConnectionRefusedError("refused")


def test_exposure_may_fill_a_long_sync_period() -> None:
    with _AppPhone(exposure_us=38_400) as phone:
        cap = TwinCamCapture(f"{phone.url}?sync_period_us=40000&exposure_ns=40000000")
        try:
            assert cap.read()[0]
        finally:
            cap.release()


def test_only_unusable_frames_end_in_the_startup_timeout() -> None:
    with _AppPhone(exposure_us=50_000) as phone:
        started = time.perf_counter()
        with pytest.raises(RuntimeError, match="returned no frames"):
            LatestFrameCapture(phone.url, startup_timeout_s=1.5)
        assert time.perf_counter() - started < 5.0
        assert phone.streams() == 1  # the connection itself is fine


@pytest.mark.parametrize(
    ("error", "has_hint"),
    [(ConnectionRefusedError("refused"), True), (RuntimeError("TwinCam: no 120 FPS"), False), (ValueError("bad"), False)],
)
def test_open_error_names_the_camera(monkeypatch: pytest.MonkeyPatch, error: Exception, has_hint: bool) -> None:
    def fail(_url: str) -> None:
        raise error

    monkeypatch.setattr(capture, "TwinCamCapture", fail)
    with pytest.raises(RuntimeError, match="'cam_b'.*10.0.0.2") as info:
        LatestFrameCapture("twincam://10.0.0.2", label="cam_b")
    assert str(error) in str(info.value)
    assert ("Open TwinCam on that phone" in str(info.value)) == has_hint
