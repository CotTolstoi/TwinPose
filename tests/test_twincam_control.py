"""Tests for TwinCam Control without a phone."""

from __future__ import annotations

import json
import os
import struct
import threading
import time
import uuid
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox

import twincam_control as tc
import twinpose_launcher as tl
from test_twincam import _FakePhone
from tracker_stage1.twincam import TwinCamCapture


@pytest.fixture(scope="module")
def app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_split_address() -> None:
    assert tc.split_address("192.168.1.5") == ("192.168.1.5", {})
    assert tc.split_address("192.168.1.5:9000")[0] == "192.168.1.5:9000"
    assert tc.split_address("usb/AbC")[0] == "usb/AbC"
    address, settings = tc.split_address("twincam://usb?iso=400")
    assert (address, settings["iso"]) == ("usb", 400)
    with pytest.raises(ValueError):
        tc.split_address("")


def test_auto_iso_converges_and_stays_in_range() -> None:
    light = 0.02
    iso = 100
    for _ in range(8):
        iso = tc.next_iso(iso, 255 * min(1.0, (iso * light / 100)) ** (1 / 2.2), (100, 3200))
    assert 255 * (iso * light / 100) ** (1 / 2.2) == pytest.approx(tc.TARGET_BRIGHTNESS, rel=0.08)
    assert tc.next_iso(3200, 5, (100, 3200)) == 3200
    assert tc.next_iso(100, 255, (100, 3200)) == 100


def test_focus_refinement_looks_around_the_best_distance() -> None:
    assert tc.refine_focus({0.0: 1, 0.3: 9, 0.6: 4}) == [0.1, 0.2, 0.4, 0.5]
    assert tc.refine_focus({0.0: 9, 0.3: 1}) == [0.1, 0.2]


def test_panel_limits_shutter_and_reports_only_real_changes(app: QApplication) -> None:
    panel = tc.CameraPanel("A")
    panel._exposure._box.setValue(20.0)
    assert panel.config["exposure_ns"] == 20_000_000
    panel._fps.setCurrentIndex(panel._fps.findData(120))
    assert panel.config["exposure_ns"] == 8_000_000
    assert panel.config["bitrate"] == 16_000_000
    panel._unsent = {}
    panel.set_config({**panel.config, "iso": 500})
    assert panel._unsent == {"iso": 500}
    assert panel._iso.value() == 500


def test_profile_roundtrip_and_launcher(app: QApplication, tmp_path: Path) -> None:
    path = tmp_path / "profiles.json"
    window = tc.ControlWindow(path)
    window.panels["a"].set_address("usb/AbC")
    window.panels["a"]._iso._box.setValue(800)
    window.panels["b"].set_address("192.168.1.7")
    window.close()
    again = tc.ControlWindow(path)
    assert again.panels["a"].address() == "usb/AbC"
    assert again.panels["a"].config["iso"] == 800
    again.close()

    launcher = tl.TwinPoseLauncher(tmp_path / "config.json")
    launcher._use_twincam_profile(path)
    config = launcher._collect_config()
    assert config.cam_a == "twincam://usb/AbC?iso=800"
    assert config.cam_b == "twincam://192.168.1.7"
    launcher.close()


def test_broken_profile_file_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "profiles.json"
    path.write_text("[1", encoding="utf-8")
    assert tc.profile_urls(tc.load_profiles(path)) == {}


# --- With a fake phone -------------------------------------------------------------------------------------------


class _Phone(_FakePhone):
    """Works like StreamServer.java and CameraSession.java: a new stream replaces the old one and its settings."""

    CAPABILITIES = {"exposure_ns": [100_000, 1_000_000_000], "iso": [100, 3200],
                    "sizes": [{"width": 1280, "height": 720, "fps": [30, 60, 120]}]}

    def __init__(self) -> None:
        self.stream: Any = None
        self.streams = 0
        self.settings: dict[str, Any] = {}
        super().__init__()

    def used(self) -> dict[str, Any]:
        limit = int(0.96e9 / self.settings["fps"])
        return {**self.settings, "exposure_ns": min(limit, self.settings["exposure_ns"]),
                "iso": min(3200, self.settings["iso"])}

    def _stream(self) -> None:  # accepts all connections
        while True:
            try:
                conn, _ = self.tcp.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: Any) -> None:
        try:
            with conn:
                request = json.loads(self._line(conn))
                {"control": self._control, "stream": self._video}[request.get("role", "stream")](conn, request)
        except OSError:
            pass

    def _command(self, request: dict) -> None:
        if request.pop("cmd", None) == "set":
            self.commands.append(request)
            self.settings.update(request)

    def _control(self, conn: Any, request: dict) -> None:
        self.control = conn
        while True:
            status: dict[str, Any] = {"role": "control", "streaming": self.stream is not None}
            if request.get("describe"):
                status["capabilities"] = self.CAPABILITIES
            if self.stream is not None:
                status["settings"] = self.used()  # the command runs later, on the camera thread
                self._command(request)
            conn.sendall((json.dumps(status) + "\n").encode())
            request = json.loads(self._line(conn))

    def _video(self, conn: Any, request: dict) -> None:
        import av

        old, self.stream = self.stream, conn
        if old is not None:
            old.shutdown(2)
        self.settings = request
        self.streams += 1
        conn.sendall(b'{"model": "fake"}\n')
        threading.Thread(target=self._read_commands, args=(conn,), daemon=True).start()
        encoder = av.CodecContext.create("libx264", "w")
        encoder.width, encoder.height, encoder.pix_fmt = 320, 240, "yuv420p"
        encoder.time_base = Fraction(1, 30)
        encoder.options = {"preset": "ultrafast", "tune": "zerolatency"}
        frame = av.VideoFrame.from_ndarray(np.full((240, 320, 3), 90, np.uint8), format="bgr24")
        frame = frame.reformat(format="yuv420p")
        try:
            for i in range(100_000):
                frame.pts = i
                payload = b"".join(bytes(p) for p in encoder.encode(frame))
                now = time.perf_counter_ns()
                conn.sendall(struct.pack("<IBBHIIqqII", 0x31435054, i == 0, 0, 0, i, len(payload), now, now, 1000, 0))
                conn.sendall(payload)
                time.sleep(0.02)
        finally:
            time.sleep(0.2)  # the camera needs a moment to close
            if self.stream is conn:
                self.stream = None

    def _read_commands(self, conn: Any) -> None:
        try:
            while True:
                self._command(json.loads(self._line(conn)))
        except OSError:
            pass

    def break_stream(self) -> None:
        self.stream.shutdown(2)


def _pump(until: Callable[[], Any], timeout_s: float = 8.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        QApplication.processEvents()
        if until():
            return True
        time.sleep(0.005)
    return False


def _wait(seconds: float) -> None:
    _pump(lambda: False, seconds)


@pytest.fixture
def phone() -> Iterator[_Phone]:
    pytest.importorskip("av")
    phone = _Phone()
    yield phone
    phone.close()


@pytest.fixture
def panel(app: QApplication, phone: _Phone) -> Iterator[tc.CameraPanel]:
    panel = tc.CameraPanel("A")
    panel.set_address(f"127.0.0.1:{phone.port}")
    yield panel
    panel.disconnect_camera(wait=True)


@pytest.fixture
def tracker(phone: _Phone) -> Iterator[Callable[[str], None]]:
    """Another program that receives the video and reconnects by itself."""
    stop = threading.Event()
    captures = []

    def start(options: str) -> None:
        capture = TwinCamCapture(f"twincam://127.0.0.1:{phone.port}?{options}")
        captures.append(capture)

        def run() -> None:
            while not stop.is_set():
                capture.read()

        threading.Thread(target=run, daemon=True).start()

    yield start
    stop.set()
    for capture in captures:
        capture.release()


def _text(panel: tc.CameraPanel) -> str:
    return panel._view._text if panel._view._image is None else ""


def _live(panel: tc.CameraPanel) -> bool:
    return panel._link is not None and panel._link.latest() is not None


def _control_only(panel: tc.CameraPanel) -> bool:
    return "another program" in _text(panel)


def test_shutter_shortened_by_the_frame_rate_reaches_the_phone(phone: _Phone, panel: tc.CameraPanel) -> None:
    panel.toggle()
    assert _pump(lambda: _live(panel))
    panel._exposure._box.setValue(20.0)
    assert _pump(lambda: phone.used()["exposure_ns"] == 20_000_000)
    for fps in (120, 30):
        panel._fps.setCurrentIndex(panel._fps.findData(fps))
        assert _pump(lambda: phone.settings["fps"] == fps and phone.stream is not None)
    _wait(0.3)
    assert panel.config["exposure_ns"] == phone.used()["exposure_ns"] == 8_000_000


def test_loaded_shutter_is_sent_as_limited_but_not_as_rounded(app: QApplication) -> None:
    panel = tc.CameraPanel("A")
    panel.set_config({"fps": 60, "exposure_ns": 12_000_000})
    assert panel._unsent["exposure_ns"] == panel.config["exposure_ns"] == 8_000_000
    panel.set_config({"exposure_ns": 3_333_333})
    assert panel._unsent["exposure_ns"] == panel.config["exposure_ns"] == 3_333_333


def test_shutter_limited_by_the_sensor_is_sent(phone: _Phone, panel: tc.CameraPanel) -> None:
    phone.CAPABILITIES = {**phone.CAPABILITIES, "exposure_ns": [100_000, 5_000_000]}
    panel.toggle()
    assert _pump(lambda: _live(panel) and phone.settings.get("exposure_ns") == 5_000_000)
    assert panel.config["exposure_ns"] == 5_000_000


def test_other_program_gets_all_settings_except_those_that_need_a_restart(
    phone: _Phone, panel: tc.CameraPanel, tracker: Callable[[str], None]
) -> None:
    tracker("iso=1000")
    panel.toggle()
    assert _pump(lambda: _control_only(panel))
    panel.set_config({"iso": 400, "exposure_ns": 4_000_000, "fps": 60, "bitrate": 16_000_000})
    assert _pump(lambda: phone.settings["iso"] == 400)
    assert phone.settings["exposure_ns"] == 4_000_000
    assert (phone.settings["fps"], phone.settings["bitrate"]) == (30, 8_000_000)  # both belong to the other program
    assert phone.streams == 1
    assert "Frame rate, size and lens change when that program ends" in _text(panel)


def test_settings_of_the_other_program_are_shown_and_can_be_taken_or_replaced(
    phone: _Phone, panel: tc.CameraPanel, tracker: Callable[[str], None]
) -> None:
    tracker("iso=1600&exposure_ns=20000000&focus_distance=0.5")
    panel.set_config({"iso": 800, "exposure_ns": 5_000_000, "focus_distance": 0.5})
    panel.toggle()
    assert _pump(lambda: not panel._differs.isHidden())
    assert panel._differs_lbl.text() == "The phone uses shutter 20.00 ms (here 5.00 ms), ISO 1600 (here 800)"
    assert (panel.config["iso"], phone.commands) == (800, [])  # nothing changes without the user
    panel._take_btn.click()
    assert (panel.config["iso"], panel._iso.value(), panel.config["exposure_ns"]) == (1600, 1600, 20_000_000)
    assert panel._differs.isHidden()
    _wait(0.3)
    assert phone.commands == []

    phone.settings["iso"] = 3000
    assert _pump(lambda: not panel._differs.isHidden())
    panel._push_btn.click()
    assert _pump(lambda: panel._differs.isHidden())
    assert phone.commands == [{"iso": 1600}]


def test_change_lost_when_the_other_program_reconnects_is_sent_once_more(
    phone: _Phone, panel: tc.CameraPanel, tracker: Callable[[str], None]
) -> None:
    tracker("iso=3200&exposure_ns=10000000&focus_distance=1.5")
    panel.set_config({"iso": 700})
    panel.toggle()
    assert _pump(lambda: _control_only(panel))
    panel._exposure._box.setValue(33.0)  # the phone makes 32 ms of it
    panel._zoom._box.setValue(2.0)
    assert _pump(lambda: phone.settings["zoom"] == 2.0)
    _wait(3.5)
    sent = len(phone.commands)
    assert sent <= 3  # the limited shutter time was tried twice, then accepted

    phone.break_stream()
    assert _pump(lambda: phone.streams == 2)
    assert _pump(lambda: phone.settings["zoom"] == 2.0 and phone.used()["exposure_ns"] == 32_000_000)
    assert (phone.settings["iso"], phone.settings["focus_distance"]) == (3200, 1.5)  # not touched by the user
    _wait(2.5)
    assert len(phone.commands) == sent + 1
    assert "shutter" not in panel._differs_lbl.text()

    phone.break_stream()  # and Wi-Fi drops completely, so this window loses its connection too
    phone.control.shutdown(2)
    assert _pump(lambda: phone.streams == 3)
    assert _pump(lambda: phone.settings["zoom"] == 2.0)


def test_user_changes_are_repeated_once_per_loss() -> None:
    changes = tc.UserChanges()
    wanted = {"iso": 800, "exposure_ns": 33, "zoom": 2.0}
    assert changes.lost({"iso": 3200, "exposure_ns": 10, "zoom": 1.0}, wanted) == {}
    changes.add({"iso": 800, "exposure_ns": 33})
    phone = {"iso": 800, "exposure_ns": 32, "zoom": 1.0}
    assert changes.lost(phone, wanted) == {"exposure_ns": 33}
    assert changes.lost(phone, wanted) == changes.lost(phone, wanted) == {}
    assert changes.unlimited(phone) == {"iso": 800, "exposure_ns": 33, "zoom": 1.0}
    assert changes.lost({}, wanted) == {}  # the camera is opening
    assert changes.lost({"iso": 3200, "exposure_ns": 10}, wanted) == {"iso": 800, "exposure_ns": 33}
    assert changes.lost(phone, wanted) == {}
    assert changes.lost({"iso": 3200, "exposure_ns": 32}, wanted) == {"iso": 800}


def test_picture_follows_a_moving_slider(phone: _Phone, panel: tc.CameraPanel) -> None:
    panel.toggle()
    assert _pump(lambda: _live(panel))
    for position in range(100, 160):
        panel._iso._slider.setValue(position)
        _wait(0.016)
    during = len(phone.commands)
    assert _pump(lambda: phone.settings["iso"] == panel.config["iso"])
    assert during >= 5


def test_reconnecting_at_once_does_not_blame_another_program(phone: _Phone, panel: tc.CameraPanel) -> None:
    panel.toggle()
    assert _pump(lambda: _live(panel))
    panel.disconnect_camera()
    panel.toggle()
    states: list[str] = []
    panel._link.state.connect(lambda kind, _text: states.append(kind))
    assert _pump(lambda: _live(panel))
    assert "live" in states and "control" not in states


def test_missing_pyav_is_reported_without_retrying(
    phone: _Phone, panel: tc.CameraPanel, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_av(*_args: Any, **_kwargs: Any) -> None:
        raise ModuleNotFoundError("No module named 'av'")

    monkeypatch.setattr(tc, "TwinCamCapture", no_av)
    panel.toggle()
    assert _pump(lambda: "PyAV is not installed" in _text(panel), 3.0)
    assert "requirements.txt" in _text(panel)
    panel._link._thread.join(1.0)
    assert not panel._link._thread.is_alive()


# --- Auto focus --------------------------------------------------------------------------------------------------


class _Link(SimpleNamespace):
    """Connection of a panel whose picture is there at once."""

    def __init__(self) -> None:
        signal = SimpleNamespace(disconnect=lambda: None)
        super().__init__(frame=0, address="10.0.0.2", stats={}, sent=[],
                         state=signal, capabilities=signal, phone=signal)

    def latest(self) -> Any:
        if self.frame is None:
            return None
        self.frame += 1
        return self.frame, np.zeros((90, 160, 3), np.uint8)

    def fps(self) -> float:
        return 30.0

    def apply(self, changes: dict[str, Any], by_user: bool = True) -> None:
        self.sent.append((dict(changes), by_user))

    def close(self, _wait: bool = True) -> None:
        pass


def _start_focus_search(panel: tc.CameraPanel) -> _Link:
    panel._focus._box.setValue(0.3)
    panel._link = link = _Link()
    panel._auto_focus_btn.click()
    while panel.config["focus_distance"] < 1.0:
        panel._auto_due = 0.0
        panel._tick()
    return link


@pytest.fixture
def window(app: QApplication, tmp_path: Path) -> Iterator[tc.ControlWindow]:
    window = tc.ControlWindow(tmp_path / "profiles.json")
    for panel in window.panels.values():
        panel._tick_timer.stop()
    yield window
    window.close()


def _stored(window: tc.ControlWindow) -> dict[str, Any]:
    return json.loads(window._path.read_text(encoding="utf-8"))


def test_interrupted_focus_search_restores_the_focus(window: tc.ControlWindow) -> None:
    panel = window.panels["a"]
    link = _start_focus_search(panel)
    panel._auto_iso_btn.click()
    assert (panel.config["focus_distance"], panel._focus.value()) == (0.3, 0.3)
    assert link.sent[-1][0] == {"focus_distance": 0.3}

    link = _start_focus_search(panel)
    link.frame = None  # another program took the camera over
    panel._tick()
    assert panel.config["focus_distance"] == 0.3
    assert link.sent[-1] == ({"focus_distance": 0.3}, False)  # not for the other program

    _start_focus_search(panel)
    window._copy("a", "b")
    assert window.panels["b"].config["focus_distance"] == 0.3

    _start_focus_search(panel)
    panel.disconnect_camera()
    assert panel.config["focus_distance"] == 0.3


def test_loaded_settings_win_over_a_running_focus_search(window: tc.ControlWindow) -> None:
    panel = window.panels["a"]
    _start_focus_search(panel)
    panel.set_config({"focus_distance": 0.2})
    panel._auto_due = 0.0
    panel._tick()
    assert (panel._auto, panel.config["focus_distance"]) == (None, 0.2)


def test_closing_during_a_focus_search_saves_the_old_focus(window: tc.ControlWindow) -> None:
    _start_focus_search(window.panels["a"])
    window.close()
    assert _stored(window)["profiles"]["Default"]["a"]["settings"]["focus_distance"] == 0.3


def test_finished_focus_search_keeps_the_sharpest_distance(
    window: tc.ControlWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    panel = window.panels["a"]
    monkeypatch.setattr(tc.np, "median", lambda _values: -abs(panel.config["focus_distance"] - 0.6))
    link = _start_focus_search(panel)
    while panel._auto is not None:
        panel._sharp_history.append((time.perf_counter() + 1.0, 1.0))
        panel._auto_due = 0.0
        panel._tick()
    assert panel.config["focus_distance"] == 0.6
    assert link.sent[-1][0] == {"focus_distance": 0.6}


# --- Addresses and profiles --------------------------------------------------------------------------------------


def test_find_usb_gives_each_camera_its_own_phone(window: tc.ControlWindow) -> None:
    a, b = window.panels.values()
    popups: list[str] = []
    for name, panel in (("a", a), ("b", b)):
        panel._address.showPopup = lambda n=name: popups.append(n)
    found = [("S1", "device", "Redmi"), ("S2", "device", "OnePlus")]
    a._show_devices(found)
    assert (a.address(), popups) == ("usb/S1", ["a"])  # two are free, so the user should choose
    b._show_devices(found)
    assert (b.address(), popups) == ("usb/S2", ["a"])
    b.set_address("")
    a.set_address("usb")
    b._show_devices(found[:1])
    assert b.address() == ""
    assert "already used by the other camera" in b._stats_lbl.text()


def test_one_phone_for_both_cameras_is_reported(window: tc.ControlWindow) -> None:
    a, b = window.panels.values()
    a.set_address("usb")
    b.set_address("usb/S1")
    window.save()
    assert "same phone" in window.statusBar().currentMessage()
    a._link = _Link()
    b.toggle()
    assert b._link is None
    assert "already uses this phone" in _text(b)
    b.set_address("192.168.1.7")
    window.save()
    assert window.statusBar().currentMessage() == ""
    assert tc.same_phone("twincam://10.0.0.2:8090?iso=400", "10.0.0.2")
    assert not tc.same_phone("usb/S1", "usb/S2") and not tc.same_phone("", "")


def test_pasted_url_is_split_without_connecting(window: tc.ControlWindow) -> None:
    a, b = window.panels.values()
    a.set_address("twincam://192.0.2.5:8090?iso=640")
    b.set_address("twincam://usb/AbC")
    window.save()
    assert tc.profile_urls(_stored(window)) == {"a": "twincam://192.0.2.5?iso=640", "b": "twincam://usb/AbC"}
    assert (a.address(), a.config["iso"]) == ("192.0.2.5", 640)
    b.set_address("twincam://192.0.2.6?iso=500")
    assert b.url() == "twincam://192.0.2.6?iso=500"
    a._address.lineEdit().setText("twincam://192.0.2.7?iso=700")
    a._address.lineEdit().editingFinished.emit()
    assert (a.address(), a.config["iso"]) == ("192.0.2.7", 700)

    a.set_address("twincam://?iso=1")
    window.save()  # must not raise, closing the window saves too
    assert "Camera A: Invalid" in window.statusBar().currentMessage()
    assert _stored(window)["profiles"]["Default"]["a"]["address"] == "twincam://?iso=1"
    assert list(tc.profile_urls(_stored(window))) == ["b"]


@pytest.fixture
def profiles(app: QApplication, tmp_path: Path) -> Iterator[tc.ControlWindow]:
    path = tmp_path / "profiles.json"
    tc.save_profiles({"active": "Day", "profiles": {
        "Day": {"a": {"address": "192.0.2.1", "settings": {"iso": 400}}, "b": {"address": "192.0.2.2"}},
        "Night": {"a": {"address": "192.0.2.1", "settings": {"iso": 900}}},
    }}, path)
    window = tc.ControlWindow(path)
    yield window
    window.close()


def test_choosing_another_profile_keeps_the_changes(profiles: tc.ControlWindow) -> None:
    iso = profiles.panels["a"]._iso
    iso._box.setValue(1234)
    profiles._profile.setCurrentText("Night")
    assert iso.value() == 900
    assert _stored(profiles)["active"] == "Night"
    profiles._profile.setCurrentText("Day")
    assert iso.value() == 1234


def test_deleted_profile_does_not_leak_into_the_next_one(
    profiles: tc.ControlWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.StandardButton.Yes)
    profiles._delete()
    assert list(_stored(profiles)["profiles"]) == ["Night"]
    assert profiles.panels["a"].config["iso"] == 900


def test_profile_without_an_address_clears_the_panel(profiles: tc.ControlWindow) -> None:
    b = profiles.panels["b"]
    b._link = link = _Link()
    profiles._profile.setCurrentText("Night")
    assert (b.address(), b._link) == ("", None)
    assert link.sent == []
    profiles.close()
    assert list(tc.profile_urls(_stored(profiles))) == ["a"]


def test_replacing_another_profile_needs_a_yes(profiles: tc.ControlWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    answers = [QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes]
    monkeypatch.setattr(QMessageBox, "question", lambda *_a: answers.pop(0))
    monkeypatch.setattr(QInputDialog, "getText", lambda *_a: ("Night", True))
    iso = lambda: tc.load_profiles(profiles._path)["profiles"]["Night"]["a"]["settings"]["iso"]  # noqa: E731
    profiles._save_as()
    assert (iso(), profiles._data["active"]) == (900, "Day")
    profiles._save_as()
    assert (iso(), profiles._data["active"], answers) == (400, "Night", [])
    profiles._save_as()  # its own name


def test_second_window_does_not_undo_saved_profiles(
    profiles: tc.ControlWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    second = tc.ControlWindow(profiles._path)
    monkeypatch.setattr(QInputDialog, "getText", lambda *_a: ("Evening", True))
    second._save_as()
    second.close()
    profiles.close()
    assert sorted(_stored(profiles)["profiles"]) == ["Day", "Evening", "Night"]


def test_second_start_shows_the_open_window(window: tc.ControlWindow) -> None:
    name = f"TwinCamControl-test-{uuid.uuid4().hex}"
    lock = tc.only_instance(name)
    assert lock is not None
    assert tc.only_instance(name) is None  # also before the window can answer
    assert not tc.show_running_window(name)
    server = tc.listen_for_next_start(window, name)
    window.showMinimized()
    assert tc.show_running_window(name)
    assert _pump(lambda: not window.isMinimized(), 2.0)
    server.close()
    lock.unlock()
    assert tc.only_instance(name) is not None


def test_wheel_scrolls_the_list_instead_of_changing_settings(window: tc.ControlWindow) -> None:
    window.resize(1480, 800)
    window.show()
    panel = window.panels["a"]
    window.panels["b"]._address.setFocus()
    before = dict(panel.config)
    controls = (panel._fps, panel._white, panel._iso._slider, panel._iso._box, panel._focus._box)
    for widget in controls:
        QTest.wheelEvent(window.windowHandle(), widget.mapTo(window, widget.rect().center()), QPoint(0, -120))
        QApplication.processEvents()
    assert panel.config == before
    assert panel.findChild(tc.QScrollArea).verticalScrollBar().value() > 0
    box = panel._iso._box
    panel.findChild(tc.QScrollArea).ensureWidgetVisible(box)
    box.setFocus()  # a clicked control still follows the wheel
    QApplication.processEvents()
    QTest.wheelEvent(window.windowHandle(), box.mapTo(window, box.rect().center()), QPoint(0, -120))
    assert panel.config["iso"] < before["iso"]


def test_change_lost_twice_in_a_row_is_still_repaired(
    phone: _Phone, panel: tc.CameraPanel, tracker: Callable[[str], None]
) -> None:
    tracker("focus_distance=0.3")
    panel.toggle()
    assert _pump(lambda: _control_only(panel))
    panel._focus._box.setValue(1.5)
    assert _pump(lambda: phone.settings["focus_distance"] == 1.5)
    for _ in range(2):  # the second loss comes right after the repair
        phone.settings["focus_distance"] = 0.3
        assert _pump(lambda: phone.settings["focus_distance"] == 1.5)
    _wait(1.5)
    phone.settings["focus_distance"] = 0.3
    assert _pump(lambda: phone.settings["focus_distance"] == 1.5)


def test_iso_is_limited_to_what_the_phone_offers(panel: tc.CameraPanel) -> None:
    panel._capabilities_received({"iso": [100, 3200]})
    panel.set_config({"iso": 6400})
    assert panel.config["iso"] == 3200
    panel._capabilities_received({"iso": [100, 1600]})
    assert panel.config["iso"] == 1600
