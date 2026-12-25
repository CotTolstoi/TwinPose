"""TwinCam Control: live picture and every shooting setting of both phones, over Wi-Fi or USB.

While another program (tracker, calibration) receives the video, the window keeps working without the picture:
settings still apply, and the picture comes back when that program ends.
Settings are stored per profile in twincam_profiles.json, from which the launcher takes the camera addresses.
"""

from __future__ import annotations

import hashlib
import json
import math
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PySide6.QtCore import QDir, QEvent, QLockFile, QObject, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from tracker_stage1 import twincam_usb
from tracker_stage1.twincam import (
    DEFAULT_CONFIG,
    DEFAULT_PORT,
    TwinCamCapture,
    TwinCamControl,
    build_twincam_url,
    default_bitrate,
    parse_twincam_url,
    usb_serial,
)
from twinpose_launcher import DARK_QSS

STYLE = DARK_QSS + """
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid #64748b; border-radius: 3px; background: #1d222a; }
QCheckBox::indicator:checked { background: #3b82f6; border-color: #60a5fa; }
"""
PROFILES_PATH = Path(__file__).resolve().parent / "twincam_profiles.json"
SIDES: tuple[tuple[str, str], ...] = (("a", "Camera A"), ("b", "Camera B"))
RESTART_KEYS = frozenset({"width", "height", "fps", "camera_id", "sync_period_us"})
WHITE_BALANCE = {
    1: "Auto", 2: "Incandescent", 3: "Fluorescent", 4: "Warm fluorescent",
    5: "Daylight", 6: "Cloudy", 7: "Twilight", 8: "Shade",
}
PROCESSING = {0: "Off", 1: "Fast", 2: "High quality", 3: "Minimal", 4: "Zero shutter lag"}
SETTING_NAMES = {
    "fps": "frame rate", "width": "width", "height": "height", "exposure_ns": "shutter", "iso": "ISO",
    "focus_distance": "focus", "zoom": "zoom", "pan_x": "shift left/right", "pan_y": "shift up/down",
    "white_balance": "white balance", "white_balance_lock": "white balance lock",
    "noise_reduction": "noise reduction", "sharpening": "sharpening", "bitrate": "bitrate", "camera_id": "lens",
    "torch": "phone light",
}
LIMITED_KEYS = frozenset({"exposure_ns"})  # the phone shortens it to fit the frame rate; ISO is limited here
OWN_STREAM_ENDS_S = 3.0  # the phone reports our stream as running until its camera has closed
TARGET_BRIGHTNESS = 110.0
FOCUS_STEPS = (0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2, 3.0)


# --- Logic without widgets ---------------------------------------------------------------------------------------


def split_address(text: str) -> tuple[str, dict[str, Any]]:
    """Accept "192.168.1.5", "usb", "usb/SERIAL" or a full twincam:// URL; return the address and its settings."""
    text = text.strip()
    url = text if "://" in text else f"twincam://{text}"
    host, port, config = parse_twincam_url(url)
    serial = usb_serial(url)
    if serial is not None:
        address = f"usb/{serial}" if serial else "usb"
    else:
        address = host if port == DEFAULT_PORT else f"{host}:{port}"
    return address, config if "?" in url else {}


def same_phone(first: str, second: str) -> bool:
    """Whether two addresses mean one phone. Plain "usb" is the only phone on USB, so it matches any serial number."""
    try:
        a, b = split_address(first)[0], split_address(second)[0]
    except ValueError:
        return False
    return a == b or ("usb" in (a, b) and a.split("/")[0] == b.split("/")[0])


def setting_text(key: str, value: Any) -> str:
    if key == "exposure_ns":
        return f"{value / 1e6:.2f} ms"
    if key == "bitrate":
        return f"{value / 1e6:.0f} Mbit/s"
    if key in ("white_balance_lock", "torch"):
        return "on" if value else "off"
    names = {"white_balance": WHITE_BALANCE, "noise_reduction": PROCESSING, "sharpening": PROCESSING}.get(key, {})
    return names.get(value, str(value))


def phone_differences(config: dict[str, Any], used: dict[str, Any]) -> dict[str, Any]:
    """The phone's values of all settings that differ from config."""
    differs = {k: used[k] for k in SETTING_NAMES if k in used and used[k] != config[k]}
    if "fps" in differs and all(c.get("bitrate") == default_bitrate(c["fps"]) for c in (config, used)):
        differs.pop("bitrate", None)  # only follows the frame rate
    return differs


class UserChanges:
    """Settings the user changed while another program receives the video.

    That program sends its own settings again whenever it reconnects, so a lost change is sent again. A shutter
    time that stays shorter even then is limited by the phone, and its answer counts as right from then on.
    """

    def __init__(self) -> None:
        self._keys: set[str] = set()
        self._repeated: set[str] = set()
        self._limited: dict[str, tuple[Any, Any]] = {}  # wanted value, what the phone made of it

    def add(self, changes: dict[str, Any]) -> None:
        self._keys.update(changes)
        self._repeated.difference_update(changes)

    def lost(self, used: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        """Changes to send again, given the settings the phone uses now."""
        again = {}
        for key in self._keys & used.keys():
            pair = (config[key], used[key])
            if pair[0] == pair[1] or self._limited.get(key) == pair:
                self._repeated.discard(key)
            elif key in self._repeated and key in LIMITED_KEYS and pair[1] < pair[0]:
                self._repeated.discard(key)
                self._limited[key] = pair
            else:
                self._repeated.add(key)
                again[key] = config[key]
        return again

    def unlimited(self, used: dict[str, Any]) -> dict[str, Any]:
        """The phone's settings, with the wanted value wherever the phone only limited it."""
        return {k: self._limited[k][0] if k in self._limited and self._limited[k][1] == v else v
                for k, v in used.items()}


def next_iso(iso: float, brightness: float, limits: tuple[int, int]) -> int:
    """One step towards the target brightness. Pixel values follow roughly the 1/2.2 power of the light."""
    ratio = (TARGET_BRIGHTNESS / max(brightness, 2.0)) ** (2.2 * 0.7)
    return int(min(limits[1], max(limits[0], iso * min(4.0, max(0.25, ratio)))))


def refine_focus(tried: dict[float, float]) -> list[float]:
    """Distances between the sharpest one and its neighbours."""
    order = sorted(tried)
    best = order.index(max(tried, key=tried.__getitem__))
    values = []
    for a, b in zip(order[max(0, best - 1) : best + 2], order[max(0, best - 1) + 1 : best + 2]):
        values += [round(a + (b - a) * f, 3) for f in (1 / 3, 2 / 3)]
    return values


def sharpness(gray: np.ndarray) -> float:
    h, w = gray.shape
    return float(cv2.Laplacian(gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4], cv2.CV_32F).var())


def read_profiles(path: Path) -> dict[str, Any] | None:
    """Contents of the profile file, None if it is missing or broken."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data.get("profiles"), dict) and data["profiles"]:
            return data
    except (OSError, ValueError, AttributeError):
        pass
    return None


def load_profiles(path: Path = PROFILES_PATH) -> dict[str, Any]:
    return read_profiles(path) or {"active": "Default", "profiles": {"Default": {}}}


def save_profiles(data: dict[str, Any], path: Path = PROFILES_PATH) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def profile_urls(data: dict[str, Any]) -> dict[str, str]:
    """Source URLs of the active profile by side ("a", "b"); cameras without a valid address are left out."""
    profile = data["profiles"].get(data.get("active"), {})
    urls = {}
    for side, _ in SIDES:
        camera = profile.get(side) or {}
        try:
            address, settings = split_address(camera.get("address", ""))
        except ValueError:
            continue
        urls[side] = build_twincam_url(address, settings or camera.get("settings", {}))
    return urls


# --- Connection --------------------------------------------------------------------------------------------------


class CameraLink(QObject):
    """Background connection to one phone. Shows the picture unless another program is using the camera."""

    state = Signal(str, str)  # "off" / "busy" / "live" / "control" / "error", text
    capabilities = Signal(dict)
    phone = Signal(dict)

    def __init__(self, address: str, config: dict[str, Any], own_stream_ends: float = 0.0) -> None:
        super().__init__()
        self.address = address
        self._config = dict(config)
        self._own_stream_ends = own_stream_ends  # until then "streaming" may still mean our previous connection
        self._lock = threading.Lock()
        self._changes: queue.Queue[tuple[dict[str, Any], bool]] = queue.Queue()
        self._user_changes = UserChanges()
        self._stop = threading.Event()
        self._restart = threading.Event()
        self._frame: tuple[int, np.ndarray] | None = None
        self._frame_times: deque[float] = deque(maxlen=240)
        self._count = 0
        self.stats: dict[str, float] = {}
        self._thread = threading.Thread(target=self._run, name="twincam-control", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self, wait: bool = True) -> None:
        self._stop.set()
        if wait:
            self._thread.join(timeout=5.0)

    def apply(self, changes: dict[str, Any], by_user: bool = True) -> None:
        """Use new settings. While another program receives the video, only the user's own changes reach the phone."""
        with self._lock:
            self._config.update(changes)
        live = {k: v for k, v in changes.items() if k not in RESTART_KEYS}
        if "fps" in changes and live.get("bitrate") == default_bitrate(changes["fps"]):
            del live["bitrate"]  # belongs to the new frame rate, which needs a restart
        if live:
            self._changes.put((live, by_user))
        if RESTART_KEYS & changes.keys():
            self._restart.set()

    def latest(self) -> tuple[int, np.ndarray] | None:
        return self._frame

    def fps(self) -> float:
        times = list(self._frame_times)
        return (len(times) - 1) / (times[-1] - times[0]) if len(times) > 2 and times[-1] > times[0] else 0.0

    def _pending(self, only_by_user: bool = False) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        while True:
            try:
                changes, by_user = self._changes.get_nowait()
            except queue.Empty:
                return merged
            if by_user or not only_by_user:
                merged.update(changes)

    def _run(self) -> None:
        self.state.emit("busy", "Connecting...")
        while not self._stop.is_set():
            control: TwinCamControl | None = None
            try:
                with self._lock:
                    camera_id = str(self._config.get("camera_id", "0"))
                control = TwinCamControl(f"twincam://{self.address}", camera_id=camera_id)
                self.capabilities.emit(control.status.get("capabilities", {}))
                self.phone.emit(control.status)
                if not control.status.get("streaming"):
                    self._preview(control)
                    if self._restart.is_set():
                        self.state.emit("busy", "Restarting the camera...")
                        self._own_stream_ends = time.perf_counter() + OWN_STREAM_ENDS_S
                elif time.perf_counter() < self._own_stream_ends:
                    self._stop.wait(0.1)
                else:
                    self._control_only(control)
            except ImportError as exc:  # trying again would not help
                self.state.emit("error", f"PyAV is not installed ({exc}); run: py -m pip install -r requirements.txt")
                return
            except Exception as exc:  # whatever it is, the panel has to show it instead of "Connecting..."
                if not self._stop.is_set():
                    self.state.emit("error", str(exc) or type(exc).__name__)
                    self._stop.wait(1.5)
            finally:
                if control is not None:
                    control.close()
        self.state.emit("off", "Not connected")

    def _control_only(self, control: TwinCamControl) -> None:
        self._frame = None
        self.stats = {}
        client = control.status.get("client", "")
        self.state.emit("control", f"Video goes to another program ({client}); settings still work.\n"
                                   "Frame rate, size and lens change when that program ends.")
        self._report(control.status)
        checked = time.perf_counter()
        while not self._stop.is_set():
            changes = self._pending(only_by_user=True)
            if changes:
                self._user_changes.add(changes)
                control.request(cmd="set", **changes)
                checked = time.perf_counter()  # the phone answers before it has applied them
            elif time.perf_counter() - checked > 1.0:
                checked = time.perf_counter()
                status = control.request()
                with self._lock:
                    lost = self._user_changes.lost(status.get("settings", {}), self._config)
                if lost:
                    control.request(cmd="set", **lost)
                else:
                    self._report(status)
                if not status.get("streaming"):
                    self._stop.wait(1.0)  # the program may only be reconnecting
                    if not control.request().get("streaming"):
                        return
            self._stop.wait(0.05)

    def _report(self, status: dict[str, Any]) -> None:
        self.phone.emit({**status, "settings": self._user_changes.unlimited(status.get("settings", {}))})

    def _preview(self, control: TwinCamControl) -> None:
        self._restart.clear()
        self._pending()  # already part of the settings sent below
        with self._lock:
            config = dict(self._config)
        capture = TwinCamCapture(build_twincam_url(self.address, config), reconnect=False)
        try:
            self._frame_times.clear()
            self.state.emit("live", "Live")
            checked = time.perf_counter()
            while not self._stop.is_set() and not self._restart.is_set():
                ok, image = capture.read()
                if not ok or image is None:
                    self._stop.wait(0.3)  # let the program that took the camera over register itself
                    return
                now = time.perf_counter()
                self._count += 1
                self._frame = (self._count, image)
                self._frame_times.append(now)
                self.stats = {
                    "latency_ms": capture.last_latency_ms,
                    "lost": capture.frames_lost,
                    "exposure_ms": capture.exposure_ms,
                    "readout_ms": capture.rolling_shutter_ms,
                }
                changes = self._pending()
                if changes:
                    capture.send_command("set", **changes)
                if now - checked > 3.0:
                    checked = now
                    self._user_changes = UserChanges()  # the other program has ended and is not just reconnecting
                    self.phone.emit(control.request())
        finally:
            capture.release()


# --- Widgets -----------------------------------------------------------------------------------------------------


class WheelGuard(QObject):
    """Lets the mouse wheel scroll the list instead of changing a control that was not clicked before."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        for kind in (QComboBox, QSlider, QDoubleSpinBox):
            for widget in parent.findChildren(kind):
                widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                widget.installEventFilter(self)

    def eventFilter(self, widget: Any, event: QEvent) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.Wheel and not widget.hasFocus():
            event.ignore()
            return True
        return False


class PictureView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._image: QImage | None = None
        self._text = "Not connected"
        self.grid = False
        self.magnify = False

    def show_text(self, text: str) -> None:
        self._image = None
        self._text = text
        self.update()

    def show_frame(self, image: np.ndarray) -> None:
        h, w = image.shape[:2]
        if self.magnify:
            image = image[h * 3 // 8 : h * 5 // 8, w * 3 // 8 : w * 5 // 8]
        else:
            scale = min(1.0, max(self.width() / w, self.height() / h) * self.devicePixelRatioF())
            if scale < 0.95:
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        image = np.ascontiguousarray(image)
        h, w = image.shape[:2]
        self._image = QImage(image.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy()
        self.update()

    def paintEvent(self, _event: Any) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0e1116"))
        if self._image is None:
            painter.setPen(QColor("#94a3b8"))
            painter.drawText(
                self.rect().adjusted(16, 16, -16, -16),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._text,
            )
            return
        size = self._image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        x, y = (self.width() - size.width()) // 2, (self.height() - size.height()) // 2
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(self.rect().adjusted(x, y, -x, -y), self._image)
        if self.grid:
            for i in (1, 2, 3):
                painter.setPen(QPen(QColor(255, 255, 255, 170 if i == 2 else 80), 1))
                painter.drawLine(x + size.width() * i // 4, y, x + size.width() * i // 4, y + size.height())
                painter.drawLine(x, y + size.height() * i // 4, x + size.width(), y + size.height() * i // 4)


class ValueRow(QWidget):
    """Slider and number box for one value. The slider scale is finer near the low end unless power is 1."""

    changed = Signal(float)
    STEPS = 1000

    def __init__(self, low: float, high: float, value: float, decimals: int, suffix: str, power: float) -> None:
        super().__init__()
        self._power = power
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, self.STEPS)
        self._box = QDoubleSpinBox()
        self._box.setDecimals(decimals)
        self._box.setSuffix(suffix)
        self._box.setKeyboardTracking(False)
        self._box.setFixedWidth(112)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._slider, 1)
        layout.addWidget(self._box)
        self._slider.valueChanged.connect(self._from_slider)
        self._box.valueChanged.connect(self._from_box)
        self.set_range(low, high)
        self.set_value(value)

    def set_range(self, low: float, high: float) -> None:
        with QSignalBlocker(self._box):
            self._box.setRange(low, max(low, high))
            self._box.setSingleStep(max(10 ** -self._box.decimals(), (high - low) / 100.0))
        self._move_slider()

    def limits(self) -> tuple[float, float]:
        return self._box.minimum(), self._box.maximum()

    def value(self) -> float:
        return self._box.value()

    def set_value(self, value: float) -> None:
        """Change the value without reporting it."""
        with QSignalBlocker(self._box):
            self._box.setValue(value)
        self._move_slider()

    def _move_slider(self) -> None:
        low, high = self.limits()
        part = (self._box.value() - low) / (high - low) if high > low else 0.0
        with QSignalBlocker(self._slider):
            self._slider.setValue(round(part ** (1.0 / self._power) * self.STEPS))

    def _from_slider(self, position: int) -> None:
        low, high = self.limits()
        with QSignalBlocker(self._box):
            self._box.setValue(low + (high - low) * (position / self.STEPS) ** self._power)
        self.changed.emit(self._box.value())

    def _from_box(self, value: float) -> None:
        self._move_slider()
        self.changed.emit(value)


class CameraPanel(QGroupBox):
    devices_found = Signal(list)

    def __init__(self, title: str) -> None:
        super().__init__(title)
        self.config: dict[str, Any] = dict(DEFAULT_CONFIG)
        self.other: CameraPanel | None = None
        self._link: CameraLink | None = None
        self._closed_stream: tuple[str, float] = ("", 0.0)  # address and time of our last disconnected picture
        self._other_program = False  # it receives the video, this panel only changes settings
        self._phone_settings: dict[str, Any] = {}  # in use by the phone, while another program receives the video
        self._capabilities: dict[str, Any] = {}
        self._unsent: dict[str, Any] = {}
        self._shown = 0
        self._measured = 0.0
        self._phone_text = ""
        self.brightness = math.nan
        self.sharp = math.nan
        self._sharp_history: deque[tuple[float, float]] = deque(maxlen=60)
        self._auto: Any = None  # running auto ISO / focus, a generator that yields seconds to wait
        self._auto_due = 0.0
        self._build()
        self._load_widgets()
        self._send_timer = QTimer(self)
        self._send_timer.setSingleShot(True)
        self._send_timer.setInterval(60)
        self._send_timer.timeout.connect(self._send)
        self._tick_timer = QTimer(self)
        self._tick_timer.timeout.connect(self._tick)
        self._tick_timer.start(33)
        self.devices_found.connect(self._show_devices)

    # Building

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        source = QHBoxLayout()
        self._address = QComboBox()
        self._address.setEditable(True)
        self._address.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._address.lineEdit().editingFinished.connect(self._address_edited)
        self._address.lineEdit().setPlaceholderText("Phone address, for example 192.168.31.252, or usb")
        self._find_btn = QPushButton("Find USB")
        self._find_btn.clicked.connect(self.find_devices)
        self._connect_btn = QPushButton("Connect")
        self._connect_btn.setObjectName("primaryBtn")
        self._connect_btn.clicked.connect(self.toggle)
        source.addWidget(self._address, 1)
        source.addWidget(self._find_btn)
        source.addWidget(self._connect_btn)
        layout.addLayout(source)

        self._view = PictureView()
        layout.addWidget(self._view, 1)
        self._stats_lbl = QLabel(" ")
        self._stats_lbl.setStyleSheet("color: #a9b8cc;")
        layout.addWidget(self._stats_lbl)
        self._differs = QWidget()
        differs = QHBoxLayout(self._differs)
        differs.setContentsMargins(0, 0, 0, 0)
        self._differs_lbl = QLabel()
        self._differs_lbl.setWordWrap(True)
        self._differs_lbl.setStyleSheet("color: #fbbf24;")
        self._take_btn = QPushButton("Take from phone")
        self._take_btn.setToolTip("Show the values the phone uses now in this panel")
        self._take_btn.clicked.connect(self._take_phone_settings)
        self._push_btn = QPushButton("Send to phone")
        self._push_btn.setToolTip("Use the values of this panel on the phone, also for the other program")
        self._push_btn.clicked.connect(self._push_settings)
        differs.addWidget(self._differs_lbl, 1)
        differs.addWidget(self._take_btn)
        differs.addWidget(self._push_btn)
        self._differs.hide()
        layout.addWidget(self._differs)

        controls = QWidget()
        grid = QGridLayout(controls)
        grid.setContentsMargins(0, 0, 6, 0)
        grid.setColumnStretch(1, 1)
        self._grid = grid

        self._fps = self._combo("Frame rate", "fps")
        self._size = QComboBox()
        self._size.currentIndexChanged.connect(self._size_chosen)
        self._add("Resolution", self._size)
        self._exposure = self._row("Shutter", ValueRow(0.1, 33.0, 10.0, 2, " ms", 2.0), "exposure_ns",
                                   lambda ms: int(round(ms * 1e6)))
        self._exposure.setToolTip("Shorter means less motion blur and a darker picture. 2-5 ms suits fast moves.")
        self._iso = self._row("ISO", ValueRow(100, 3200, 3200, 0, "", 2.0), "iso", int)
        self._auto_iso_btn = QPushButton("Auto")
        self._auto_iso_btn.setToolTip("Find the ISO for a normal brightness at this shutter time, then keep it")
        self._auto_iso_btn.clicked.connect(lambda: self._start_auto(self._auto_iso()))
        grid.addWidget(self._auto_iso_btn, grid.rowCount() - 1, 2)
        self._focus = self._row("Focus", ValueRow(0.0, 10.0, 0.3, 2, " dpt", 2.5), "focus_distance", float)
        self._auto_focus_btn = QPushButton("Auto")
        self._auto_focus_btn.setToolTip("Try all distances and keep the sharpest one. Takes about 8 seconds;\n"
                                        "nothing should move in the middle of the picture.")
        self._auto_focus_btn.clicked.connect(lambda: self._start_auto(self._auto_focus()))
        grid.addWidget(self._auto_focus_btn, grid.rowCount() - 1, 2)
        self._focus_lbl = QLabel()
        self._focus_lbl.setStyleSheet("color: #94a3b8;")
        grid.addWidget(self._focus_lbl, grid.rowCount(), 1, 1, 2)

        self._zoom = self._row("Zoom", ValueRow(1.0, 10.0, 1.0, 2, "x", 2.0), "zoom", float)
        self._pan_x = self._row("Shift left/right", ValueRow(-1.0, 1.0, 0.0, 2, "", 1.0), "pan_x", float)
        self._pan_y = self._row("Shift up/down", ValueRow(-1.0, 1.0, 0.0, 2, "", 1.0), "pan_y", float)
        self._frame_hint = QLabel()
        self._frame_hint.setWordWrap(True)
        self._frame_hint.setStyleSheet("color: #fbbf24;")
        grid.addWidget(self._frame_hint, grid.rowCount(), 0, 1, 3)

        self._white = self._combo("White balance", "white_balance")
        self._white_lock = QCheckBox("Lock")
        self._white_lock.setToolTip("Keep the current automatic white balance")
        self._white_lock.toggled.connect(lambda on: self._set("white_balance_lock", int(on)))
        grid.addWidget(self._white_lock, grid.rowCount() - 1, 2)
        self._noise = self._combo("Noise reduction", "noise_reduction")
        self._edge = self._combo("Sharpening", "sharpening")

        self._bitrate = self._row("Bitrate", ValueRow(1.0, 60.0, 8.0, 0, " Mbit/s", 2.0), "bitrate",
                                  lambda mbit: int(mbit * 1e6))
        self._camera = self._combo("Lens", "camera_id")

        switches = QHBoxLayout()
        self._torch = QCheckBox("Phone light")
        self._torch.toggled.connect(lambda on: self._set("torch", int(on)))
        show_grid = QCheckBox("Grid")
        show_grid.toggled.connect(lambda on: setattr(self._view, "grid", on))
        magnify = QCheckBox("Magnify centre")
        magnify.setToolTip("4x view of the middle, for checking focus")
        magnify.toggled.connect(lambda on: setattr(self._view, "magnify", on))
        reset = QPushButton("Reset")
        reset.setToolTip("All settings back to the defaults")
        reset.clicked.connect(lambda: self.set_config(dict(DEFAULT_CONFIG)))
        copy = QPushButton("Copy URL")
        copy.setToolTip("Source address with these settings for --cam0 / --cam1")
        copy.clicked.connect(self._copy_url)
        for w in (self._torch, show_grid, magnify):
            switches.addWidget(w)
        switches.addStretch(1)
        switches.addWidget(reset)
        switches.addWidget(copy)
        grid.addLayout(switches, grid.rowCount(), 0, 1, 3)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(controls)
        scroll.setMinimumHeight(260)
        layout.addWidget(scroll, 1)

    def _add(self, label: str, widget: QWidget) -> None:
        row = self._grid.rowCount()
        self._grid.addWidget(QLabel(label), row, 0)
        self._grid.addWidget(widget, row, 1)

    def _row(self, label: str, row: ValueRow, key: str, convert: Callable[[float], Any]) -> ValueRow:
        row.changed.connect(lambda value: self._set(key, convert(value)))
        self._add(label, row)
        return row

    def _combo(self, label: str, key: str) -> QComboBox:
        combo = QComboBox()
        combo.currentIndexChanged.connect(lambda _i: self._set(key, combo.currentData()))
        self._add(label, combo)
        return combo

    # Settings

    def address(self) -> str:
        data = self._address.currentData()
        text = self._address.currentText().strip()
        return data if data and text == self._address.itemText(self._address.currentIndex()) else text

    def set_address(self, address: str) -> None:
        self._address.setCurrentIndex(-1)
        self._address.setEditText(address)

    def split_url(self) -> str:
        """Turn a pasted twincam:// URL into address and settings; ValueError if the address cannot be used."""
        address, settings = split_address(self.address())
        if address != self.address():
            self.set_address(address)
        if settings:
            self.set_config(settings)
        return address

    def _address_edited(self) -> None:
        if self.address():
            try:
                self.split_url()
            except ValueError as exc:
                self._stats_lbl.setText(str(exc))

    def settings(self) -> dict[str, Any]:
        """Settings to store or copy, without the trial values of a running auto focus."""
        self._cancel_auto()
        return dict(self.config)

    def set_config(self, config: dict[str, Any]) -> None:
        """Replace all settings; only the ones that really changed go to the phone."""
        before = self.settings()
        self.config = {**DEFAULT_CONFIG, **{k: v for k, v in config.items() if k in DEFAULT_CONFIG}}
        self._load_widgets()
        changes = {k: v for k, v in self.config.items() if v != before[k]}
        if changes:
            self._unsent.update(changes)
            self._send_soon()

    def _set(self, key: str, value: Any) -> None:
        if value is None or self.config[key] == value:
            return
        old = self.config[key]
        self.config[key] = value
        self._unsent[key] = value
        if key == "fps":
            exposure_ns = self.config["exposure_ns"]
            self._limit_exposure()
            if self.config["exposure_ns"] != exposure_ns:
                self._unsent["exposure_ns"] = self.config["exposure_ns"]
            if self.config["bitrate"] == default_bitrate(old):
                self._bitrate.set_value(default_bitrate(value) / 1e6)
                self.config["bitrate"] = self._unsent["bitrate"] = default_bitrate(value)
        self._update_hints()
        self._send_soon()

    def _adjust(self, key: str, value: Any) -> None:
        """Change a setting without the user; another program that uses the camera keeps its own value."""
        self.config[key] = value
        self._unsent.pop(key, None)
        if self._link is not None:
            self._link.apply({key: value}, by_user=False)
        self._update_hints()

    def _send_soon(self) -> None:
        if not self._send_timer.isActive():  # restarting it would send nothing while a slider moves
            self._send_timer.start()

    def _send(self) -> None:
        if self._link is not None and self._unsent:
            self._link.apply(self._unsent)
        self._unsent = {}

    def _limit_exposure(self) -> None:
        """The shutter cannot stay open longer than one frame lasts."""
        fps = int(self.config["fps"])
        low, high = self._capabilities.get("exposure_ns") or (100_000, 1_000_000_000)
        # 60 FPS may be made from 120, so stay below the period of the faster rate.
        period_ns = 1e9 / (120 if fps == 60 else fps) * (0.96 if fps > 30 else 0.99)
        self._exposure.set_range(low / 1e6, min(high, period_ns) / 1e6)
        exposure_ns = int(round(self._exposure.value() * 1e6))
        if abs(exposure_ns - self.config["exposure_ns"]) > 5_000:  # less is only the rounding of the number box
            self.config["exposure_ns"] = exposure_ns

    def _load_widgets(self) -> None:
        cap = self._capabilities
        c = self.config
        with QSignalBlocker(self._white_lock), QSignalBlocker(self._torch):
            self._white_lock.setChecked(bool(c["white_balance_lock"]))
            self._torch.setChecked(bool(c["torch"]))
        self._torch.setEnabled(bool(cap.get("torch", True)))
        self._exposure.set_range(0.001, 1000.0)
        self._exposure.set_value(c["exposure_ns"] / 1e6)
        self._limit_exposure()
        iso = cap.get("iso") or (100, 12800)
        c["iso"] = min(iso[1], max(iso[0], c["iso"]))
        for row, limits, value in (
            (self._iso, iso, c["iso"]),
            (self._focus, (0.0, cap.get("focus_max", 10.0)), c["focus_distance"]),
            (self._zoom, (1.0, cap.get("zoom_max", 10.0)), c["zoom"]),
            (self._pan_x, (-1.0, 1.0), c["pan_x"]),
            (self._pan_y, (-1.0, 1.0), c["pan_y"]),
            (self._bitrate, (1.0, 60.0), c["bitrate"] / 1e6),
        ):
            row.set_range(*limits)
            row.set_value(value)
        for row in (self._pan_x, self._pan_y):
            row.setEnabled(bool(cap.get("pan", True)))
        self._fill(self._white, {k: v for k, v in WHITE_BALANCE.items()
                                 if k in cap.get("white_balance", WHITE_BALANCE)}, c["white_balance"])
        for combo, key in ((self._noise, "noise_reduction"), (self._edge, "sharpening")):
            modes = cap.get(key) or PROCESSING
            self._fill(combo, {k: v for k, v in PROCESSING.items() if k in modes}, c[key])
        sizes = cap.get("sizes") or [{"width": 1280, "height": 720, "fps": [30, 60, 120]}]
        self._fill(self._size, {(s["width"], s["height"]): f"{s['width']} x {s['height']}" for s in sizes},
                   (c["width"], c["height"]))
        self._fill_rates()
        lenses = cap.get("cameras") or [{"id": "0", "facing": "back", "focal_length": 0.0}]
        self._fill(self._camera, {x["id"]: f"{x['id']}: {x['facing']}, {x['focal_length']:.2f} mm" for x in lenses},
                   c["camera_id"])
        self._update_hints()

    @staticmethod
    def _fill(combo: QComboBox, items: dict[Any, str], current: Any) -> None:
        with QSignalBlocker(combo):
            combo.clear()
            for data, text in items.items():
                combo.addItem(text, data)
            if current not in items:
                combo.addItem(f"{current} (not supported)", current)
            combo.setCurrentIndex(next(i for i in range(combo.count()) if combo.itemData(i) == current))

    def _fill_rates(self) -> None:
        size = (self.config["width"], self.config["height"])
        rates = next((s["fps"] for s in self._capabilities.get("sizes", [])
                      if (s["width"], s["height"]) == size), [30, 60, 120])
        self._fill(self._fps, {r: f"{r} FPS" for r in rates}, self.config["fps"])

    def _size_chosen(self, _index: int) -> None:
        size = self._size.currentData()
        if size is None:
            return
        self._set("width", int(size[0]))
        self._set("height", int(size[1]))
        rates = next((s["fps"] for s in self._capabilities.get("sizes", [])
                      if (s["width"], s["height"]) == tuple(size)), None)
        if rates and self.config["fps"] not in rates:
            self._set("fps", rates[0])
        self._fill_rates()

    def _update_hints(self) -> None:
        focus = float(self.config["focus_distance"])
        distance = "infinity" if focus < 0.02 else f"{1.0 / focus:.1f} m"
        self._focus_lbl.setText(f"Focused at about {distance}")
        changed = self.config["zoom"] != 1.0 or self.config["pan_x"] or self.config["pan_y"]
        self._frame_hint.setText(
            "Zoom, shift, resolution and lens change the calibration: repeat mono, stereo and T-pose after changing them."
            if changed else ""
        )
        self._frame_hint.setVisible(bool(changed))

    def url(self) -> str:
        return build_twincam_url(self.split_url(), self.settings())

    def _copy_url(self) -> None:
        try:
            QApplication.clipboard().setText(self.url())
        except ValueError as exc:
            self._stats_lbl.setText(str(exc))
            return
        self._stats_lbl.setText("URL copied")

    # Connection

    def find_devices(self) -> None:
        self._find_btn.setEnabled(False)

        def search() -> None:
            try:
                found: list[Any] = twincam_usb.list_devices()
            except twincam_usb.UsbError as exc:
                found = [str(exc)]
            self.devices_found.emit(found)

        threading.Thread(target=search, daemon=True).start()

    def _show_devices(self, found: list[Any]) -> None:
        self._find_btn.setEnabled(self._link is None)
        problems = [x for x in found if isinstance(x, str)]
        connected = [x for x in found if not isinstance(x, str)]
        taken = self.other.address() if self.other is not None else ""
        phones = [x for x in connected
                  if taken != f"usb/{x[0]}" and not (len(connected) == 1 and same_phone(taken, f"usb/{x[0]}"))]
        text = self.address()
        self._address.clear()
        for serial, state, model in phones:
            note = "" if state == "device" else " - allow USB debugging on the phone"
            self._address.addItem(f"USB: {model} ({serial}){note}", f"usb/{serial}")
        if phones and not text:
            self._address.setCurrentIndex(0)
        else:
            self.set_address(text)
        if len(phones) > 1 or (phones and text):
            self._address.showPopup()
        if not phones:
            none_left = "The only phone on USB is already used by the other camera"
            self._stats_lbl.setText(
                problems[0] if problems else none_left if connected else "No phone is connected by USB"
            )

    def toggle(self) -> None:
        if self._link is not None:
            self.disconnect_camera()
            return
        try:
            address = self.split_url()
        except ValueError as exc:
            self._view.show_text(str(exc))
            return
        if self.other is not None and self.other._link is not None and same_phone(address, self.other.address()):
            self._view.show_text("The other camera already uses this phone. Choose another one with Find USB "
                                 "or enter its address.")
            return
        self._unsent = {}
        closed_address, closed_at = self._closed_stream
        own_stream_ends = closed_at + OWN_STREAM_ENDS_S if address == closed_address else 0.0
        self._link = CameraLink(address, self.config, own_stream_ends)
        self._link.state.connect(self._state_changed)
        self._link.capabilities.connect(self._capabilities_received)
        self._link.phone.connect(self._phone_status)
        self._link.start()
        self._connect_btn.setText("Disconnect")
        self._address.setEnabled(False)  # settings of a URL typed now would go to the connected phone
        self._find_btn.setEnabled(False)

    def disconnect_camera(self, wait: bool = False) -> None:
        self._cancel_auto()
        link, self._link = self._link, None
        if link is not None:
            if link.latest() is not None:
                self._closed_stream = (link.address, time.perf_counter())
            for signal in (link.state, link.capabilities, link.phone):
                signal.disconnect()
            link.close(wait)
        self._connect_btn.setText("Connect")
        self._address.setEnabled(True)
        self._find_btn.setEnabled(True)
        self._other_program = False
        self._show_differences({})
        self._stats_lbl.setText(" ")
        self._view.show_text("Not connected")

    def _state_changed(self, kind: str, text: str) -> None:
        self._other_program = kind == "control"
        if not self._other_program:
            self._show_differences({})
        if kind != "live":
            self._view.show_text(text)
            self._stats_lbl.setText(self._phone_text or " ")

    def _capabilities_received(self, capabilities: dict[str, Any]) -> None:
        self._capabilities = capabilities
        before = dict(self.config)
        self._load_widgets()
        for key in ("exposure_ns", "iso"):
            if self.config[key] != before[key]:
                self._adjust(key, self.config[key])

    def _phone_status(self, status: dict[str, Any]) -> None:
        parts = [str(status.get("model", ""))]
        if "battery" in status:
            parts.append(f"battery {status['battery']}%, {status.get('temperature', 0):.0f} °C")
        self._phone_text = " · ".join(p for p in parts if p)
        if self._other_program and not self._unsent:
            self._show_differences(status.get("settings", {}))

    def _show_differences(self, used: dict[str, Any]) -> None:
        """Compare with the settings that the phone uses for another program."""
        self._phone_settings = used
        differs = phone_differences(self.config, used)
        self._differs.setVisible(bool(differs))
        self._push_btn.setEnabled(bool(differs.keys() - RESTART_KEYS))
        self._differs_lbl.setText("The phone uses " + ", ".join(
            f"{SETTING_NAMES[k]} {setting_text(k, v)} (here {setting_text(k, self.config[k])})"
            for k, v in differs.items()
        ))

    def _take_phone_settings(self) -> None:
        differs = phone_differences(self.config, self._phone_settings)
        if "fps" in differs:
            differs["bitrate"] = self._phone_settings.get("bitrate", self.config["bitrate"])
        self.config.update(differs)
        self._load_widgets()
        for key in differs:
            self._adjust(key, self.config[key])
        self._show_differences(self._phone_settings)

    def _push_settings(self) -> None:
        differs = phone_differences(self.config, self._phone_settings)
        self._unsent.update({k: self.config[k] for k in differs if k not in RESTART_KEYS})
        self._send_soon()

    def _tick(self) -> None:
        link = self._link
        latest = link.latest() if link is not None else None
        if link is None or latest is None:
            self._cancel_auto()
            return
        number, image = latest
        if number == self._shown:
            return
        self._shown = number
        self._view.show_frame(image)
        now = time.perf_counter()
        if now - self._measured > 0.1:
            self._measured = now
            gray = cv2.cvtColor(image[::2, ::2], cv2.COLOR_BGR2GRAY)
            self.brightness = float(gray.mean())
            self.sharp = sharpness(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            self._sharp_history.append((now, self.sharp))
            s = link.stats
            self._stats_lbl.setText(
                f"{link.fps():.1f} FPS · delay {s.get('latency_ms', math.nan):.0f} ms · lost {s.get('lost', 0)} · "
                f"brightness {self.brightness:.0f} · sharpness {self.sharp:.0f} · {self._phone_text}"
            )
        if self._auto is not None and now >= self._auto_due:
            try:
                self._auto_due = now + next(self._auto)
            except StopIteration:
                self._auto = None

    # Automatic ISO and focus, measured on the picture so that they work the same on every phone

    def _cancel_auto(self) -> None:
        steps, self._auto = self._auto, None
        if steps is not None:
            steps.close()

    def _start_auto(self, steps: Any) -> None:
        self._cancel_auto()
        if self._link is not None and self._link.latest() is not None:
            self._auto = steps
            self._auto_due = 0.0

    def _auto_iso(self) -> Any:
        low, high = (int(v) for v in self._iso.limits())
        for _ in range(8):
            iso = next_iso(self.config["iso"], self.brightness, (low, high))
            if abs(iso - self.config["iso"]) < 0.06 * self.config["iso"]:
                return
            self._iso.set_value(iso)
            self._adjust("iso", iso)
            yield 0.6

    def _auto_focus(self) -> Any:
        tried: dict[float, float] = {}
        best = float(self.config["focus_distance"])  # stays if the search is cancelled
        limit = self._focus.limits()[1]

        def measure(value: float) -> Any:
            self._focus.set_value(value)
            self._adjust("focus_distance", value)
            yield 0.45  # the lens has to move and the frames on their way have to arrive
            since = time.perf_counter() - 0.05
            yield 0.2
            recent = [s for t, s in self._sharp_history if t >= since]
            if recent:
                tried[value] = float(np.median(recent))

        try:
            for value in FOCUS_STEPS:
                if value <= limit:
                    yield from measure(value)
            if tried:
                for value in refine_focus(tried):
                    yield from measure(value)
                best = max(tried, key=tried.__getitem__)
        finally:
            self._focus.set_value(best)
            self._adjust("focus_distance", best)


class ControlWindow(QMainWindow):
    def __init__(self, path: Path = PROFILES_PATH) -> None:
        super().__init__()
        self.setWindowTitle("TwinCam Control")
        self.setStyleSheet(STYLE)
        self.resize(1480, 960)
        self._path = path
        self._data = load_profiles(path)

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Profile:"))
        self._profile = QComboBox()
        self._profile.setMinimumWidth(180)
        bar.addWidget(self._profile)
        for text, action in (("Save", self.save), ("Save as...", self._save_as), ("Delete", self._delete)):
            button = QPushButton(text)
            button.clicked.connect(lambda _checked=False, run=action: run())
            bar.addWidget(button)
        bar.addStretch(1)
        for text, source, target in (("Copy A to B", "a", "b"), ("Copy B to A", "b", "a")):
            button = QPushButton(text)
            button.setToolTip("Copy the settings, but not the address and the lens")
            button.clicked.connect(lambda _checked=False, s=source, t=target: self._copy(s, t))
            bar.addWidget(button)
        layout.addLayout(bar)

        cameras = QHBoxLayout()
        self.panels = {side: CameraPanel(title) for side, title in SIDES}
        for panel in self.panels.values():
            cameras.addWidget(panel, 1)
        self.panels["a"].other, self.panels["b"].other = self.panels["b"], self.panels["a"]
        layout.addLayout(cameras, 1)
        WheelGuard(root)
        self._fill_profiles()
        self._load(self._profile.currentText())
        self._profile.currentTextChanged.connect(self._profile_chosen)

    def _fill_profiles(self) -> None:
        with QSignalBlocker(self._profile):
            self._profile.clear()
            self._profile.addItems(sorted(self._data["profiles"]))
            self._profile.setCurrentText(self._data["active"])

    def _profile_chosen(self, name: str) -> None:
        self._store()  # changes are kept, as when the window closes
        self._load(name)
        save_profiles(self._data, self._path)

    def _load(self, name: str) -> None:
        profile = self._data["profiles"].get(name)
        if profile is None:
            return
        self._data["active"] = name
        for side, panel in self.panels.items():
            camera = profile.get(side) or {}
            address = camera.get("address", "")
            if address != panel.address():
                panel.disconnect_camera()
                panel.set_address(address)
            panel.set_config(camera.get("settings", {}))

    def _reread(self) -> None:
        """Take over profiles that another window has saved."""
        self._data["profiles"] = (read_profiles(self._path) or self._data)["profiles"]

    def _store(self) -> None:
        """Put both panels into the active profile."""
        problems = []
        profile = {}
        for (side, title), panel in zip(SIDES, self.panels.values()):
            if panel.address():
                try:
                    panel.split_url()
                except ValueError as exc:  # keep the text, the user may be in the middle of typing it
                    problems.append(f"{title}: {exc}")
            profile[side] = {"address": panel.address(), "settings": panel.settings()}
        if same_phone(profile["a"]["address"], profile["b"]["address"]):
            problems.append("Camera A and Camera B are the same phone; tracking needs two")
        self.statusBar().showMessage("; ".join(problems), 15_000)
        self._reread()
        self._data["profiles"][self._data["active"]] = profile

    def save(self) -> None:
        self._store()
        save_profiles(self._data, self._path)

    def _save_as(self) -> None:
        name, ok = QInputDialog.getText(self, "Save profile", "Profile name:")
        name = name.strip()
        if ok and name:
            self._reread()
            if name in self._data["profiles"] and name != self._data["active"] and QMessageBox.question(
                self, "TwinCam Control", f"Replace the profile {name}?"
            ) != QMessageBox.StandardButton.Yes:
                return
            self._data["active"] = name
            self.save()
            self._fill_profiles()

    def _delete(self) -> None:
        name = self._data["active"]
        self._reread()
        if len(self._data["profiles"]) < 2:
            QMessageBox.information(self, "TwinCam Control", "The last profile cannot be deleted.")
            return
        if QMessageBox.question(self, "TwinCam Control", f"Delete the profile {name}?") != QMessageBox.StandardButton.Yes:
            return
        self._data["profiles"].pop(name, None)
        self._data["active"] = sorted(self._data["profiles"])[0]
        save_profiles(self._data, self._path)
        self._fill_profiles()
        self._load(self._data["active"])

    def _copy(self, source: str, target: str) -> None:
        settings = self.panels[source].settings()
        settings["camera_id"] = self.panels[target].config["camera_id"]
        self.panels[target].set_config(settings)

    def bring_to_front(self) -> None:
        self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, event: Any) -> None:  # noqa: N802
        self.save()
        for panel in self.panels.values():
            panel.disconnect_camera(wait=True)
        super().closeEvent(event)


def instance_name(path: Path = PROFILES_PATH) -> str:
    return "TwinCamControl-" + hashlib.sha1(str(path).lower().encode("utf-8")).hexdigest()[:16]


def only_instance(name: str) -> QLockFile | None:
    """Lock to hold while the window is open; None if another process has it, even one that is still starting."""
    lock = QLockFile(QDir.temp().filePath(f"{name}.lock"))
    lock.setStaleLockTime(0)  # it stays valid for as long as that process runs
    return lock if lock.tryLock(0) or lock.error() != QLockFile.LockError.LockFailedError else None


def show_running_window(name: str) -> bool:
    """Ask a window that is already open to come to the front; False if there is none."""
    connection = QLocalSocket()
    connection.connectToServer(name)
    return connection.waitForConnected(500)


def listen_for_next_start(window: ControlWindow, name: str) -> QLocalServer:
    server = QLocalServer(window)
    server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)

    def started_again() -> None:
        server.nextPendingConnection().deleteLater()
        window.bring_to_front()

    server.newConnection.connect(started_again)
    QLocalServer.removeServer(name)  # left over after a crash on Linux
    server.listen(name)
    return server


def main() -> int:
    app = QApplication(sys.argv)
    lock = only_instance(instance_name())
    if lock is None:  # two windows would fight over the phones and the profile file
        show_running_window(instance_name())
        return 0
    window = ControlWindow()
    listen_for_next_start(window, instance_name())
    window.show()
    result = app.exec()
    lock.unlock()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
