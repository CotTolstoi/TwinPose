"""TwinPose — PySide6 desktop launcher for dual-camera optical Full-Body Tracking.

Provides a unified UI for:
- Selecting Cam A / Cam B sources (IP Webcam URLs or local camera indices)
- Running Mono, Delay/Sync, and Stereo calibration tools
- Launching Stage 2 tracking to SteamVR (SlimeVR pipe), Blender Preview, or VRChat OSC
- Launching the Blender 3D FBT viewer and auditing/switching SteamVR modes
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
import tempfile
import tomllib
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

APP_NAME = "TwinPose"
APP_VERSION = "0.1.1"
REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "twinpose_config.json"
STOP_FILE = Path(tempfile.gettempdir()) / f"twinpose_stop_{os.getpid()}"  # asks the tracker to finish cleanly
MAX_CALIBRATION_ERROR_PX = 10.0

OUTPUT_MODES: tuple[tuple[str, str], ...] = (
    ("steamvr", "SteamVR (SlimeVR Pipe)"),
    ("blender_dry", "Blender Preview (Dry-Run)"),
    ("steamvr_blender", "SteamVR + Blender Preview"),
    ("osc", "VRChat OSC Only"),
)

CAMERA_SOURCE_TYPES: tuple[tuple[str, str], ...] = (
    ("ip", "IP (URL)"),
    ("local", "Standard (List)"),
)
DEFAULT_LOCAL_CAMERAS: list[tuple[int, str]] = [(i, f"Camera {i}") for i in range(8)]
ROTATION_CHOICES: tuple[str, ...] = ("none", "90cw", "90ccw", "180")
PROFILE_CHOICES: tuple[str, ...] = ("3pt", "6pt", "8pt")
POSE_MODE_CHOICES: tuple[str, ...] = ("lightweight", "light", "balanced", "performance")
SMOOTH_CHOICES: tuple[str, ...] = ("snappy", "balanced", "smooth")
STEAMVR_MODES: tuple[str, ...] = (
    "audit",
    "driver4vr_slimevr",
    "slimevr",
    "driver4vr",
    "emulator",
    "restore",
)


@dataclass
class LauncherConfig:
    """Persisted user configuration for TwinPose Launcher."""

    cam_a: str = ""
    cam_b: str = ""
    cam_a_type: str = "ip"
    cam_b_type: str = "ip"
    cam_a_ip: str = ""
    cam_b_ip: str = ""
    cam_a_local_index: int = 0
    cam_b_local_index: int = 1
    cam_a_rotate: str = "none"
    cam_b_rotate: str = "none"
    cam_a_delay_ms: float = 8.0
    max_sync_err_ms: float = 40.0

    # Calibration parameters
    mono_min_corners: int = 6
    mono_target_samples: int = 25
    stereo_min_common_corners: int = 4
    stereo_max_sync_err_ms: float = 50.0
    stereo_target_pairs: int = 20
    sync_flashes: int = 25

    # Tracking & output parameters
    output_mode: str = "steamvr"
    profile: str = "3pt"
    pose_mode: str = "balanced"
    smooth_preset: str = "balanced"
    roi_pad: float = 0.30
    roi_min_joints: int = 6
    redetect_interval: int = 0
    min_score: float = 0.35
    max_reproj_px: float = 12.0
    max_jump_m: float = 0.45
    max_hold_ms: float = 150.0
    bone_length_tol: float = 0.08
    sole_offset_mm: float = 20.0
    steamvr_pipe: str = r"\\.\pipe\SlimeVRDriver"
    osc_port: int = 9000
    blender_host: str = "127.0.0.1"
    blender_port: int = 9870
    blender_exe: str = ""

    osc_gestures: bool = True
    safe_hotkeys: bool = True
    no_beep: bool = False
    web_remote: bool = False
    allow_cpu: bool = False
    record_video: bool = False
    replay_video_dir: str = ""

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG_PATH) -> "LauncherConfig":
        if not path.is_file():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        cfg = cls(**filtered)
        if "cam_a_type" not in raw and "cam_a" in raw:
            if str(cfg.cam_a).strip().isdigit():
                cfg.cam_a_type = "local"
                cfg.cam_a_local_index = int(str(cfg.cam_a).strip())
            else:
                cfg.cam_a_type = "ip"
                cfg.cam_a_ip = str(cfg.cam_a).strip()
        if "cam_b_type" not in raw and "cam_b" in raw:
            if str(cfg.cam_b).strip().isdigit():
                cfg.cam_b_type = "local"
                cfg.cam_b_local_index = int(str(cfg.cam_b).strip())
            else:
                cfg.cam_b_type = "ip"
                cfg.cam_b_ip = str(cfg.cam_b).strip()
        return cfg

    def save(self, path: Path = DEFAULT_CONFIG_PATH) -> None:
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")


_LOCAL_CAM_RE = re.compile(r"index=(\d+)\s*->\s*OK\s*\(([^)]+)\)")


def parse_local_cameras_output(stdout_text: str) -> list[tuple[int, str]]:
    """Parse `cam_sync_probe.py --list` output into (index, label) tuples."""
    cameras: list[tuple[int, str]] = []
    seen: set[int] = set()
    for match in _LOCAL_CAM_RE.finditer(stdout_text):
        idx = int(match.group(1))
        if idx in seen:
            continue
        seen.add(idx)
        details = match.group(2).strip()
        cameras.append((idx, f"Camera {idx} ({details})"))
    return cameras


def build_mono_command(
    cfg: LauncherConfig,
    cam: str,
    python_exe: str = sys.executable,
) -> list[str]:
    if cam not in ("a", "b"):
        raise ValueError(f"Unsupported camera key: {cam!r}")
    source = cfg.cam_a.strip() if cam == "a" else cfg.cam_b.strip()
    cmd = [
        python_exe,
        "calibrate_stereo.py",
        "mono",
        "--cam",
        cam,
        "--out",
        "intrinsics.json",
        "--min-corners",
        str(int(cfg.mono_min_corners)),
        "--target-samples",
        str(int(cfg.mono_target_samples)),
    ]
    if source:
        cmd.extend(["--source", source])
    return cmd


def build_stereo_command(
    cfg: LauncherConfig,
    python_exe: str = sys.executable,
) -> list[str]:
    cmd = [
        python_exe,
        "calibrate_stereo.py",
        "stereo",
        "--intrinsics",
        "intrinsics.json",
        "--out",
        "calibration.toml",
        "--cam-a-delay-ms",
        f"{cfg.cam_a_delay_ms:.2f}",
        "--max-sync-err-ms",
        f"{cfg.stereo_max_sync_err_ms:.2f}",
        "--min-common-corners",
        str(int(cfg.stereo_min_common_corners)),
        "--target-pairs",
        str(int(cfg.stereo_target_pairs)),
    ]
    if cfg.cam_a.strip():
        cmd.extend(["--cam0", cfg.cam_a.strip()])
    if cfg.cam_b.strip():
        cmd.extend(["--cam1", cfg.cam_b.strip()])
    return cmd


def build_sync_probe_command(
    cfg: LauncherConfig,
    python_exe: str = sys.executable,
    list_only: bool = False,
) -> list[str]:
    if list_only:
        return [python_exe, "cam_sync_probe.py", "--list"]
    cmd = [
        python_exe,
        "cam_sync_probe.py",
        "--flashes",
        str(int(cfg.sync_flashes)),
        "--out-dir",
        "cam_sync_out",
    ]
    if cfg.cam_a.strip():
        cmd.extend(["--cam-a", cfg.cam_a.strip()])
    if cfg.cam_b.strip():
        cmd.extend(["--cam-b", cfg.cam_b.strip()])
    return cmd


def build_tracking_command(
    cfg: LauncherConfig,
    python_exe: str = sys.executable,
) -> list[str]:
    tracker_backend = "osc" if cfg.output_mode == "osc" else "steamvr"
    replay_dir = cfg.replay_video_dir.strip()
    cmd = [
        python_exe,
        "run_stage2_fbt.py",
    ]
    if replay_dir:
        cmd.extend(["--replay-video-dir", replay_dir])
    else:
        cmd.extend(
            [
                "--calibration",
                "calibration.toml",
                "--alignment",
                "tpose_alignment.json",
            ]
        )
    cmd.extend(
        [
            "--cam-a-delay-ms",
            f"{cfg.cam_a_delay_ms:.2f}",
            "--max-sync-err-ms",
            f"{cfg.max_sync_err_ms:.2f}",
            "--cam-a-rotate",
            cfg.cam_a_rotate,
            "--cam-b-rotate",
            cfg.cam_b_rotate,
            "--min-score",
            f"{cfg.min_score:.2f}",
            "--max-reproj-px",
            f"{cfg.max_reproj_px:.2f}",
            "--mode",
            cfg.pose_mode,
            "--sync-mode",
            "fresh_a",
            "--roi-pad",
            f"{cfg.roi_pad:.2f}",
            "--roi-min-joints",
            str(int(cfg.roi_min_joints)),
            "--redetect-interval",
            str(int(cfg.redetect_interval)),
            "--profile",
            cfg.profile,
            "--smooth-preset",
            cfg.smooth_preset,
            "--head-align",
            "pulse",
            "--tracker-backend",
            tracker_backend,
            "--steamvr-pipe",
            cfg.steamvr_pipe,
            "--osc-port",
            str(int(cfg.osc_port)),
            "--sole-offset-mm",
            f"{cfg.sole_offset_mm:.1f}",
            "--max-jump-m",
            f"{cfg.max_jump_m:.2f}",
            "--max-hold-ms",
            f"{cfg.max_hold_ms:.1f}",
            "--bone-length-tol",
            f"{cfg.bone_length_tol:.2f}",
            "--stop-file",
            str(STOP_FILE),
        ]
    )

    if not replay_dir:
        if cfg.cam_a.strip():
            cmd.extend(["--cam0", cfg.cam_a.strip()])
        if cfg.cam_b.strip():
            cmd.extend(["--cam1", cfg.cam_b.strip()])
        if cfg.record_video:
            session_dir = datetime.now().strftime("recordings/session_%Y%m%d_%H%M%S")
            cmd.extend(["--record-video-dir", session_dir])

    if cfg.output_mode == "blender_dry":
        cmd.extend(
            [
                "--dry-run",
                "--blender-preview",
                "--blender-host",
                cfg.blender_host,
                "--blender-port",
                str(int(cfg.blender_port)),
            ]
        )
    elif cfg.output_mode == "steamvr_blender":
        cmd.extend(
            [
                "--blender-preview",
                "--blender-host",
                cfg.blender_host,
                "--blender-port",
                str(int(cfg.blender_port)),
            ]
        )

    cmd.append("--osc-gestures" if cfg.osc_gestures else "--no-osc-gestures")
    if cfg.safe_hotkeys:
        cmd.append("--safe-hotkeys")
    if cfg.no_beep:
        cmd.append("--no-beep")
    if cfg.web_remote:
        cmd.append("--web-remote")
    if cfg.allow_cpu:
        cmd.append("--allow-cpu")

    return cmd


def build_blender_command(cfg: LauncherConfig, repo_root: Path = REPO_ROOT) -> list[str]:
    exe = cfg.blender_exe.strip() or "blender"
    script_path = str(repo_root / "tools" / "blender_fbt_viewer.py")
    return [exe, "--python", script_path]


def build_steamvr_mode_command(mode: str) -> list[str]:
    if mode not in STEAMVR_MODES:
        raise ValueError(f"Unsupported SteamVR mode: {mode!r}")
    return [
        "powershell",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        "steamvr_mode.ps1",
        "-Mode",
        mode,
    ]


def check_preflight_status(repo_root: Path = REPO_ROOT) -> dict[str, bool]:
    """Check key local calibration files and SlimeVR Named Pipe availability."""
    pipe_active = False
    if os.name == "nt":
        try:
            pipe_active = any(
                name.lower().startswith("slimevr") for name in os.listdir(r"\\.\pipe")
            )
        except OSError:
            pipe_active = False

    return {
        "intrinsics": (repo_root / "intrinsics.json").is_file(),
        "calibration": (repo_root / "calibration.toml").is_file(),
        "alignment": (repo_root / "tpose_alignment.json").is_file(),
        "slimevr_pipe": pipe_active,
    }


def high_calibration_error_px(path: Path) -> float | None:
    """Reprojection error stored in a calibration.toml when it is too high to track well, otherwise None."""
    try:
        metadata = tomllib.loads(path.read_text(encoding="utf-8")).get("metadata")
    except (OSError, ValueError):
        return None
    error_px = metadata.get("reprojection_error_px") if isinstance(metadata, dict) else None
    return float(error_px) if isinstance(error_px, (int, float)) and error_px > MAX_CALIBRATION_ERROR_PX else None


def same_camera(cam_a: str, cam_b: str) -> bool:
    """True when both sources lead to one camera. One phone by Wi-Fi and by USB at once is not recognised."""
    cam_a, cam_b = cam_a.strip(), cam_b.strip()
    if not all(cam.lower().startswith("twincam://") for cam in (cam_a, cam_b)):
        return bool(cam_a) and cam_a == cam_b
    from tracker_stage1.twincam import parse_twincam_url, usb_serial  # OpenCV loads slowly

    try:
        address_a, address_b = parse_twincam_url(cam_a)[:2], parse_twincam_url(cam_b)[:2]
    except ValueError:
        return False  # the tracker explains what is wrong with the address
    serial_a, serial_b = usb_serial(cam_a), usb_serial(cam_b)
    if serial_a is None or serial_b is None:
        return address_a == address_b
    return serial_a == serial_b or not serial_a or not serial_b  # no serial means "the only phone connected"


def read_measured_delay_ms(repo_root: Path = REPO_ROOT) -> float | None:
    """Read median b-a offset from cam_sync_out/sync_report.json if present."""
    report_path = repo_root / "cam_sync_out" / "sync_report.json"
    if not report_path.is_file():
        return None
    try:
        data: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    for candidate in (
        data.get("recommended_cam_a_delay_ms"),
        (data.get("relative_offset_b_minus_a_ms") or {}).get("p50"),
        (data.get("offset_ms") or {}).get("p50"),
    ):
        if isinstance(candidate, (int, float)):
            return round(float(candidate), 2)
    return None


DARK_QSS = """
QMainWindow, QWidget {
    background-color: #14171c;
    color: #e6ebf2;
    font-family: "Segoe UI", sans-serif;
    font-size: 13px;
}
QGroupBox {
    border: 1px solid #2a313c;
    border-radius: 8px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #a9b8cc;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #1d222a;
    border: 1px solid #303947;
    border-radius: 5px;
    padding: 5px 8px;
    color: #eef3f9;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #4da3ff;
}
QPushButton {
    background-color: #252c37;
    border: 1px solid #364152;
    border-radius: 6px;
    padding: 7px 12px;
    color: #eef3f9;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #2f3846;
}
QPushButton:disabled {
    background-color: #1a1e25;
    color: #677282;
    border-color: #252b34;
}
QPushButton#primaryBtn {
    background-color: #2563eb;
    border-color: #3b82f6;
    color: #ffffff;
    font-weight: 600;
    padding: 9px 18px;
}
QPushButton#primaryBtn:hover {
    background-color: #1d4ed8;
}
QPushButton#stopBtn {
    background-color: #b91c1c;
    border-color: #dc2626;
    color: #ffffff;
    font-weight: 600;
    padding: 9px 16px;
}
QPushButton#stopBtn:hover {
    background-color: #991b1b;
}
QPlainTextEdit {
    background-color: #0e1116;
    border: 1px solid #262d38;
    border-radius: 6px;
    color: #cbd5e1;
}
QLabel#titleLabel {
    font-size: 20px;
    font-weight: 700;
    color: #ffffff;
}
QLabel#badgeLabel {
    background-color: #1e293b;
    color: #93c5fd;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 2px 9px;
    font-size: 11px;
    font-weight: 600;
}
QFrame#statusChipOk {
    background-color: #132a1e;
    border: 1px solid #1f5c3a;
    border-radius: 6px;
}
QFrame#statusChipWarn {
    background-color: #2d2113;
    border: 1px solid #6b4c1e;
    border-radius: 6px;
}
"""


class StatusChip(QFrame):
    """Compact preflight status indicator chip."""

    def __init__(self, label: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._base_label = label
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 5, 10, 5)
        self._text = QLabel(f"{label}: --")
        layout.addWidget(self._text)
        self.set_ok(False)

    def set_ok(self, ok: bool, detail: str | None = None) -> None:
        self.setObjectName("statusChipOk" if ok else "statusChipWarn")
        state = detail if detail is not None else ("OK" if ok else "Missing")
        color = "#6ee7b7" if ok else "#fbbf24"
        self._text.setText(f"{self._base_label}: {state}")
        self._text.setStyleSheet(f"color: {color}; font-weight: 600; border: none; background: transparent;")
        self.style().unpolish(self)
        self.style().polish(self)


class TwinPoseLauncher(QMainWindow):
    """Main PySide6 window for TwinPose."""

    def __init__(self, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
        super().__init__()
        self._config_path = config_path
        self._cfg = LauncherConfig.load(config_path)
        self._process = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")  # piped output otherwise uses the Windows code page and can crash
        self._process.setProcessEnvironment(env)
        self._process.setWorkingDirectory(str(REPO_ROOT))
        self._process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._process.readyReadStandardOutput.connect(self._on_process_output)
        self._process.finished.connect(self._on_process_finished)
        self._kill_timer = QTimer(self)
        self._kill_timer.setSingleShot(True)
        self._kill_timer.timeout.connect(self._kill_process)
        self._close_after_stop = False
        self._active_task_name: str = ""
        self._task_output_chunks: list[str] = []

        self.setWindowTitle(f"{APP_NAME} Launcher ({APP_VERSION})")
        self.resize(920, 780)
        self.setStyleSheet(DARK_QSS)

        self._build_ui()
        self._load_config_into_widgets()
        self.refresh_preflight()

    def _build_ui(self) -> None:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.setCentralWidget(scroll)

        root_widget = QWidget()
        scroll.setWidget(root_widget)
        main_layout = QVBoxLayout(root_widget)
        main_layout.setContentsMargins(16, 14, 16, 16)
        main_layout.setSpacing(12)

        # Header
        header_row = QHBoxLayout()
        title_lbl = QLabel(APP_NAME)
        title_lbl.setObjectName("titleLabel")
        version_lbl = QLabel(APP_VERSION)
        version_lbl.setObjectName("badgeLabel")
        self._state_lbl = QLabel("Idle")
        self._state_lbl.setStyleSheet("color: #94a3b8; font-weight: 600;")
        refresh_btn = QPushButton("Refresh Status")
        refresh_btn.clicked.connect(self.refresh_preflight)

        header_row.addWidget(title_lbl)
        header_row.addWidget(version_lbl)
        header_row.addStretch(1)
        header_row.addWidget(self._state_lbl)
        header_row.addWidget(refresh_btn)
        main_layout.addLayout(header_row)

        # Preflight strip
        preflight_row = QHBoxLayout()
        self._chip_intrinsics = StatusChip("intrinsics.json")
        self._chip_calibration = StatusChip("calibration.toml")
        self._chip_alignment = StatusChip("tpose_alignment.json")
        self._chip_pipe = StatusChip("SlimeVR Pipe")
        for chip in (
            self._chip_intrinsics,
            self._chip_calibration,
            self._chip_alignment,
            self._chip_pipe,
        ):
            preflight_row.addWidget(chip)
        main_layout.addLayout(preflight_row)

        # 1. Cameras & Sync
        cam_group = QGroupBox("1. Cameras & Sync")
        cam_grid = QGridLayout(cam_group)
        cam_grid.setSpacing(8)

        self._cam_a_type_combo = QComboBox()
        self._cam_b_type_combo = QComboBox()
        for key, label in CAMERA_SOURCE_TYPES:
            self._cam_a_type_combo.addItem(label, key)
            self._cam_b_type_combo.addItem(label, key)

        self._cam_a_edit = QLineEdit()
        self._cam_a_edit.setPlaceholderText("Enter Cam A IP Webcam stream URL")
        self._cam_a_local_combo = QComboBox()
        self._cam_a_stack = QStackedWidget()
        self._cam_a_stack.addWidget(self._cam_a_edit)
        self._cam_a_stack.addWidget(self._cam_a_local_combo)
        self._cam_a_type_combo.currentIndexChanged.connect(self._on_cam_a_type_changed)
        self._cam_a_rot = QComboBox()
        self._cam_a_rot.addItems(ROTATION_CHOICES)

        self._cam_b_edit = QLineEdit()
        self._cam_b_edit.setPlaceholderText("Enter Cam B IP Webcam stream URL")
        self._cam_b_local_combo = QComboBox()
        self._cam_b_stack = QStackedWidget()
        self._cam_b_stack.addWidget(self._cam_b_edit)
        self._cam_b_stack.addWidget(self._cam_b_local_combo)
        self._cam_b_type_combo.currentIndexChanged.connect(self._on_cam_b_type_changed)
        self._cam_b_rot = QComboBox()
        self._cam_b_rot.addItems(ROTATION_CHOICES)

        self._populate_local_camera_combos(DEFAULT_LOCAL_CAMERAS)

        self._delay_spin = QDoubleSpinBox()
        self._delay_spin.setRange(-250.0, 500.0)
        self._delay_spin.setDecimals(2)
        self._delay_spin.setSingleStep(1.0)
        self._delay_spin.setSuffix(" ms")

        self._max_sync_spin = QDoubleSpinBox()
        self._max_sync_spin.setRange(5.0, 250.0)
        self._max_sync_spin.setDecimals(1)
        self._max_sync_spin.setSuffix(" ms")

        self._scan_cams_btn = QPushButton("Scan Local Cameras")
        self._scan_cams_btn.clicked.connect(self._run_scan_cameras)
        self._apply_delay_btn = QPushButton("Load Measured Delay")
        self._apply_delay_btn.clicked.connect(self._apply_measured_delay)

        cam_grid.addWidget(QLabel("Cam A:"), 0, 0)
        cam_grid.addWidget(self._cam_a_type_combo, 0, 1)
        cam_grid.addWidget(self._cam_a_stack, 0, 2, 1, 2)
        cam_grid.addWidget(QLabel("Rotate:"), 0, 4)
        cam_grid.addWidget(self._cam_a_rot, 0, 5)

        cam_grid.addWidget(QLabel("Cam B:"), 1, 0)
        cam_grid.addWidget(self._cam_b_type_combo, 1, 1)
        cam_grid.addWidget(self._cam_b_stack, 1, 2, 1, 2)
        cam_grid.addWidget(QLabel("Rotate:"), 1, 4)
        cam_grid.addWidget(self._cam_b_rot, 1, 5)

        cam_grid.addWidget(QLabel("Cam A Delay:"), 2, 0)
        cam_grid.addWidget(self._delay_spin, 2, 1)
        cam_grid.addWidget(QLabel("Max Sync Err:"), 2, 2, alignment=Qt.AlignmentFlag.AlignRight)
        cam_grid.addWidget(self._max_sync_spin, 2, 3)
        cam_grid.setColumnStretch(2, 1)
        cam_grid.setColumnStretch(3, 1)

        self._twincam_btn = QPushButton("TwinCam Control...")
        self._twincam_btn.setToolTip("Live picture, exposure, ISO, focus and other settings of phones with TwinCam")
        self._twincam_btn.clicked.connect(self._open_twincam_control)
        self._twincam_use_btn = QPushButton("Use TwinCam Profile")
        self._twincam_use_btn.setToolTip("Take both camera addresses and settings saved in TwinCam Control")
        self._twincam_use_btn.clicked.connect(self._use_twincam_profile)

        cam_btns = QHBoxLayout()
        cam_btns.addWidget(self._scan_cams_btn)
        cam_btns.addWidget(self._apply_delay_btn)
        cam_btns.addWidget(self._twincam_btn)
        cam_btns.addWidget(self._twincam_use_btn)
        cam_btns.addStretch(1)
        cam_grid.addLayout(cam_btns, 3, 0, 1, 6)
        main_layout.addWidget(cam_group)

        # 2. Calibration (Mono / Delay / Stereo)
        cal_group = QGroupBox("2. Calibration (Mono / Delay / Stereo)")
        cal_layout = QVBoxLayout(cal_group)
        cal_layout.setSpacing(8)

        cal_params = QHBoxLayout()
        self._stereo_corners_spin = QSpinBox()
        self._stereo_corners_spin.setRange(3, 20)
        self._stereo_pairs_spin = QSpinBox()
        self._stereo_pairs_spin.setRange(5, 60)
        self._sync_flashes_spin = QSpinBox()
        self._sync_flashes_spin.setRange(5, 100)

        cal_params.addWidget(QLabel("Stereo Min Corners:"))
        cal_params.addWidget(self._stereo_corners_spin)
        cal_params.addSpacing(12)
        cal_params.addWidget(QLabel("Stereo Target Pairs:"))
        cal_params.addWidget(self._stereo_pairs_spin)
        cal_params.addSpacing(12)
        cal_params.addWidget(QLabel("Sync Flashes:"))
        cal_params.addWidget(self._sync_flashes_spin)
        cal_params.addStretch(1)
        cal_layout.addLayout(cal_params)

        cal_btns = QHBoxLayout()
        self._mono_a_btn = QPushButton("Mono Calibrate Cam A")
        self._mono_a_btn.clicked.connect(lambda: self._run_mono("a"))
        self._mono_b_btn = QPushButton("Mono Calibrate Cam B")
        self._mono_b_btn.clicked.connect(lambda: self._run_mono("b"))
        self._sync_probe_btn = QPushButton("Delay / Sync Probe")
        self._sync_probe_btn.clicked.connect(self._run_sync_probe)
        self._stereo_btn = QPushButton("Stereo Calibrate")
        self._stereo_btn.clicked.connect(self._run_stereo)

        for btn in (self._mono_a_btn, self._mono_b_btn, self._sync_probe_btn, self._stereo_btn):
            cal_btns.addWidget(btn)
        cal_layout.addLayout(cal_btns)
        main_layout.addWidget(cal_group)

        # 3. Output & Tracking (SteamVR / Blender)
        out_group = QGroupBox("3. Output & Tracking (SteamVR / Blender)")
        out_layout = QVBoxLayout(out_group)
        out_layout.setSpacing(10)

        form_grid = QGridLayout()
        form_grid.setSpacing(8)

        self._output_mode_combo = QComboBox()
        for key, label in OUTPUT_MODES:
            self._output_mode_combo.addItem(label, key)

        self._profile_combo = QComboBox()
        self._profile_combo.addItems(PROFILE_CHOICES)

        self._pose_mode_combo = QComboBox()
        self._pose_mode_combo.addItems(POSE_MODE_CHOICES)
        self._pose_mode_combo.setToolTip(
            "light: for weak NVIDIA GPUs, feet about 2-4 mm less accurate. "
            "lightweight: least accurate, can mix up the legs."
        )

        self._smooth_combo = QComboBox()
        self._smooth_combo.addItems(SMOOTH_CHOICES)

        self._osc_port_spin = QSpinBox()
        self._osc_port_spin.setRange(1024, 65535)

        self._blender_port_spin = QSpinBox()
        self._blender_port_spin.setRange(1024, 65535)

        self._roi_pad_spin = QDoubleSpinBox()
        self._roi_pad_spin.setRange(0.10, 1.00)
        self._roi_pad_spin.setDecimals(2)
        self._roi_pad_spin.setSingleStep(0.05)

        self._redetect_spin = QSpinBox()
        self._redetect_spin.setRange(0, 300)

        form_grid.addWidget(QLabel("Output Target:"), 0, 0)
        form_grid.addWidget(self._output_mode_combo, 0, 1)
        form_grid.addWidget(QLabel("Profile:"), 0, 2)
        form_grid.addWidget(self._profile_combo, 0, 3)

        form_grid.addWidget(QLabel("Pose Model:"), 1, 0)
        form_grid.addWidget(self._pose_mode_combo, 1, 1)
        form_grid.addWidget(QLabel("Smoothing:"), 1, 2)
        form_grid.addWidget(self._smooth_combo, 1, 3)

        form_grid.addWidget(QLabel("OSC Port:"), 2, 0)
        form_grid.addWidget(self._osc_port_spin, 2, 1)
        form_grid.addWidget(QLabel("Blender UDP Port:"), 2, 2)
        form_grid.addWidget(self._blender_port_spin, 2, 3)

        form_grid.addWidget(QLabel("ROI Pad:"), 3, 0)
        form_grid.addWidget(self._roi_pad_spin, 3, 1)
        form_grid.addWidget(QLabel("Redetect Interval:"), 3, 2)
        form_grid.addWidget(self._redetect_spin, 3, 3)

        out_layout.addLayout(form_grid)

        flags_row = QHBoxLayout()
        self._osc_gestures_chk = QCheckBox("OSC Gestures")
        self._safe_hotkeys_chk = QCheckBox("Safe Hotkeys (F1-F6)")
        self._no_beep_chk = QCheckBox("Mute Gesture Beeps")
        self._web_remote_chk = QCheckBox("Web Remote")
        self._allow_cpu_chk = QCheckBox("Allow CPU (slow fallback)")
        for chk in (
            self._osc_gestures_chk,
            self._safe_hotkeys_chk,
            self._no_beep_chk,
            self._web_remote_chk,
            self._allow_cpu_chk,
        ):
            flags_row.addWidget(chk)
        flags_row.addStretch(1)
        out_layout.addLayout(flags_row)

        video_row = QHBoxLayout()
        self._record_video_chk = QCheckBox("Record Video Session")
        self._replay_video_dir_edit = QLineEdit()
        self._replay_video_dir_edit.setPlaceholderText(
            "Optional recorded session folder (overrides live cameras)"
        )
        browse_replay_btn = QPushButton("Browse...")
        browse_replay_btn.clicked.connect(self._browse_replay_session)
        video_row.addWidget(self._record_video_chk)
        video_row.addSpacing(12)
        video_row.addWidget(QLabel("Replay Session Dir:"))
        video_row.addWidget(self._replay_video_dir_edit, 1)
        video_row.addWidget(browse_replay_btn)
        out_layout.addLayout(video_row)

        # Blender + SteamVR helpers
        helpers_form = QFormLayout()
        blender_row = QHBoxLayout()
        self._blender_exe_edit = QLineEdit()
        self._blender_exe_edit.setPlaceholderText(r"Path to blender.exe (optional if in PATH)")
        browse_blender_btn = QPushButton("Browse...")
        browse_blender_btn.clicked.connect(self._browse_blender)
        self._launch_blender_btn = QPushButton("Launch Blender Viewer")
        self._launch_blender_btn.clicked.connect(self._launch_blender_viewer)
        blender_row.addWidget(self._blender_exe_edit, 1)
        blender_row.addWidget(browse_blender_btn)
        blender_row.addWidget(self._launch_blender_btn)
        helpers_form.addRow("Blender Viewer:", blender_row)

        steamvr_row = QHBoxLayout()
        self._steamvr_mode_combo = QComboBox()
        self._steamvr_mode_combo.addItems(STEAMVR_MODES)
        self._steamvr_mode_btn = QPushButton("Run SteamVR Mode")
        self._steamvr_mode_btn.clicked.connect(self._run_steamvr_mode)
        steamvr_row.addWidget(self._steamvr_mode_combo)
        steamvr_row.addWidget(self._steamvr_mode_btn)
        steamvr_row.addStretch(1)
        helpers_form.addRow("SteamVR Helper:", steamvr_row)
        out_layout.addLayout(helpers_form)

        # Main action buttons
        action_row = QHBoxLayout()
        self._start_btn = QPushButton("Start Tracking")
        self._start_btn.setObjectName("primaryBtn")
        self._start_btn.clicked.connect(self._run_tracking)

        self._stop_btn = QPushButton("Stop Process")
        self._stop_btn.setObjectName("stopBtn")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._stop_process)

        save_btn = QPushButton("Save Config")
        save_btn.clicked.connect(self._save_current_config)

        action_row.addWidget(self._start_btn)
        action_row.addWidget(self._stop_btn)
        action_row.addStretch(1)
        action_row.addWidget(save_btn)
        out_layout.addLayout(action_row)
        main_layout.addWidget(out_group)

        # 4. Process Log
        log_group = QGroupBox("4. Process Output")
        log_layout = QVBoxLayout(log_group)
        self._log_view = QPlainTextEdit()
        self._log_view.setReadOnly(True)
        self._log_view.setFont(QFont("Consolas", 9))
        self._log_view.setMinimumHeight(180)
        log_layout.addWidget(self._log_view)

        log_footer = QHBoxLayout()
        clear_log_btn = QPushButton("Clear Log")
        clear_log_btn.clicked.connect(self._log_view.clear)
        log_footer.addStretch(1)
        log_footer.addWidget(clear_log_btn)
        log_layout.addLayout(log_footer)
        main_layout.addWidget(log_group)

        self._task_buttons = [
            self._scan_cams_btn,
            self._mono_a_btn,
            self._mono_b_btn,
            self._sync_probe_btn,
            self._stereo_btn,
            self._steamvr_mode_btn,
            self._start_btn,
        ]

    def _populate_local_camera_combos(self, cameras: list[tuple[int, str]]) -> None:
        items = cameras if cameras else DEFAULT_LOCAL_CAMERAS
        for combo, fallback_idx in ((self._cam_a_local_combo, 0), (self._cam_b_local_combo, 1)):
            prev_data = combo.currentData()
            combo.clear()
            for cam_idx, label in items:
                combo.addItem(label, cam_idx)
            target = prev_data if prev_data is not None else fallback_idx
            pos = combo.findData(target)
            if pos >= 0:
                combo.setCurrentIndex(pos)
            elif combo.count() > 0:
                combo.setCurrentIndex(min(fallback_idx, combo.count() - 1))

    def _on_cam_a_type_changed(self) -> None:
        is_local = self._cam_a_type_combo.currentData() == "local"
        self._cam_a_stack.setCurrentIndex(1 if is_local else 0)

    def _on_cam_b_type_changed(self) -> None:
        is_local = self._cam_b_type_combo.currentData() == "local"
        self._cam_b_stack.setCurrentIndex(1 if is_local else 0)

    def _select_local_index(self, combo: QComboBox, index_val: int) -> None:
        pos = combo.findData(index_val)
        if pos < 0:
            combo.addItem(f"Camera {index_val}", index_val)
            pos = combo.findData(index_val)
        if pos >= 0:
            combo.setCurrentIndex(pos)

    def _load_config_into_widgets(self) -> None:
        c = self._cfg
        self._cam_a_edit.setText(c.cam_a_ip)
        self._cam_b_edit.setText(c.cam_b_ip)
        self._select_local_index(self._cam_a_local_combo, c.cam_a_local_index)
        self._select_local_index(self._cam_b_local_combo, c.cam_b_local_index)
        a_type_idx = self._cam_a_type_combo.findData(c.cam_a_type)
        b_type_idx = self._cam_b_type_combo.findData(c.cam_b_type)
        self._cam_a_type_combo.setCurrentIndex(max(0, a_type_idx))
        self._cam_b_type_combo.setCurrentIndex(max(0, b_type_idx))
        self._on_cam_a_type_changed()
        self._on_cam_b_type_changed()

        self._cam_a_rot.setCurrentText(c.cam_a_rotate)
        self._cam_b_rot.setCurrentText(c.cam_b_rotate)
        self._delay_spin.setValue(c.cam_a_delay_ms)
        self._max_sync_spin.setValue(c.max_sync_err_ms)

        self._stereo_corners_spin.setValue(c.stereo_min_common_corners)
        self._stereo_pairs_spin.setValue(c.stereo_target_pairs)
        self._sync_flashes_spin.setValue(c.sync_flashes)

        idx = self._output_mode_combo.findData(c.output_mode)
        self._output_mode_combo.setCurrentIndex(max(0, idx))
        self._profile_combo.setCurrentText(c.profile)
        self._pose_mode_combo.setCurrentText(c.pose_mode)
        self._smooth_combo.setCurrentText(c.smooth_preset)
        self._osc_port_spin.setValue(c.osc_port)
        self._blender_port_spin.setValue(c.blender_port)
        self._roi_pad_spin.setValue(c.roi_pad)
        self._redetect_spin.setValue(c.redetect_interval)

        self._osc_gestures_chk.setChecked(c.osc_gestures)
        self._safe_hotkeys_chk.setChecked(c.safe_hotkeys)
        self._no_beep_chk.setChecked(c.no_beep)
        self._web_remote_chk.setChecked(c.web_remote)
        self._allow_cpu_chk.setChecked(c.allow_cpu)
        self._record_video_chk.setChecked(c.record_video)
        self._replay_video_dir_edit.setText(c.replay_video_dir)
        self._blender_exe_edit.setText(c.blender_exe)

    def _collect_config(self) -> LauncherConfig:
        self._cfg.cam_a_type = str(self._cam_a_type_combo.currentData())
        self._cfg.cam_b_type = str(self._cam_b_type_combo.currentData())
        self._cfg.cam_a_ip = self._cam_a_edit.text().strip()
        self._cfg.cam_b_ip = self._cam_b_edit.text().strip()
        a_local = self._cam_a_local_combo.currentData()
        b_local = self._cam_b_local_combo.currentData()
        self._cfg.cam_a_local_index = int(a_local) if a_local is not None else 0
        self._cfg.cam_b_local_index = int(b_local) if b_local is not None else 1
        self._cfg.cam_a = (
            str(self._cfg.cam_a_local_index)
            if self._cfg.cam_a_type == "local"
            else self._cfg.cam_a_ip
        )
        self._cfg.cam_b = (
            str(self._cfg.cam_b_local_index)
            if self._cfg.cam_b_type == "local"
            else self._cfg.cam_b_ip
        )
        self._cfg.cam_a_rotate = self._cam_a_rot.currentText()
        self._cfg.cam_b_rotate = self._cam_b_rot.currentText()
        self._cfg.cam_a_delay_ms = float(self._delay_spin.value())
        self._cfg.max_sync_err_ms = float(self._max_sync_spin.value())

        self._cfg.stereo_min_common_corners = int(self._stereo_corners_spin.value())
        self._cfg.stereo_target_pairs = int(self._stereo_pairs_spin.value())
        self._cfg.sync_flashes = int(self._sync_flashes_spin.value())

        self._cfg.output_mode = str(self._output_mode_combo.currentData())
        self._cfg.profile = self._profile_combo.currentText()
        self._cfg.pose_mode = self._pose_mode_combo.currentText()
        self._cfg.smooth_preset = self._smooth_combo.currentText()
        self._cfg.osc_port = int(self._osc_port_spin.value())
        self._cfg.blender_port = int(self._blender_port_spin.value())
        self._cfg.roi_pad = float(self._roi_pad_spin.value())
        self._cfg.redetect_interval = int(self._redetect_spin.value())

        self._cfg.osc_gestures = self._osc_gestures_chk.isChecked()
        self._cfg.safe_hotkeys = self._safe_hotkeys_chk.isChecked()
        self._cfg.no_beep = self._no_beep_chk.isChecked()
        self._cfg.web_remote = self._web_remote_chk.isChecked()
        self._cfg.allow_cpu = self._allow_cpu_chk.isChecked()
        self._cfg.record_video = self._record_video_chk.isChecked()
        self._cfg.replay_video_dir = self._replay_video_dir_edit.text().strip()
        self._cfg.blender_exe = self._blender_exe_edit.text().strip()
        return self._cfg

    def _save_current_config(self) -> None:
        cfg = self._collect_config()
        cfg.save(self._config_path)
        self._append_log(f"[launcher] Saved config to {self._config_path.name}")

    def refresh_preflight(self) -> None:
        status = check_preflight_status(REPO_ROOT)
        self._chip_intrinsics.set_ok(status["intrinsics"])
        error_px = high_calibration_error_px(REPO_ROOT / "calibration.toml")
        self._chip_calibration.set_ok(
            status["calibration"] and error_px is None,
            f"High error ({error_px:.1f} px)" if error_px is not None else None,
        )
        self._chip_alignment.set_ok(status["alignment"])
        self._chip_pipe.set_ok(
            status["slimevr_pipe"],
            "Active" if status["slimevr_pipe"] else "Not listening",
        )

    def _append_log(self, text: str) -> None:
        self._log_view.appendPlainText(text.rstrip())

    def _set_running_ui(self, running: bool, task_name: str = "") -> None:
        for btn in self._task_buttons:
            btn.setEnabled(not running)
        self._stop_btn.setEnabled(running)
        if running:
            self._state_lbl.setText(f"Running: {task_name}")
            self._state_lbl.setStyleSheet("color: #60a5fa; font-weight: 600;")
        else:
            self._state_lbl.setText("Idle")
            self._state_lbl.setStyleSheet("color: #94a3b8; font-weight: 600;")

    def _start_managed_command(self, task_name: str, cmd: list[str]) -> None:
        if self._process.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.warning(self, APP_NAME, "A process is already running. Stop it first.")
            return
        self._collect_config().save(self._config_path)
        self._active_task_name = task_name
        self._task_output_chunks = []
        self._append_log(f"\n>>> [{task_name}] {shlex.join(cmd)}")
        self._set_running_ui(True, task_name)
        STOP_FILE.unlink(missing_ok=True)
        self._process.start(cmd[0], cmd[1:])

    def _on_process_output(self) -> None:
        raw = bytes(self._process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if raw:
            self._task_output_chunks.append(raw)
            self._append_log(raw)

    def _on_process_finished(self, exit_code: int, _exit_status: QProcess.ExitStatus) -> None:
        self._kill_timer.stop()
        STOP_FILE.unlink(missing_ok=True)
        task = self._active_task_name or "Process"
        full_output = "".join(self._task_output_chunks)
        self._append_log(f"<<< [{task}] exited with code {exit_code}")
        if task == "Scan Cameras" and exit_code == 0:
            detected = parse_local_cameras_output(full_output)
            if detected:
                self._populate_local_camera_combos(detected)
                self._append_log(
                    f"[launcher] Updated standard camera list with {len(detected)} device(s)."
                )
            else:
                self._append_log(
                    "[launcher] No local cameras detected; keeping default index list (0..7)."
                )
        self._active_task_name = ""
        self._set_running_ui(False)
        self.refresh_preflight()
        if self._close_after_stop:
            self.close()

    def _stop_process(self) -> None:
        if self._process.state() == QProcess.ProcessState.NotRunning or self._kill_timer.isActive():
            return
        self._append_log("[launcher] Stopping active process...")
        self._stop_btn.setEnabled(False)
        self._state_lbl.setText(f"Stopping: {self._active_task_name}")
        args = self._process.arguments()
        if "--stop-file" in args:
            # The recorder gives itself up to 30 s to write the frames it still holds.
            self._kill_timer.start(40_000 if "--record-video-dir" in args else 15_000)
            STOP_FILE.touch()
        else:
            self._kill_timer.start(2500)
            self._process.terminate()

    def _kill_process(self) -> None:
        self._append_log("[launcher] The process did not stop in time and was ended")
        self._process.kill()

    def _open_twincam_control(self) -> None:
        # Its own process: it stays open while calibration or tracking runs.
        started = QProcess.startDetached(sys.executable, [str(REPO_ROOT / "twincam_control.py")], str(REPO_ROOT))
        ok = started[0] if isinstance(started, tuple) else started
        self._append_log("[launcher] TwinCam Control opened" if ok else "[launcher] Could not open TwinCam Control")

    def _use_twincam_profile(self, path: Path | None = None) -> None:
        from twincam_control import PROFILES_PATH, load_profiles, profile_urls  # needs this module's theme

        data = load_profiles(path or PROFILES_PATH)
        urls = profile_urls(data)
        if not urls:
            self._append_log("[launcher] No saved TwinCam profile: set the cameras up in TwinCam Control and press Save")
            return
        if len(urls) == 2 and self._refuse_same_camera(urls["a"], urls["b"]):
            return
        for side, combo, edit in (
            ("a", self._cam_a_type_combo, self._cam_a_edit),
            ("b", self._cam_b_type_combo, self._cam_b_edit),
        ):
            if side in urls:
                combo.setCurrentIndex(combo.findData("ip"))
                edit.setText(urls[side])
        self._append_log(f"[launcher] TwinCam profile '{data['active']}': camera {', '.join(sorted(urls)).upper()}")

    def _refuse_same_camera(self, cam_a: str, cam_b: str) -> bool:
        if not same_camera(cam_a, cam_b):
            return False
        msg = (
            f"Cam A and Cam B are the same camera ({cam_a} and {cam_b}). Two different cameras are needed. "
            "With two phones on USB, give each side its own twincam://usb/SERIAL."
        )
        self._append_log(f"[launcher] ERROR: {msg}")
        QMessageBox.warning(self, APP_NAME, msg)
        return True

    def _warn_high_calibration_error(self, path: Path) -> None:
        error_px = high_calibration_error_px(path)
        if error_px is not None:
            self._append_log(
                f"[launcher] WARNING: {path} has a reprojection error of {error_px:.1f} px "
                f"(more than {MAX_CALIBRATION_ERROR_PX:g} px). Tracking will be inaccurate; run Stereo Calibrate again."
            )

    def _run_scan_cameras(self) -> None:
        cfg = self._collect_config()
        self._start_managed_command("Scan Cameras", build_sync_probe_command(cfg, list_only=True))

    def _run_mono(self, cam: str) -> None:
        cfg = self._collect_config()
        self._start_managed_command(f"Mono Calibrate {cam.upper()}", build_mono_command(cfg, cam))

    def _run_sync_probe(self) -> None:
        cfg = self._collect_config()
        if self._refuse_same_camera(cfg.cam_a, cfg.cam_b):
            return
        self._start_managed_command("Delay / Sync Probe", build_sync_probe_command(cfg))

    def _run_stereo(self) -> None:
        cfg = self._collect_config()
        if self._refuse_same_camera(cfg.cam_a, cfg.cam_b):
            return
        self._start_managed_command("Stereo Calibrate", build_stereo_command(cfg))

    def _run_tracking(self) -> None:
        cfg = self._collect_config()
        status = check_preflight_status(REPO_ROOT)
        replay_dir = cfg.replay_video_dir.strip()
        if replay_dir:
            replay_path = Path(replay_dir)
            resolved_replay = replay_path if replay_path.is_absolute() else (REPO_ROOT / replay_path)
            if not resolved_replay.is_dir():
                msg = f"Replay session directory not found: {resolved_replay}"
                self._append_log(f"[launcher] ERROR: {msg}")
                QMessageBox.warning(self, APP_NAME, msg)
                return
            has_cal = (resolved_replay / "calibration.toml").is_file() or status["calibration"]
            if not has_cal:
                msg = (
                    "calibration.toml not found in the replay session folder or repo root. "
                    "Tracking was not started."
                )
                self._append_log(f"[launcher] ERROR: {msg}")
                QMessageBox.warning(self, APP_NAME, msg)
                return
            has_align = (resolved_replay / "tpose_alignment.json").is_file() or status["alignment"]
            if not has_align:
                self._append_log(
                    "[launcher] WARNING: tpose_alignment.json not found in replay session or repo root. "
                    "Tracking will start, but please perform T-pose alignment if needed."
                )
            session_cal = resolved_replay / "calibration.toml"
            self._warn_high_calibration_error(
                session_cal if session_cal.is_file() else REPO_ROOT / "calibration.toml"
            )
            self._start_managed_command(f"Replay ({cfg.output_mode})", build_tracking_command(cfg))
            return
        if not status["calibration"]:
            msg = (
                "calibration.toml not found. Tracking was not started.\n"
                "Please run calibration first: Mono A -> Mono B -> Delay/Sync -> Stereo Calibrate."
            )
            self._append_log(f"[launcher] ERROR: {msg}")
            QMessageBox.warning(self, APP_NAME, msg)
            return
        if self._refuse_same_camera(cfg.cam_a, cfg.cam_b):
            return
        self._warn_high_calibration_error(REPO_ROOT / "calibration.toml")
        if not status["alignment"]:
            self._append_log(
                "[launcher] WARNING: tpose_alignment.json not found. "
                "Tracking will start, but please stand in a neutral T-pose and perform alignment "
                "(press F1 with Safe Hotkeys or T in the preview window)."
            )
        self._start_managed_command(f"Tracking ({cfg.output_mode})", build_tracking_command(cfg))

    def _run_steamvr_mode(self) -> None:
        mode = self._steamvr_mode_combo.currentText()
        self._start_managed_command(f"SteamVR Mode: {mode}", build_steamvr_mode_command(mode))

    def _apply_measured_delay(self) -> None:
        delay = read_measured_delay_ms(REPO_ROOT)
        if delay is None:
            QMessageBox.information(
                self,
                APP_NAME,
                "Could not find a measured delay in cam_sync_out/sync_report.json.",
            )
            return
        self._delay_spin.setValue(delay)
        self._append_log(f"[launcher] Loaded measured Cam A delay: {delay:.2f} ms")

    def _browse_replay_session(self) -> None:
        start_dir = self._replay_video_dir_edit.text().strip() or str(REPO_ROOT / "recordings")
        if not Path(start_dir).is_dir():
            start_dir = str(REPO_ROOT)
        path = QFileDialog.getExistingDirectory(
            self,
            "Select Recorded Video Session Folder",
            start_dir,
        )
        if path:
            self._replay_video_dir_edit.setText(path)

    def _browse_blender(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select blender.exe",
            self._blender_exe_edit.text().strip() or r"C:\Program Files\Blender Foundation",
            "Blender Executable (blender.exe);;All Files (*.*)",
        )
        if path:
            self._blender_exe_edit.setText(path)

    def _launch_blender_viewer(self) -> None:
        cfg = self._collect_config()
        cfg.save(self._config_path)
        cmd = build_blender_command(cfg, REPO_ROOT)
        self._append_log(f"\n>>> [Blender Viewer] {shlex.join(cmd)}")
        ok = QProcess.startDetached(cmd[0], cmd[1:], str(REPO_ROOT))
        if not ok:
            QMessageBox.warning(
                self,
                APP_NAME,
                "Failed to launch Blender. Specify the full path to blender.exe in the Blender Viewer field.",
            )

    def closeEvent(self, event: Any) -> None:  # noqa: N802
        self._collect_config().save(self._config_path)
        if self._process.state() != QProcess.ProcessState.NotRunning:
            self._close_after_stop = True  # _on_process_finished closes the window
            self._stop_process()
            event.ignore()
            return
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    window = TwinPoseLauncher()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
