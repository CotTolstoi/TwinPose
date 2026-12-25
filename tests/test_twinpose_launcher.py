"""Unit tests for TwinPose PySide6 launcher."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import twinpose_launcher as tl


def test_config_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "twinpose_config.json"
    cfg = tl.LauncherConfig(
        cam_a="0",
        cam_b="1",
        cam_a_type="local",
        cam_b_type="local",
        cam_a_ip="http://192.168.0.199:8080/video",
        cam_b_ip="http://192.168.0.49:8080/video",
        cam_a_local_index=0,
        cam_b_local_index=1,
        cam_a_delay_ms=12.5,
        output_mode="steamvr_blender",
        profile="6pt",
        blender_exe=r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe",
    )
    cfg.save(cfg_path)
    loaded = tl.LauncherConfig.load(cfg_path)
    assert loaded == cfg


def test_legacy_config_infers_camera_types(tmp_path: Path) -> None:
    cfg_path = tmp_path / "twinpose_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "cam_a": "http://192.168.0.199:8080/video",
                "cam_b": "2",
            }
        ),
        encoding="utf-8",
    )
    loaded = tl.LauncherConfig.load(cfg_path)
    assert loaded.cam_a_type == "ip"
    assert loaded.cam_a_ip == "http://192.168.0.199:8080/video"
    assert loaded.cam_b_type == "local"
    assert loaded.cam_b_local_index == 2


def test_parse_local_cameras_output() -> None:
    sample = (
        "Пошук камер (indices 0..7, backend=dshow):\n"
        "  index=0 -> OK (1280x720, reported_fps=30.0)\n"
        "  index=2 -> OK (640x480, reported_fps=29.9)\n"
    )
    parsed = tl.parse_local_cameras_output(sample)
    assert parsed == [
        (0, "Camera 0 (1280x720, reported_fps=30.0)"),
        (2, "Camera 2 (640x480, reported_fps=29.9)"),
    ]


def test_calibration_command_builders() -> None:
    cfg = tl.LauncherConfig(
        cam_a="http://192.168.0.199:8080/video",
        cam_b="http://192.168.0.49:8080/video",
        cam_a_delay_ms=8.0,
        stereo_min_common_corners=4,
        stereo_max_sync_err_ms=50.0,
        stereo_target_pairs=20,
        sync_flashes=30,
    )

    mono_a = tl.build_mono_command(cfg, "a", python_exe="python")
    assert mono_a[:5] == ["python", "calibrate_stereo.py", "mono", "--cam", "a"]
    assert "--source" in mono_a and "http://192.168.0.199:8080/video" in mono_a

    stereo = tl.build_stereo_command(cfg, python_exe="python")
    assert stereo[:3] == ["python", "calibrate_stereo.py", "stereo"]
    assert "--cam0" in stereo and "--cam1" in stereo
    assert "--cam-a-delay-ms" in stereo and "8.00" in stereo
    assert "--min-common-corners" in stereo and "4" in stereo

    sync_cmd = tl.build_sync_probe_command(cfg, python_exe="python")
    assert sync_cmd[:2] == ["python", "cam_sync_probe.py"]
    assert "--flashes" in sync_cmd and "30" in sync_cmd
    assert "--cam-a" in sync_cmd and "--cam-b" in sync_cmd

    list_cmd = tl.build_sync_probe_command(cfg, python_exe="python", list_only=True)
    assert list_cmd == ["python", "cam_sync_probe.py", "--list"]


@pytest.mark.parametrize(
    ("mode", "expect_backend", "expect_dry", "expect_blender"),
    [
        ("steamvr", "steamvr", False, False),
        ("blender_dry", "steamvr", True, True),
        ("steamvr_blender", "steamvr", False, True),
        ("osc", "osc", False, False),
    ],
)
def test_tracking_command_output_modes(
    mode: str,
    expect_backend: str,
    expect_dry: bool,
    expect_blender: bool,
) -> None:
    cfg = tl.LauncherConfig(output_mode=mode, safe_hotkeys=True, osc_gestures=True)
    cmd = tl.build_tracking_command(cfg, python_exe="python")
    backend_idx = cmd.index("--tracker-backend")
    assert cmd[backend_idx + 1] == expect_backend
    assert ("--dry-run" in cmd) is expect_dry
    assert ("--blender-preview" in cmd) is expect_blender
    assert "--safe-hotkeys" in cmd
    assert "--osc-gestures" in cmd


def test_read_measured_delay_ms(tmp_path: Path) -> None:
    out_dir = tmp_path / "cam_sync_out"
    out_dir.mkdir()
    (out_dir / "sync_report.json").write_text(
        json.dumps({"relative_offset_b_minus_a_ms": {"p50": 7.25}}),
        encoding="utf-8",
    )
    assert tl.read_measured_delay_ms(tmp_path) == 7.25


def test_launcher_window_camera_type_switching(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    cfg_path = tmp_path / "twinpose_config.json"
    win = tl.TwinPoseLauncher(config_path=cfg_path)
    assert win.windowTitle().startswith("TwinPose Launcher")

    # Default is IP mode (page 0)
    assert win._cam_a_stack.currentIndex() == 0
    assert win._cam_b_stack.currentIndex() == 0

    win._cam_a_edit.setText("cam_a_stream")
    win._cam_b_edit.setText("cam_b_stream")

    # Switch Cam B to Standard (List) and select Camera 2
    win._cam_b_type_combo.setCurrentIndex(win._cam_b_type_combo.findData("local"))
    assert win._cam_b_stack.currentIndex() == 1
    win._select_local_index(win._cam_b_local_combo, 2)

    cfg = win._collect_config()
    assert cfg.cam_a_type == "ip"
    assert cfg.cam_a == "cam_a_stream"
    assert cfg.cam_b_type == "local"
    assert cfg.cam_b == "2"
    assert cfg.cam_b_ip == "cam_b_stream"

    win.close()
    app.processEvents()


def test_version_and_defaults() -> None:
    assert tl.APP_VERSION == "0.1.1"
    cfg = tl.LauncherConfig()
    assert cfg.profile == "3pt"
    assert cfg.allow_cpu is False
    assert cfg.redetect_interval == 45


def test_tracking_command_redetect_interval_default_and_zero() -> None:
    cmd_default = tl.build_tracking_command(tl.LauncherConfig(), python_exe="python")
    idx_default = cmd_default.index("--redetect-interval")
    assert cmd_default[idx_default + 1] == "45"

    cmd_zero = tl.build_tracking_command(tl.LauncherConfig(redetect_interval=0), python_exe="python")
    idx_zero = cmd_zero.index("--redetect-interval")
    assert cmd_zero[idx_zero + 1] == "0"


def test_tracking_command_allow_cpu_flag() -> None:
    cfg_gpu = tl.LauncherConfig(allow_cpu=False)
    assert "--allow-cpu" not in tl.build_tracking_command(cfg_gpu, python_exe="python")

    cfg_cpu = tl.LauncherConfig(allow_cpu=True)
    assert "--allow-cpu" in tl.build_tracking_command(cfg_cpu, python_exe="python")


def test_launcher_preflight_blocks_missing_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = QApplication.instance() or QApplication([])
    cfg_path = tmp_path / "twinpose_config.json"
    win = tl.TwinPoseLauncher(config_path=cfg_path)

    started: list[tuple[str, list[str]]] = []
    warnings: list[str] = []
    monkeypatch.setattr(win, "_start_managed_command", lambda name, cmd: started.append((name, cmd)))
    monkeypatch.setattr(
        tl.QMessageBox,
        "warning",
        lambda _parent, _title, text: warnings.append(text),
    )
    monkeypatch.setattr(
        tl,
        "check_preflight_status",
        lambda _root: {
            "intrinsics": False,
            "calibration": False,
            "alignment": False,
            "slimevr_pipe": False,
        },
    )

    win._run_tracking()
    assert started == []
    assert len(warnings) == 1
    assert "Mono A -> Mono B -> Delay/Sync -> Stereo Calibrate" in warnings[0]
    assert "calibration.toml" in win._log_view.toPlainText()

    win.close()
    app.processEvents()


def test_launcher_preflight_warns_missing_alignment_and_passes_allow_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = QApplication.instance() or QApplication([])
    cfg_path = tmp_path / "twinpose_config.json"
    win = tl.TwinPoseLauncher(config_path=cfg_path)

    started: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(win, "_start_managed_command", lambda name, cmd: started.append((name, cmd)))
    monkeypatch.setattr(
        tl,
        "check_preflight_status",
        lambda _root: {
            "intrinsics": True,
            "calibration": True,
            "alignment": False,
            "slimevr_pipe": False,
        },
    )

    assert win._allow_cpu_chk.isChecked() is False
    win._allow_cpu_chk.setChecked(True)
    win._run_tracking()

    assert len(started) == 1
    assert "--allow-cpu" in started[0][1]
    assert "tpose_alignment.json" in win._log_view.toPlainText()

    win.close()
    app.processEvents()


def test_tracking_command_record_video_dir() -> None:
    import re

    cfg = tl.LauncherConfig(record_video=True, replay_video_dir="")
    cmd = tl.build_tracking_command(cfg, python_exe="python")
    assert "--record-video-dir" in cmd
    assert "--replay-video-dir" not in cmd
    idx = cmd.index("--record-video-dir")
    assert re.fullmatch(r"recordings/session_\d{8}_\d{6}", cmd[idx + 1])


def test_tracking_command_replay_video_dir() -> None:
    cfg = tl.LauncherConfig(
        cam_a="http://192.168.0.199:8080/video",
        cam_b="http://192.168.0.49:8080/video",
        record_video=True,
        replay_video_dir="recordings/session_test",
    )
    cmd = tl.build_tracking_command(cfg, python_exe="python")
    assert "--replay-video-dir" in cmd
    idx = cmd.index("--replay-video-dir")
    assert cmd[idx + 1] == "recordings/session_test"
    assert "--record-video-dir" not in cmd
    assert "--calibration" not in cmd
    assert "--alignment" not in cmd
    assert "--cam0" not in cmd
    assert "--cam1" not in cmd


def test_launcher_preflight_allows_replay_with_session_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = QApplication.instance() or QApplication([])
    cfg_path = tmp_path / "twinpose_config.json"
    session_dir = tmp_path / "session_with_cal"
    session_dir.mkdir()
    (session_dir / "calibration.toml").write_text("[metadata]\nversion = 1\n", encoding="utf-8")

    win = tl.TwinPoseLauncher(config_path=cfg_path)
    started: list[tuple[str, list[str]]] = []
    warnings: list[str] = []
    monkeypatch.setattr(win, "_start_managed_command", lambda name, cmd: started.append((name, cmd)))
    monkeypatch.setattr(
        tl.QMessageBox,
        "warning",
        lambda _parent, _title, text: warnings.append(text),
    )
    monkeypatch.setattr(
        tl,
        "check_preflight_status",
        lambda _root: {
            "intrinsics": False,
            "calibration": False,
            "alignment": False,
            "slimevr_pipe": False,
        },
    )

    win._replay_video_dir_edit.setText(str(session_dir))
    win._record_video_chk.setChecked(True)
    win._run_tracking()

    assert warnings == []
    assert len(started) == 1
    cmd = started[0][1]
    assert "--replay-video-dir" in cmd
    assert cmd[cmd.index("--replay-video-dir") + 1] == str(session_dir)
    assert "--record-video-dir" not in cmd
    assert "tpose_alignment.json" in win._log_view.toPlainText()

    # Empty session folder without calibration.toml anywhere is still blocked
    empty_session = tmp_path / "session_no_cal"
    empty_session.mkdir()
    started.clear()
    win._replay_video_dir_edit.setText(str(empty_session))
    win._run_tracking()
    assert started == []
    assert len(warnings) == 1

    win.close()
    app.processEvents()
