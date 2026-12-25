"""Tests for TwinCam Control without a phone."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import twincam_control as tc
import twinpose_launcher as tl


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
