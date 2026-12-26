"""Tests for tools/session_report.py on a synthetic person whose real movement is known."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tools import session_report as report
from tracker_stage1.calibration import load_calibration
from tracker_stage1.capture import SyncedPair, TimestampedFrame
from tracker_stage2.video_session import DualVideoRecorder

WIDTH, HEIGHT = 320, 180
YAW_B = 0.75
SECONDS = 14.0

# x right, y up, z towards the cameras, metres, feet on the floor.
STANDING = np.array(
    [
        [0.0, 1.60, 0.1], [0.03, 1.63, 0.08], [-0.03, 1.63, 0.08], [0.07, 1.6, 0.0], [-0.07, 1.6, 0.0],
        [0.18, 1.4, 0.0], [-0.18, 1.4, 0.0], [0.25, 1.12, 0.0], [-0.25, 1.12, 0.0], [0.28, 0.87, 0.05], [-0.28, 0.87, 0.05],
        [0.12, 0.9, 0.0], [-0.12, 0.9, 0.0], [0.13, 0.5, 0.03], [-0.13, 0.5, 0.03], [0.14, 0.1, 0.0], [-0.14, 0.1, 0.0],
        [0.0, 1.75, 0.0], [0.0, 1.45, 0.0], [0.0, 0.92, 0.0],
        [0.16, 0.03, 0.18], [-0.16, 0.03, 0.18], [0.2, 0.03, 0.14], [-0.2, 0.03, 0.14], [0.13, 0.03, -0.05], [-0.13, 0.03, -0.05],
    ]
)  # fmt: skip
LEGS = ((11, 13, 15, 20, 22, 24), (12, 14, 16, 21, 23, 25))


def body_at(t: np.ndarray, phase: float) -> np.ndarray:
    """Stand still for 2 s, then swing both straight legs from the hip for 2 s, and so on."""
    out = np.repeat(STANDING[None], len(t), axis=0)
    active = np.clip(4.0 * np.sin(2 * np.pi * (t + phase) / 4.0) + 0.5, 0.0, 1.0)
    for side, (hip, *leg) in enumerate(LEGS):
        angle = 0.45 * active * np.sin(2 * np.pi * 1.0 * t + phase + np.pi * side)
        rel = STANDING[leg] - STANDING[hip]
        cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
        out[:, leg, 1] = STANDING[hip, 1] + cos * rel[:, 1] + sin * rel[:, 2]
        out[:, leg, 2] = STANDING[hip, 2] - sin * rel[:, 1] + cos * rel[:, 2]
    return out


def write_calibration(path: Path, tilt_b: float) -> None:
    focal = 230.0
    centre_b = np.array([1900.0, 0.0, 700.0])
    rvec = np.array([tilt_b, YAW_B, 0.0])
    tvec = -cv2.Rodrigues(rvec)[0] @ centre_b
    matrix = [[focal, 0.0, (WIDTH - 1) / 2], [0.0, focal, (HEIGHT - 1) / 2], [0.0, 0.0, 1.0]]
    text = ""
    for i, (rotation, translation) in enumerate((([0.0] * 3, [0.0] * 3), (rvec.tolist(), tvec.tolist()))):
        text += (
            f'[c{i}]\nname = "c{i}"\nindex = {i}\nsize = [{WIDTH}, {HEIGHT}]\nmatrix = {matrix}\n'
            f"distortions = [0.0, 0.0, 0.0, 0.0, 0.0]\nrotation = {rotation}\ntranslation = {translation}\n\n"
        )
    path.write_text(text, encoding="utf-8")


class Scene:
    """Writes sessions and answers as the pose network would for them."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.answers: list[tuple[np.ndarray, np.ndarray]] = []

    def record(
        self, name: str, hz: float = 30.0, *, phase: float = 0.0, noise_px: float = 0.25, moved_b: float = 0.0,
        b_late_s: float = 0.0, up_m: float = 0.0, visible: bool = True, meta: dict | None = None,
    ) -> Path:  # fmt: skip
        """moved_b tilts cam_b after the calibration was made; up_m lifts the camera view above the person."""
        folder = self.tmp_path / name
        folder.mkdir()
        write_calibration(folder / "real.toml", moved_b)
        write_calibration(folder / "calibration.toml", 0.0)
        real = load_calibration(folder / "real.toml")
        rng = np.random.default_rng(int(hz) + int(100 * phase))
        ts = 100.0 + np.arange(0.0, SECONDS, 1.0 / hz)
        for side, cam in enumerate(real):
            body = body_at(ts - 100.0 + (b_late_s if side else 0.0), phase)
            world_mm = np.stack([body[..., 0], 0.9 + up_m - body[..., 1], 3.2 - body[..., 2]], axis=-1) * 1000.0
            pixels = cv2.projectPoints(world_mm.reshape(-1, 1, 3), cam.rvec, cam.tvec, cam.K, cam.dist)[0]
            pixels = pixels.reshape(-1, 26, 2) + rng.normal(0.0, noise_px, (len(ts), 26, 2))
            scores = np.full((len(ts), 26), 0.9 if visible else 0.0)
            if side == 0:
                first = pixels, scores
        self.answers += [((first[0][i], pixels[i]), (first[1][i], scores[i])) for i in range(len(ts))]

        picture = rng.integers(60, 160, (4, HEIGHT, WIDTH, 3)).astype(np.uint8)
        with DualVideoRecorder(
            folder, max_queue=100_000, calibration_path=folder / "calibration.toml",
            meta={"exact_timestamps": True, "cam_a_delay_ms": 0.0} | (meta or {}),
        ) as recorder:  # fmt: skip
            for i, t in enumerate(ts):
                frame = TimestampedFrame(i, float(t), picture[i % 4])
                assert recorder.record(SyncedPair(frame, frame, 0.0, 0.0))
        return folder

    def tracker(self, _cfg: object) -> object:
        answers = iter(self.answers)

        def infer_batch(images: dict) -> dict:
            kpts, scores = next(answers)
            return {key: SimpleNamespace(keypoints=kpts[i], scores=scores[i]) for i, key in enumerate(images)}

        return SimpleNamespace(reset_camera=lambda key: None, infer_batch=infer_batch)

    def report(self, *folders: Path) -> dict:
        out = self.tmp_path / "out.json"
        assert report.main([*map(str, folders), "--out", str(out)], self.tracker) == 0
        return json.loads(out.read_text(encoding="utf-8"))


@pytest.fixture
def scene(tmp_path: Path) -> Scene:
    return Scene(tmp_path)


def value(result: dict, key: str) -> float:
    return result["metrics"][key]["value"]


def test_good_session_and_known_numbers(scene: Scene, capsys: pytest.CaptureFixture[str]) -> None:
    source = "twincam://10.1.2.3:8090?width=320&height=180&fps=30&exposure_ns=5000000"
    calibrated = {"cam_a_source": source, "cam_b_source": source}
    result = scene.report(scene.record("ok", meta=calibrated))["sessions"][0]
    assert not [f for f in result["findings"] if f["level"] == 2], result["findings"]
    assert value(result, "rate_hz") == pytest.approx(30.0, abs=0.1)
    assert value(result, "valid_ankles_pct") > 99.0
    assert value(result, "fast_feet_lost_pct") < 1.0
    assert value(result, "cam_a_feet_cut_pct") == value(result, "cam_b_feet_cut_pct") == 0.0
    # The game shows a result until the next one comes: 17 ms late on average, plus the filter.
    assert 17.0 < value(result, "fast_feet_delay_ms") < 40.0
    assert result["cameras"]["cam_a"]["exposure_ms"] == 5.0
    assert "10.1.2.3" not in json.dumps(result)
    assert "=== ok: " in capsys.readouterr().out


def test_moved_camera_spoils_the_session(scene: Scene) -> None:
    result = scene.report(scene.record("moved", moved_b=0.06))["sessions"][0]
    assert result["verdict"] == report.BAD
    assert "Calibration does not match" in result["findings"][0]["text"]
    assert value(result, "epipolar_refit_px") < 0.3 * value(result, "epipolar_px")


def test_camera_time_offset_is_seen_in_the_movement(scene: Scene) -> None:
    result = scene.report(scene.record("late", b_late_s=0.015))["sessions"][0]
    assert value(result, "camera_time_offset_ms") == pytest.approx(15.0, abs=3.0)
    assert any("cam_b runs +1" in f["text"] for f in result["findings"])


def test_feet_below_the_picture_are_reported(scene: Scene) -> None:
    result = scene.report(scene.record("cut", up_m=0.45))["sessions"][0]
    assert value(result, "cam_a_feet_cut_pct") > 90.0
    assert result["verdict"] == report.BAD


def test_recording_without_a_person(scene: Scene) -> None:
    result = scene.report(scene.record("empty", visible=False))["sessions"][0]
    assert result["verdict"] == report.BAD
    assert result["metrics"] == {}


def test_higher_rate_wins_although_movements_differ(scene: Scene, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report, "MIN_COMPARE_S", 5.0)
    result = scene.report(scene.record("slow", 30.0), scene.record("quick", 60.0, phase=1.3))["comparison"]
    row = result["metrics"]["fast_feet_error_mm"]
    assert row["result"] == "second"
    assert row["range95"][1] < 0.0
    assert result["metrics"]["fast_feet_delay_ms"]["result"] == "second"
    assert result["conclusion"].startswith("quick tracks better")


def rated(name: str, seconds: float = 60.0, high_pct: float = 50.0) -> dict:
    movement = {"fast_feet_time_pct": 20.0, "fast_feet_high_pct": high_pct}
    return {"session": name, "verdict": report.GOOD, "cameras": [], "seconds_with_person": seconds, "movement": movement}


@pytest.mark.parametrize(
    ("other", "expected"),
    [
        (rated("b"), "b tracks better"),
        (rated("b", high_pct=80.0), "Not decided: of 9 tracking numbers b in 1 came out better, but the movements"),
        (rated("b", seconds=20.0), "Not decided: of 9 tracking numbers b in 1 came out better, but the recordings"),
    ],
)
def test_winner_needs_like_movements_and_enough_time(
    monkeypatch: pytest.MonkeyPatch, other: dict, expected: str
) -> None:
    key = report.TRACKING_KEYS[0]
    monkeypatch.setattr(report, "compare_metric", lambda *_: {"label": key, "result": "second"})
    cams = SimpleNamespace(cams=())
    result = report.compare_sessions((rated("a"), {key: None}), (other, {key: None}), (cams, cams))
    assert result["conclusion"].startswith(expected)


def test_same_rate_gives_no_difference(scene: Scene) -> None:
    result = scene.report(scene.record("one"), scene.record("two", phase=1.3))["comparison"]
    assert result["conclusion"].startswith("No proven difference")


def test_spoiled_session_blocks_the_decision(scene: Scene) -> None:
    result = scene.report(scene.record("one"), scene.record("moved", 60.0, moved_b=0.06))["comparison"]
    assert result["conclusion"].startswith("Cannot decide")


@pytest.mark.parametrize("hz", [28.0, 120.0])
def test_local_fit_does_not_depend_on_the_rate(hz: float) -> None:
    ts = np.arange(0.0, 2.0, 1.0 / hz)
    path = np.stack([ts, 3.0 * ts**2, 0.0 * ts], axis=1)
    ok = np.ones(len(ts), dtype=bool)
    ok[np.abs(ts - 1.0) < 0.04] = False  # a short gap, bridged from both sides
    fit = report.local_fit(ts, path, ok, np.array([-0.05, 0.5, 1.0]), 0.12)
    assert fit.ok.tolist() == [False, True, True]
    np.testing.assert_allclose(fit.pos[1:], [[0.5, 0.75, 0.0], [1.0, 3.0, 0.0]], atol=1e-3)
    np.testing.assert_allclose(fit.vel[1:], [[1.0, 3.0, 0.0], [1.0, 6.0, 0.0]], atol=0.01)


def test_blur_measures() -> None:
    rng = np.random.default_rng(0)
    picture = cv2.GaussianBlur(rng.integers(0, 255, (200, 200)).astype(np.uint8), (0, 0), 1.0)
    assert report.picture_sharpness(cv2.GaussianBlur(picture, (0, 0), 3.0)) < 0.7 * report.picture_sharpness(picture)
    assert report.picture_sharpness(picture // 2) == pytest.approx(report.picture_sharpness(picture), rel=0.05)
    smeared = cv2.blur(picture, (15, 1))
    assert report.motion_smear(picture, np.array([500.0, 0.0])) == pytest.approx(1.0, abs=0.1)
    assert report.motion_smear(smeared, np.array([500.0, 0.0])) < 0.6
    assert report.motion_smear(smeared, np.array([0.0, 500.0])) > 1.5


def test_uses_the_launcher_settings() -> None:
    pytest.importorskip("PySide6")
    from twinpose_launcher import LauncherConfig

    cfg, launcher = report.parse_stage2_args(list(report.TRACKING_ARGS)), LauncherConfig()
    for name in (
        "max_jump_m", "roi_pad", "roi_min_joints", "redetect_interval", "smooth_preset", "min_score", "max_reproj_px",
        "max_hold_ms", "bone_length_tol",
    ):  # fmt: skip
        assert getattr(cfg, name) == getattr(launcher, name), name
