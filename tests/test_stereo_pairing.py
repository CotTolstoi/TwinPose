"""Frame pairing in the stereo calibration and the Stage 1 tracker, with fake cameras."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import calibrate_stereo
import run_stage1_tracker
from calibrate_stereo import BoardConfig, write_calibration_toml
from tracker_stage1.capture import SyncBuffer, TimestampedFrame
from tracker_stage1.pose_estimator import Pose2DResult

TWINCAM = ("twincam://a.test:8090", "twincam://b.test:8090")
ORDINARY = ("http://a.test:8080/video", "http://b.test:8080/video")
PERIOD_S = 1.0 / 30.0


def _image(number: int) -> np.ndarray:
    return np.full((48, 64, 3), number % 256, dtype=np.uint8)


class _LiveStream:
    """30 FPS camera with exact capture times whose frames arrive late by a fixed latency."""

    start_ts = 0.0
    latency_s: dict[str, float] = {}
    frames: dict[str, int] = {}

    def __init__(self, calib, *_args, on_frame_buffer=None, **_kwargs) -> None:
        self.reported_fps = 30.0
        self._name = calib.name
        self._sink = on_frame_buffer
        self._latest: TimestampedFrame | None = None
        self._new = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        for i in range(self.frames.get(self._name, 1000)):
            ts = self.start_ts + i * PERIOD_S
            if self._stop.wait(max(0.0, ts + self.latency_s[self._name] - time.perf_counter())):
                return
            self._latest = TimestampedFrame(i, ts, _image(i))
            if self._sink is not None:
                self._sink.push_a(self._latest)
            self._new.set()

    def wait_latest(self, timeout_s: float = 0.05) -> TimestampedFrame | None:
        assert time.perf_counter() < self.start_ts + 6.0, "the loop never finished"
        if not self._new.wait(timeout_s):
            return None
        self._new.clear()
        return self._latest

    def get_latest(self) -> TimestampedFrame | None:
        return self._latest

    def close(self) -> None:
        self._stop.set()
        self._thread.join()


@pytest.fixture
def live(monkeypatch):
    monkeypatch.setattr(_LiveStream, "start_ts", time.perf_counter() + 0.05)
    monkeypatch.setattr(_LiveStream, "latency_s", {"111f": 0.09, "0002": 0.03})  # camera A arrives 60 ms after B
    monkeypatch.setattr(_LiveStream, "frames", {})
    for module in (calibrate_stereo, run_stage1_tracker):
        monkeypatch.setattr(module, "CameraStream", _LiveStream)
    return _LiveStream


class _Window:
    """Replaces the OpenCV window: answers waitKey and keeps what was shown."""

    def __init__(self, monkeypatch, key) -> None:
        self.shown = 0
        self._key = key
        self._deadline = time.perf_counter() + 6.0
        monkeypatch.setattr(cv2, "namedWindow", lambda *_: None)
        monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
        monkeypatch.setattr(cv2, "imshow", self._imshow)
        monkeypatch.setattr(cv2, "waitKey", self._wait_key)

    def _imshow(self, _name: str, image: np.ndarray) -> None:
        assert image.ndim == 3
        self.shown += 1

    def _wait_key(self, _delay: int) -> int:
        assert time.perf_counter() < self._deadline, "the loop never finished"
        return self._key(self)


class _Captured(Exception):
    pass


@pytest.fixture
def captured(monkeypatch):
    """Frame numbers of the captured pairs; the solver is replaced, because the pictures hold no real board."""
    pairs: list[tuple[int, int]] = []

    def solve(_board, samples, *_args, **_kwargs):
        pairs.extend((int(a[0, 0]), int(b[0, 0])) for a, _, b, _ in samples)
        raise _Captured

    def detect(_detector, image):
        return np.full((8, 2), image[0, 0, 0], dtype=np.float32), np.arange(8, dtype=np.int32)

    monkeypatch.setattr(calibrate_stereo, "detect_charuco", detect)
    monkeypatch.setattr(calibrate_stereo, "solve_stereo_calibration", solve)
    return pairs


def _stereo_args(tmp_path: Path, sources: tuple[str, str], *extra: str) -> list[str]:
    K = [[60.0, 0.0, 31.5], [0.0, 60.0, 23.5], [0.0, 0.0, 1.0]]
    intr = {
        name: {"size": [64, 48], "matrix": K, "distortions": [0.0] * 5, "source": f"{src}?width=64&height=48"}
        for name, src in zip(("111f", "0002"), sources)
    }
    path = tmp_path / "intrinsics.json"
    path.write_text(json.dumps(intr), encoding="utf-8")
    return ["stereo", "--intrinsics", str(path), "--out", str(tmp_path / "calibration.toml"), *extra]


def test_twincam_pairs_when_camera_a_arrives_later(tmp_path, monkeypatch, live, captured) -> None:
    _Window(monkeypatch, lambda _: ord(" "))
    with pytest.raises(_Captured):
        calibrate_stereo.main(_stereo_args(tmp_path, TWINCAM, "--target-pairs", "12"))
    assert len(captured) == 12
    assert all(a == b for a, b in captured)


@pytest.mark.parametrize("sources", [TWINCAM, ORDINARY])
def test_window_stays_alive_without_pairs(tmp_path, monkeypatch, capsys, live, captured, sources) -> None:
    monkeypatch.setattr(calibrate_stereo, "NO_PAIR_HINT_S", 0.5, raising=False)
    live.frames = {"111f": 1}  # camera A stops at once, so only the first frames can pair
    window = _Window(monkeypatch, lambda w: ord("q") if w.shown >= 10 else 255)
    assert calibrate_stereo.main(_stereo_args(tmp_path, sources, "--cam-a-delay-ms", "0")) == 1
    assert window.shown > 3
    assert capsys.readouterr().out.count("No synchronized pairs") == 1


def test_ordinary_cameras_pair_as_before(tmp_path, monkeypatch, captured) -> None:
    """The loop has to give the pairs that a plain wait_latest() + SyncBuffer.match() loop gives."""
    rng = np.random.default_rng(5)
    frames_a = [TimestampedFrame(i, i * PERIOD_S + rng.uniform(0.0, 0.02), _image(i)) for i in range(120)]
    frames_b = [TimestampedFrame(i, i * PERIOD_S + rng.uniform(0.0, 0.06), _image(i)) for i in range(120)]

    class Scripted:
        def __init__(self, calib, *_args, on_frame_buffer=None, **_kwargs) -> None:
            if calib.name == "111f":
                Scripted.sink = on_frame_buffer
            else:
                assert on_frame_buffer is None
            self._steps = iter(frames_b)
            self._fed = 0

        def wait_latest(self, timeout_s: float = 0.05) -> TimestampedFrame | None:
            frame_b = next(self._steps, None)
            while frame_b is not None and self._fed < len(frames_a) and frames_a[self._fed].ts <= frame_b.ts:
                Scripted.sink.push_a(frames_a[self._fed])
                self._fed += 1
            if frame_b is None:
                raise _Captured
            return frame_b

        def get_latest(self) -> None:
            return None

        def close(self) -> None:
            pass

    Scripted.sink = SyncBuffer(maxlen=45)
    reference, expected = Scripted(SimpleNamespace(name="0002")), []
    with pytest.raises(_Captured):
        while True:
            pair = Scripted.sink.match(reference.wait_latest(), delay_ms=8.0, max_sync_err_ms=12.0)
            if pair is not None:
                expected.append((pair.frame_a.frame_id, pair.frame_b.frame_id))
    assert 20 < len(expected) < 110

    monkeypatch.setattr(calibrate_stereo, "CameraStream", Scripted)
    _Window(monkeypatch, lambda _: ord(" "))
    limits = ("--cam-a-delay-ms", "8", "--max-sync-err-ms", "12", "--target-pairs", str(len(expected)))
    with pytest.raises(_Captured):
        calibrate_stereo.main(_stereo_args(tmp_path, ORDINARY, *limits))
    assert captured == expected


@pytest.mark.parametrize(
    ("sources", "warned"), [((TWINCAM[0], ORDINARY[1]), True), ((ORDINARY[0], TWINCAM[1]), True), (TWINCAM, False), (ORDINARY, False)]
)
def test_one_twincam_camera_asks_for_a_new_delay(tmp_path, monkeypatch, capsys, live, captured, sources, warned) -> None:
    _Window(monkeypatch, lambda _: ord("q"))
    assert calibrate_stereo.main(_stereo_args(tmp_path, sources)) == 1
    assert ("only one camera is TwinCam" in capsys.readouterr().out) is warned


def _stage1_calibration(tmp_path: Path) -> Path:
    K = [[60.0, 0.0, 31.5], [0.0, 60.0, 23.5], [0.0, 0.0, 1.0]]
    intr = {"size": [64, 48], "matrix": K, "distortions": [0.0] * 5}
    stereo = {
        "rotation": [0.0, 0.5, 0.0], "translation": [500.0, 0.0, 0.0],
        "world_orientation": np.eye(3).tolist(), "world_position": [-500.0, 0.0, 0.0],
        "reprojection_error_px": 0.3, "reprojection_error_cam_a_px": 0.3, "reprojection_error_cam_b_px": 0.3,
        "n_pairs_used": 20, "n_pairs_rejected": 0, "separation_mm": 500.0, "convergence_deg": 28.0,
    }  # fmt: skip
    path = tmp_path / "calibration.toml"
    write_calibration_toml(path, intr, intr, stereo, BoardConfig(), 0, 1, False, *TWINCAM)
    return path


@pytest.fixture
def estimator(monkeypatch):
    pose = Pose2DResult(np.zeros((26, 2)), np.zeros(26), None, 0.1, False)
    fake = SimpleNamespace(active_providers={"detector": "fake", "pose": "fake"}, infer=lambda *_, **__: pose)
    monkeypatch.setattr(run_stage1_tracker, "Halpe26PoseEstimator", lambda **_: fake)


def test_stage1_pairs_twincam_when_camera_a_arrives_later(tmp_path, live, estimator) -> None:
    args = ["--calibration", str(_stage1_calibration(tmp_path)), "--out-dir", str(tmp_path), "--no-gui", "--duration", "1"]
    assert run_stage1_tracker.main(args) == 0
    summary = json.loads((tmp_path / "stage1_summary.json").read_text(encoding="utf-8"))
    assert summary["frames_processed"] > 15
    assert summary["stage_medians_ms"]["abs_sync_err_ms"] < 0.01


def test_stage1_can_be_quit_without_pairs(tmp_path, monkeypatch, capsys, live, estimator) -> None:
    monkeypatch.setattr(run_stage1_tracker, "NO_PAIR_HINT_S", 0.3, raising=False)
    live.frames = {"111f": 0}
    window = _Window(monkeypatch, lambda _: ord("q"))
    args = ["--calibration", str(_stage1_calibration(tmp_path)), "--out-dir", str(tmp_path), "--duration", "3"]
    started = time.perf_counter()
    assert run_stage1_tracker.main(args) == 0
    assert time.perf_counter() - started < 2.0
    assert window.shown == 1
    assert "No synchronized pairs" in capsys.readouterr().out


def test_space_pressed_before_the_first_pair_is_kept(tmp_path, monkeypatch, capsys, live) -> None:
    monkeypatch.setattr(_LiveStream, "latency_s", {"111f": 0.8, "0002": 0.03})
    monkeypatch.setattr(calibrate_stereo, "detect_charuco", lambda *_: (np.zeros((8, 2), np.float32), np.arange(8)))
    keys = iter([ord(" ")])
    _Window(monkeypatch, lambda _: next(keys, -1))
    calibrate_stereo.main(_stereo_args(tmp_path, TWINCAM, "--target-pairs", "1"))
    assert "Captured pair 1/1" in capsys.readouterr().out
