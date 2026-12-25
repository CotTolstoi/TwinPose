"""Stop, closing the launcher and a killed tracker must not lose a recording. Uses a real tracker process with fake cameras."""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QProcess, QTimer
from PySide6.QtWidgets import QApplication

import calibrate_stereo
import run_stage2_fbt
import twinpose_launcher as tl
from tracker_stage2.alignment import WorldAlignment
from tracker_stage2.gestures import GestureEvent
from tracker_stage2.roi_pose_tracker import RoiPose2DResult
from tracker_stage2.video_session import DualVideoReader

REPO = Path(__file__).resolve().parent.parent
SIZE = (320, 240)
PHONE = "twincam://10.0.0.{}"


# --- Fake cameras and pose model, also used by the child process ------------------------------------------------------


class FakeCamera:
    """30 FPS of moving noise, which fills the video file about as fast as a real camera does."""

    def __init__(self, latency_s: float = 0.0) -> None:
        self.latency_s = latency_s
        self._noise = np.random.default_rng(0).integers(0, 255, (SIZE[1], SIZE[0], 3), dtype=np.uint8)
        self.last_frame_ts: float | None = None
        self._start = time.perf_counter()
        self._count = 0

    def read(self) -> tuple[bool, np.ndarray]:
        self._count += 1
        due = self._start + self._count / 30.0
        time.sleep(max(0.0, due - time.perf_counter()))
        self.last_frame_ts = due - self.latency_s
        return True, np.roll(self._noise, 7 * self._count, axis=1)

    def release(self) -> None:
        pass


class FakePoseTracker:
    active_providers = {"detector": ["fake"], "pose": ["fake"]}

    def __init__(self, **_kwargs: object) -> None:
        self.roi_hits: dict[str, int] = {}
        self.yolox_calls: dict[str, int] = {}
        self.forced_lower_redetects: dict[str, int] = {}

    def infer(self, _image: np.ndarray, camera_key: str = "cam") -> RoiPose2DResult:
        return RoiPose2DResult(np.zeros((26, 2)), np.zeros(26), None, 1.0, False, False)

    def infer_batch(self, images: dict[str, np.ndarray]) -> dict[str, RoiPose2DResult]:
        return {key: self.infer(image) for key, image in images.items()}

    def warmup(self, *_args: object) -> None:
        pass

    def reset_camera(self, _key: str) -> None:
        pass

    def get_stats(self) -> dict[str, dict[str, float | int]]:
        return {}


def install_fakes(monkeypatch: pytest.MonkeyPatch, latency_s: float = 0.0) -> None:
    from tracker_stage1 import capture

    def open_fake(*_args: object, **_kwargs: object) -> tuple[FakeCamera, np.ndarray, float]:
        camera = FakeCamera(latency_s)
        return camera, camera.read()[1], 30.0

    monkeypatch.setattr(capture, "_open_capture_device", open_fake)
    if latency_s > 0.0:
        monkeypatch.setattr(capture, "_frame_timestamp", lambda cap: cap.last_frame_ts)
    monkeypatch.setattr(run_stage2_fbt, "RoiPoseTracker", FakePoseTracker)


def write_calibration(path: Path, source_a: str = "cam_a", source_b: str = "cam_b", error_px: float = 0.4) -> None:
    def intrinsics(source: str) -> dict[str, object]:
        K = [[250.0, 0.0, 159.5], [0.0, 250.0, 119.5], [0.0, 0.0, 1.0]]
        return {"index": 0, "size": list(SIZE), "matrix": K, "distortions": [0.0] * 5, "source": source}

    pose = dict(world_orientation=np.eye(3).tolist(), world_position=[-500.0, 0.0, 0.0], reprojection_error_px=error_px,
                reprojection_error_cam_a_px=error_px, reprojection_error_cam_b_px=error_px, n_pairs_used=9,
                n_pairs_rejected=0, separation_mm=500.0, convergence_deg=0.0, rotation=[0.0] * 3,
                translation=[500.0, 0.0, 0.0])
    calibrate_stereo.write_calibration_toml(
        path, intrinsics(source_a), intrinsics(source_b), pose, calibrate_stereo.BoardConfig(),
        cam_a_index=0, cam_b_index=1, backup=False, cam_a_source=source_a, cam_b_source=source_b,
    )


def make_alignment(scale: float = 1.0) -> WorldAlignment:
    return WorldAlignment(M_cv_to_unity=np.diag([1.0, -1.0, 1.0]), origin_cv_mm=np.zeros(3), scale_factor=scale)


if __name__ == "__main__":  # the child process
    install_fakes(pytest.MonkeyPatch())
    raise SystemExit(run_stage2_fbt.main())


# --- Stop and close ---------------------------------------------------------------------------------------------------


def run_until(app: QApplication, condition: Callable[[], bool], timeout_s: float) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.002)
    return False


def recorded_rows(session: Path) -> int:
    path = session / "timestamps.csv"
    return max(0, path.read_bytes().count(b"\n") - 1) if path.is_file() else 0


@pytest.fixture
def recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[QApplication, tl.TwinPoseLauncher, Path]]:
    """A real launcher whose Start button has started a real tracker process that is recording."""
    app = QApplication.instance() or QApplication([])
    write_calibration(tmp_path / "calibration.toml")
    session = tmp_path / "session"
    build = tl.build_tracking_command

    def build_with_fakes(cfg: tl.LauncherConfig) -> list[str]:
        cmd = build(cfg)
        cmd[1] = str(Path(__file__).resolve())
        return cmd + ["--calibration", str(tmp_path / "calibration.toml"), "--alignment", str(tmp_path / "align.json"),
                      "--record-video-dir", str(session), "--out-dir", str(tmp_path / "out"), "--no-gui", "--dry-run"]

    monkeypatch.setattr(tl, "build_tracking_command", build_with_fakes)
    status = dict.fromkeys(("intrinsics", "calibration", "alignment", "slimevr_pipe"), True)
    monkeypatch.setattr(tl, "check_preflight_status", lambda _root: status)
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    win = tl.TwinPoseLauncher(config_path=tmp_path / "twinpose_config.json")
    win.show()
    win._record_video_chk.setChecked(True)
    win._start_btn.click()
    try:
        assert run_until(app, lambda: recorded_rows(session) >= 45, 120.0), win._log_view.toPlainText()
        yield app, win, session
    finally:
        win._process.kill()
        win._process.waitForFinished(5000)
        win.close()
        app.processEvents()


def check_complete(session: Path) -> None:
    meta = json.loads((session / "meta.json").read_text(encoding="utf-8"))
    with DualVideoReader(session) as reader:
        pairs = list(reader.iter_pairs())
        assert len(pairs) == len(reader) == meta["frames_written"] >= 45
    assert json.loads((session.parent / "out" / "stage2_summary.json").read_text())["frames_processed"] >= 45


@pytest.mark.parametrize("action", ["stop", "close"])
def test_stop_and_close_finish_the_recording_without_freezing(
    recording: tuple[QApplication, tl.TwinPoseLauncher, Path], action: str
) -> None:
    app, win, session = recording
    ticks = [time.perf_counter()]
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(time.perf_counter()))
    timer.start(5)

    win._stop_btn.click() if action == "stop" else win.close()
    assert win.isVisible()  # a closing window stays until the recording is safe
    assert run_until(app, lambda: win._process.state() == QProcess.ProcessState.NotRunning, 30.0)
    ticks.append(time.perf_counter())
    app.processEvents()

    assert win._process.exitStatus() == QProcess.ExitStatus.NormalExit and win._process.exitCode() == 0
    assert max(np.diff(ticks)) < 0.5
    assert win.isVisible() == (action == "stop")
    assert not tl.STOP_FILE.exists() and not win._kill_timer.isActive()
    check_complete(session)


def test_killed_recording_can_be_replayed(recording: tuple[QApplication, tl.TwinPoseLauncher, Path]) -> None:
    app, win, session = recording
    win._process.kill()
    assert run_until(app, lambda: win._process.state() == QProcess.ProcessState.NotRunning, 10.0)
    rows = recorded_rows(session)
    with DualVideoReader(session) as reader:
        assert len(reader) == rows
        first = [(pair.frame_a.ts, pair.frame_a.image.mean()) for pair in reader.iter_pairs()]
        again = [(pair.frame_a.ts, pair.frame_a.image.mean()) for pair in reader.iter_pairs()]
    assert first == again
    assert len(first) >= rows - 20, f"{len(first)} of {rows} pairs readable"
    print(f"{len(first)} of {rows} pairs readable")


def test_hanging_process_is_killed_after_the_grace_time(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    win = tl.TwinPoseLauncher(config_path=tmp_path / "twinpose_config.json")
    code = "import time; print('up', flush=True); time.sleep(60)"
    win._start_managed_command("Hang", [sys.executable, "-c", code, "--stop-file", str(tl.STOP_FILE)])
    assert run_until(app, lambda: bool(win._task_output_chunks), 20.0)
    win._stop_process()
    assert tl.STOP_FILE.exists() and win._kill_timer.remainingTime() > 5000
    win._kill_timer.start(100)
    assert run_until(app, lambda: win._process.state() == QProcess.ProcessState.NotRunning, 5.0)
    assert not tl.STOP_FILE.exists()
    win.close()


# --- The rest of a live run, in this process --------------------------------------------------------------------------


def run_live(tmp_path: Path, *extra: str) -> dict[str, object]:
    args = ["--calibration", str(tmp_path / "calibration.toml"), "--alignment", str(tmp_path / "align.json"),
            "--out-dir", str(tmp_path / "out"), "--no-gui", "--dry-run", *extra]
    assert run_stage2_fbt.main(args) == 0
    return json.loads((tmp_path / "out" / "stage2_summary.json").read_text(encoding="utf-8"))


def test_live_run_reports_age_and_holds_gesture_buttons(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exact capture times 100 ms in the past: an 80 ms press was released on the next loop pass."""
    install_fakes(monkeypatch, latency_s=0.1)
    write_calibration(tmp_path / "calibration.toml", PHONE.format(1), PHONE.format(2))
    make_alignment().save(tmp_path / "align.json")

    class OnePress:
        frames = 0

        def update(self, *_args: object) -> tuple[list[GestureEvent], None]:
            self.frames += 1
            press = GestureEvent("mute", "osc_input", "/input/Voice", pulse_ms=80.0, ts=0.0)
            return ([press] if self.frames == 10 else []), None

    sent: list[tuple[int, float]] = []
    monkeypatch.setattr(run_stage2_fbt, "_build_gesture_detector", lambda _args: (OnePress(), None))
    send = run_stage2_fbt.VRChatOSCSender.send_input_int
    monkeypatch.setattr(
        run_stage2_fbt.VRChatOSCSender,
        "send_input_int",
        lambda self, address, value: sent.append((value, time.perf_counter())) or send(self, address, value),
    )
    summary = run_live(tmp_path, "--duration", "1.5")

    assert [value for value, _ in sent] == [1, 0]
    assert 0.075 <= sent[1][1] - sent[0][1] <= 0.25
    age = summary["frame_age_ms"]
    assert age["measured_from"] == "capture" and 95.0 <= age["p50"] <= 200.0
    assert age["count"] == summary["frames_processed"]
    assert summary["cam_a_frames_skipped"] >= 0


def test_skipped_cam_a_frames_are_counted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install_fakes(monkeypatch, latency_s=0.02)
    write_calibration(tmp_path / "calibration.toml", PHONE.format(1), PHONE.format(2))

    def slow(self: FakePoseTracker, images: dict[str, np.ndarray]) -> dict[str, RoiPose2DResult]:
        time.sleep(0.1)
        return {key: self.infer(image) for key, image in images.items()}

    monkeypatch.setattr(FakePoseTracker, "infer_batch", slow)
    summary = run_live(tmp_path, "--duration", "1.5")
    # 30 FPS in, 10 Hz out: about two of three frames.
    assert summary["cam_a_frames_skipped"] >= summary["frames_processed"]
    assert "frame_age_ms" not in summary  # without a T-pose nothing is sent


def test_new_tpose_reaches_the_session_and_replay_stays_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fakes(monkeypatch)
    write_calibration(tmp_path / "calibration.toml")
    make_alignment(1.0).save(tmp_path / "align.json")
    new, steps = make_alignment(2.0), []

    def step(*_args: object, **_kwargs: object) -> WorldAlignment | None:
        steps.append(1)
        return new if len(steps) == 5 else None

    monkeypatch.setattr(run_stage2_fbt.TposeCalibrator, "step", step)
    session = tmp_path / "session"
    run_live(tmp_path, "--duration", "1", "--record-video-dir", str(session))
    assert json.loads((session / "tpose_alignment.json").read_text())["scale_factor"] == 2.0

    before = (session / "tpose_alignment.json").read_bytes()
    steps.clear()
    new = make_alignment(3.0)
    summaries = [
        run_stage2_fbt.main(["--replay-video-dir", str(session), "--no-gui", "--dry-run", "--alignment",
                             str(tmp_path / "other.json"), "--out-dir", str(tmp_path / f"replay{i}")])
        or json.loads((tmp_path / f"replay{i}" / "stage2_summary.json").read_text())
        for i in range(2)
    ]
    assert (session / "tpose_alignment.json").read_bytes() == before
    for summary in summaries:
        assert "frame_age_ms" not in summary and "cam_a_frames_skipped" not in summary
        assert summary["frames_processed"] == summary["video_replay"]["pairs_total"]
    assert summaries[0]["inter_frame_delta_ms"] == summaries[1]["inter_frame_delta_ms"]


def test_stop_file_ends_a_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install_fakes(monkeypatch)
    write_calibration(tmp_path / "calibration.toml")
    (tmp_path / "stop").touch()
    assert run_live(tmp_path, "--stop-file", str(tmp_path / "stop"))["frames_processed"] == 0


@pytest.mark.parametrize(
    ("src_a", "src_b", "sync_mode", "expected"),
    [
        (PHONE.format(1), PHONE.format(2) + "?fps=120", "fresh_a", "cam_b runs at 120 FPS and cam_a at 30"),
        (PHONE.format(1), PHONE.format(2) + "?fps=120", "latest_b", None),
        (PHONE.format(1) + "?fps=120", PHONE.format(2), "fresh_a", None),
        (PHONE.format(1), PHONE.format(2), "fresh_a", None),
        (PHONE.format(1), "http://10.0.0.2:8080/video", "fresh_a", "Delay / Sync Probe again"),
        (0, PHONE.format(2), "fresh_a", "Delay / Sync Probe again"),
        (0, 1, "fresh_a", None),
    ],
)
def test_source_warnings(src_a: int | str, src_b: int | str, sync_mode: str, expected: str | None) -> None:
    messages = run_stage2_fbt._live_source_warnings(src_a, src_b, sync_mode)
    assert len(messages) == (expected is not None)
    assert expected is None or expected in messages[0]


def test_start_warnings_reach_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    install_fakes(monkeypatch)
    write_calibration(tmp_path / "calibration.toml", "cam_a", PHONE.format(2), error_px=12.3)
    run_live(tmp_path, "--duration", "0.1")
    err = capsys.readouterr().err
    assert "reprojection error of 12.3 px" in err and "only one camera is TwinCam" in err
    write_calibration(tmp_path / "calibration.toml", error_px=9.9)
    run_live(tmp_path, "--duration", "0.1")
    assert "WARNING" not in capsys.readouterr().err


@pytest.mark.parametrize(("side", "expected"), [("a", "capture"), ("b", "arrival")])
def test_frame_age_depends_on_camera_a(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, expected: str
) -> None:
    install_fakes(monkeypatch)
    ordinary = "http://192.0.2.9:8080/video"
    sources = (PHONE.format(1), ordinary) if side == "a" else (ordinary, PHONE.format(2))
    write_calibration(tmp_path / "calibration.toml", *sources)
    make_alignment().save(tmp_path / "align.json")
    assert run_live(tmp_path, "--duration", "0.7")["frame_age_ms"]["measured_from"] == expected


def test_damaged_last_row_costs_only_that_row(tmp_path: Path) -> None:
    head = "pair_idx,frame_id_a,frame_id_b,ts_a,ts_b,sync_err_ms\n0,1,1,1.0,1.0,0.0\n"
    (tmp_path / "meta.json").write_text('{"cam_a_file": "a.avi", "cam_b_file": "b.avi"}')
    for tail in ("1,2", "1,2,2,1.0,"):
        (tmp_path / "timestamps.csv").write_text(head + tail)
        assert len(rows_of(tmp_path)) == 1
    (tmp_path / "timestamps.csv").write_text(head + "1,2\n2,3,3,1.1,1.1,0.0\n")
    with pytest.raises((TypeError, ValueError)):
        rows_of(tmp_path)


def rows_of(session: Path) -> list[object]:
    reader = object.__new__(DualVideoReader)
    try:
        reader.__init__(session)
    except (OSError, RuntimeError):  # there is no video here
        pass
    return reader._rows
