"""Use of a TwinCam calibration at another frame size or zoom."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import calibrate_stereo
import run_stage2_fbt
from tracker_stage1.calibration import CameraCalibration, calibration_for_source
from tracker_stage2.video_session import DualVideoReader

PHONE = "twincam://10.0.0.2"
FULL_43 = "?width=1280&height=960"


def make_camera(width: int = 1280, height: int = 720, source: int | str | None = PHONE) -> CameraCalibration:
    rvec, tvec = np.array([[0.1], [-0.3], [0.02]]), np.array([[150.0], [-80.0], [400.0]])
    R, _ = cv2.Rodrigues(rvec)
    return CameraCalibration(
        name="111f", index=0, width=width, height=height,
        K=np.array([[934.5, 0.0, 651.2], [0.0, 936.1, 352.8], [0.0, 0.0, 1.0]]),
        dist=np.array([0.06, -0.02, 0.001, -0.0005, 0.0]),
        rvec=rvec, tvec=tvec, R=R, P_norm=np.hstack([R, tvec]),
        world_position=(-R.T @ tvec).reshape(3), source=source,
    )


def project(cam: CameraCalibration) -> np.ndarray:
    points = np.random.default_rng(1).uniform((-900, -700, 2000), (900, 700, 4000), (200, 3))
    return cv2.projectPoints(points, cam.rvec, cam.tvec, cam.K, cam.dist)[0].reshape(-1, 2)


@pytest.mark.parametrize(
    ("options", "scale", "extra_rows"),
    [
        ("?width=1280&height=960", 1.0, 240),
        ("?width=640&height=480", 0.5, 240),
        ("?width=1440&height=1080", 1.125, 240),
        ("?width=1920&height=1080", 1.5, 0),
        ("?width=640&height=360", 0.5, 0),
    ],
)
def test_projection_moves_with_the_picture(options: str, scale: float, extra_rows: int) -> None:
    cam = make_camera()
    out = calibration_for_source(cam, PHONE + options)
    # Rows added on top first, then resizing: the edges of the picture stay edges, pixel centres are at +0.5.
    expected = (project(cam) + (0.5, 0.5 + extra_rows / 2)) * scale - 0.5
    np.testing.assert_allclose(project(out), expected, atol=1e-6)
    assert f"width={out.width}&height={out.height}" in options
    assert out.dist is cam.dist and out.P_norm is cam.P_norm
    assert cam.K[0, 0] == 934.5 and cam.width == 1280  # the original is untouched
    back = calibration_for_source(out, PHONE)
    np.testing.assert_allclose(back.K, cam.K, atol=1e-9)


def test_pixel_centres_agree_with_a_resized_image() -> None:
    cam = make_camera()
    y, x = np.mgrid[0:720, 0:1280]
    for px, py in ((651.2, 352.8), (200.3, 610.9)):
        blob = np.exp(-((x - px) ** 2 + (y - py) ** 2) / (2 * 8.0**2))
        small = cv2.resize(blob, (640, 360), interpolation=cv2.INTER_AREA)
        ys, xs = np.mgrid[0:360, 0:640]
        centre = np.array([(small * xs).sum(), (small * ys).sum()]) / small.sum()
        ray = np.linalg.solve(cam.K, (px, py, 1.0))
        half = calibration_for_source(cam, PHONE + "?width=640&height=360")
        np.testing.assert_allclose(centre, (half.K @ ray)[:2], atol=1e-3)


def test_zoom_scales_around_the_centre(capsys: pytest.CaptureFixture[str]) -> None:
    cam = make_camera(source=PHONE + "?zoom=1.25")
    out = calibration_for_source(cam, PHONE + "?zoom=2.5&width=640&height=480")
    centre, new_centre = np.array([639.5, 359.5]), np.array([319.5, 239.5])
    np.testing.assert_allclose(project(out), project(cam) - centre + new_centre, atol=1e-6)  # 2x zoom, half the size
    assert "1280x720 zoom 1.25 to 640x480 zoom 2.5" in capsys.readouterr().out


def test_nothing_to_convert(capsys: pytest.CaptureFixture[str]) -> None:
    for made, run in (
        (PHONE, "twincam://usb?iso=400"),
        (PHONE + "?zoom=2&pan_x=0.5", PHONE + "?zoom=2&pan_x=0.5"),
        (PHONE, "http://10.0.0.2:8080/video"),
        (PHONE, 0),
        # Not known to be TwinCam pictures: opening the stream refuses the other size.
        ("http://10.0.0.2:8080/video", PHONE + FULL_43),
        (None, PHONE + FULL_43),
    ):
        cam = make_camera(source=made)
        assert calibration_for_source(cam, run) is cam
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("made", "run", "message"),
    [
        (PHONE, PHONE + "?width=960&height=960", "neither 4:3 nor 16:9"),
        (PHONE, PHONE + "?camera_id=2", "another lens"),
        (PHONE + "?zoom=2", PHONE + "?zoom=2&pan_x=0.5", "shift"),
        (PHONE + "?zoom=2&pan_y=0.5", PHONE, "shift"),
        ("http://10.0.0.2:8080/video", PHONE + "?zoom=2", "does not say which zoom"),
        (None, PHONE + "?zoom=2", "does not say which zoom"),
    ],
)
def test_unknown_relations_are_refused(made: str | None, run: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        calibration_for_source(make_camera(source=made), run)


def test_unknown_calibration_aspect_is_refused() -> None:
    with pytest.raises(ValueError, match="1000x720 is neither"):
        calibration_for_source(make_camera(width=1000), PHONE)


class _Stop(Exception):
    pass


def _intrinsics() -> dict[str, object]:
    K = [[934.5, 0.0, 639.5], [0.0, 934.5, 359.5], [0.0, 0.0, 1.0]]
    return {"index": 0, "size": [1280, 720], "matrix": K, "distortions": [0.0] * 5, "source": PHONE}


def test_replayed_session_uses_the_size_it_was_recorded_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pose = dict(world_orientation=np.eye(3).tolist(), world_position=[-500.0, 0.0, 0.0], reprojection_error_px=0.4,
                reprojection_error_cam_a_px=0.4, reprojection_error_cam_b_px=0.4, n_pairs_used=9, n_pairs_rejected=0,
                separation_mm=500.0, convergence_deg=0.0, rotation=[0.0] * 3, translation=[500.0, 0.0, 0.0])
    calibrate_stereo.write_calibration_toml(
        tmp_path / "calibration.toml", _intrinsics(), _intrinsics(), pose, calibrate_stereo.BoardConfig(),
        cam_a_index=0, cam_b_index=1, backup=False, cam_a_source=PHONE, cam_b_source=PHONE,
    )
    (tmp_path / "timestamps.csv").write_text("pair_idx,frame_id_a,frame_id_b,ts_a,ts_b,sync_err_ms\n")
    (tmp_path / "meta.json").write_text(json.dumps({"cam_a_source": PHONE + FULL_43, "cam_b_source": PHONE}))
    assert len(DualVideoReader(tmp_path)) == 0

    def stop(**_kwargs: object) -> None:
        raise _Stop

    monkeypatch.setattr(run_stage2_fbt, "RoiPoseTracker", stop)
    with pytest.raises(_Stop):
        run_stage2_fbt.run_live(run_stage2_fbt.parse_args(["--replay-video-dir", str(tmp_path), "--no-gui"]))
    out = capsys.readouterr().out
    assert "converted from 1280x720 zoom 1 to 1280x960 zoom 1" in out
    assert "1280x960), Cam B" in out and "1280x720), separation" in out
    assert "Reprojection limit" not in out

    half = "?width=640&height=480"
    meta = {"cam_a_source": PHONE + half, "cam_b_source": PHONE, "width_a": 640, "height_a": 480}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(_Stop):
        run_stage2_fbt.run_live(run_stage2_fbt.parse_args(["--replay-video-dir", str(tmp_path), "--no-gui"]))
    assert "Reprojection limit scaled with the picture: 12 -> 6.0 px" in capsys.readouterr().out

    (tmp_path / "meta.json").write_text(json.dumps({"width_a": 640, "height_a": 480}))
    with pytest.raises(ValueError, match="recorded video is 640x480"):
        run_stage2_fbt.run_live(run_stage2_fbt.parse_args(["--replay-video-dir", str(tmp_path), "--no-gui"]))


def test_stereo_calibration_converts_the_mono_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "intrinsics.json").write_text(json.dumps({"111f": _intrinsics(), "0002": _intrinsics()}))
    opened = []

    def stream(calib: CameraCalibration, **_kwargs: object) -> None:
        opened.append(calib)
        raise _Stop

    monkeypatch.setattr(calibrate_stereo, "CameraStream", stream)
    args = calibrate_stereo.build_parser().parse_args(
        ["stereo", "--intrinsics", str(tmp_path / "intrinsics.json"), "--cam0", PHONE + FULL_43, "--cam1", PHONE]
    )
    with pytest.raises(_Stop):
        calibrate_stereo.run_stereo(args)
    assert (opened[0].width, opened[0].height, opened[0].K[1, 2]) == (1280, 960, 479.5)


@pytest.mark.parametrize(
    ("made", "run"),
    [("", "?fps=120"), ("?fps=60", ""), ("?fps=120", "?fps=120&width=640&height=480")],
)
def test_fast_modes_show_another_part_of_the_scene(made: str, run: str) -> None:
    with pytest.raises(ValueError, match="above 30 FPS"):
        calibration_for_source(make_camera(source=PHONE + made), PHONE + run)


def test_same_fast_mode_and_pan_without_zoom_are_accepted() -> None:
    cam = make_camera(source=PHONE + "?fps=120")
    assert calibration_for_source(cam, PHONE + "?fps=120&pan_x=0.5") is cam
    assert calibration_for_source(cam, PHONE + "?fps=240&width=1920&height=1080").K[0, 0] == pytest.approx(934.5 * 1.5)
