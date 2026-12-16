"""Unit tests for HTTP/RTSP stream source parsing, safe backups, and CLI arguments."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from calibrate_stereo import BoardConfig, build_parser, write_calibration_toml
from run_stage2_fbt import parse_args as parse_stage2_args
from tracker_stage1.calibration import (
    backup_file,
    is_stream_url,
    load_calibration,
    parse_camera_source,
)
from tracker_stage1.capture import LatestFrameCapture, _open_capture_device


class TestStreamSourcesAndBackups(unittest.TestCase):
    def test_parse_camera_source_and_is_stream_url(self) -> None:
        self.assertEqual(parse_camera_source(0), 0)
        self.assertEqual(parse_camera_source("0"), 0)
        self.assertEqual(parse_camera_source(" 2 "), 2)
        self.assertFalse(is_stream_url(0))
        self.assertFalse(is_stream_url(2))

        url_http = "http://127.0.0.1:8081/video"
        url_rtsp = "rtsp://192.168.1.50:8554/live"
        self.assertEqual(parse_camera_source(f"  {url_http}  "), url_http)
        self.assertEqual(parse_camera_source(url_rtsp), url_rtsp)
        self.assertTrue(is_stream_url(url_http))
        self.assertTrue(is_stream_url(url_rtsp))

        for bad in ("", "   ", "-1", True, "ftp://127.0.0.1/video", "abc"):
            with self.assertRaises(ValueError):
                parse_camera_source(bad)  # type: ignore[arg-type]

    def test_backup_file_does_not_clobber_existing_bak(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "intrinsics.json"
            self.assertIsNone(backup_file(target))

            target.write_text('{"v": 1}', encoding="utf-8")
            bak1 = backup_file(target)
            self.assertEqual(bak1, root / "intrinsics.json.bak")
            assert bak1 is not None
            self.assertEqual(bak1.read_text(encoding="utf-8"), '{"v": 1}')

            target.write_text('{"v": 2}', encoding="utf-8")
            bak2 = backup_file(target)
            self.assertIsNotNone(bak2)
            assert bak2 is not None
            self.assertNotEqual(bak2, bak1)
            self.assertTrue(bak2.name.startswith("intrinsics.json."))
            self.assertTrue(bak2.name.endswith(".bak"))
            self.assertEqual(bak1.read_text(encoding="utf-8"), '{"v": 1}')
            self.assertEqual(bak2.read_text(encoding="utf-8"), '{"v": 2}')

    def test_write_and_load_calibration_toml_with_stream_sources(self) -> None:
        intr_a = {
            "size": [1280, 720],
            "matrix": [[1000.0, 0.0, 639.5], [0.0, 1000.0, 359.5], [0.0, 0.0, 1.0]],
            "distortions": [0.0] * 5,
        }
        intr_b = {
            "size": [1280, 720],
            "matrix": [[1000.0, 0.0, 639.5], [0.0, 1000.0, 359.5], [0.0, 0.0, 1.0]],
            "distortions": [0.0] * 5,
        }
        stereo_res = {
            "rotation": [0.0, 0.2, 0.0],
            "translation": [500.0, 0.0, 100.0],
            "world_orientation": np.eye(3).tolist(),
            "world_position": [-500.0, 0.0, -100.0],
            "reprojection_error_px": 0.4,
            "reprojection_error_cam_a_px": 0.35,
            "reprojection_error_cam_b_px": 0.45,
            "n_pairs_used": 12,
            "n_pairs_rejected": 0,
            "separation_mm": 509.9,
            "convergence_deg": 11.4,
        }
        url0 = "http://127.0.0.1:8081/video"
        url1 = "http://127.0.0.1:8082/video"

        with tempfile.TemporaryDirectory() as tmpdir:
            toml_path = Path(tmpdir) / "calibration.toml"
            write_calibration_toml(
                toml_path,
                intr_a,
                intr_b,
                stereo_res,
                BoardConfig(),
                cam_a_index=0,
                cam_b_index=1,
                backup=False,
                cam_a_source=url0,
                cam_b_source=url1,
            )
            cams = load_calibration(toml_path)
            self.assertEqual(len(cams), 2)
            self.assertEqual(cams[0].effective_source, url0)
            self.assertEqual(cams[1].effective_source, url1)

    def test_cli_parsers_accept_urls_and_indices(self) -> None:
        cal_parser = build_parser()
        mono_url = cal_parser.parse_args(
            ["mono", "--cam", "a", "--source", "http://127.0.0.1:8081/video"]
        )
        self.assertEqual(mono_url.source, "http://127.0.0.1:8081/video")

        mono_idx = cal_parser.parse_args(["mono", "--cam", "b", "--index", "2"])
        self.assertEqual(mono_idx.index, 2)

        stereo_urls = cal_parser.parse_args(
            [
                "stereo",
                "--cam0",
                "http://127.0.0.1:8081/video",
                "--cam1",
                "http://127.0.0.1:8082/video",
            ]
        )
        self.assertEqual(stereo_urls.cam0, "http://127.0.0.1:8081/video")
        self.assertEqual(stereo_urls.cam1, "http://127.0.0.1:8082/video")

        s2_urls = parse_stage2_args(
            [
                "--cam0",
                "http://127.0.0.1:8081/video",
                "--cam1",
                "http://127.0.0.1:8082/video",
                "--blender-preview",
            ]
        )
        self.assertEqual(s2_urls.cam0, "http://127.0.0.1:8081/video")
        self.assertEqual(s2_urls.cam1, "http://127.0.0.1:8082/video")
        self.assertTrue(s2_urls.blender_preview)

        s2_ints = parse_stage2_args(["--cam0", "0", "--cam1", "2"])
        self.assertEqual(s2_ints.cam0, 0)
        self.assertEqual(s2_ints.cam1, 2)

    def test_url_capture_uses_ffmpeg_never_dshow(self) -> None:
        fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_cap = mock.MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, fake_frame)
        mock_cap.get.return_value = 30.0

        with mock.patch("tracker_stage1.capture.cv2.VideoCapture", return_value=mock_cap) as vc:
            cap, frame, fps = _open_capture_device(
                "http://127.0.0.1:8081/video",
                width=None,
                height=None,
                target_fps=30,
                label="test",
            )
            vc.assert_called_once_with("http://127.0.0.1:8081/video", cv2.CAP_FFMPEG)
            mock_cap.set.assert_called_once_with(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.assertEqual(frame.shape, (480, 640, 3))
            self.assertEqual(fps, 30.0)
            cap.release()

        with mock.patch("tracker_stage1.capture.cv2.VideoCapture", return_value=mock_cap) as vc:
            lfc = LatestFrameCapture("http://127.0.0.1:8082/video", label="test2")
            vc.assert_called_once_with("http://127.0.0.1:8082/video", cv2.CAP_FFMPEG)
            ok, img = lfc.read(timeout_s=0.1)
            self.assertTrue(ok)
            self.assertIsNotNone(img)
            lfc.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
