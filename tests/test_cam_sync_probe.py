"""Unit tests for cam_sync_probe URL/index parsing, capture path, and sync offset sign."""

from __future__ import annotations

import threading
import unittest
from collections import deque
from unittest import mock

import cv2
import numpy as np

from cam_sync_probe import CameraReader, detect_flash_edge_ms, parse_args
from tracker_stage1.capture import TimestampedFrame
from tracker_stage2.sync_engine import FreshASyncBuffer


def _make_blank_reader(label: str) -> CameraReader:
    """Create a CameraReader instance without opening hardware/network for unit tests."""
    reader = CameraReader.__new__(CameraReader)
    reader.source = 0
    reader.is_url = False
    reader.index = 0
    reader.label = label
    reader._lock = threading.Lock()
    reader._stop = threading.Event()
    reader._latest_frame = None
    reader._latest_ts = 0.0
    reader._luma_samples = deque(maxlen=4000)
    reader._frame_timestamps = deque(maxlen=4000)
    reader._read_failures = 0
    reader.cap = None
    reader._thread = None
    reader._url_capture = None
    reader.actual_width = 0
    reader.actual_height = 0
    reader.reported_fps = 0.0
    return reader


class TestCamSyncProbe(unittest.TestCase):
    def test_parse_args_indices_urls_and_aliases(self) -> None:
        defaults = parse_args([])
        self.assertEqual(defaults.cam_a, 0)
        self.assertEqual(defaults.cam_b, 1)
        self.assertEqual(defaults.backend, "dshow")
        self.assertFalse(defaults.list)

        ints = parse_args(["--cam-a", "0", "--cam-b", "2"])
        self.assertEqual(ints.cam_a, 0)
        self.assertEqual(ints.cam_b, 2)

        urls = parse_args(
            [
                "--cam-a",
                "http://127.0.0.1:8081/video",
                "--cam-b",
                "rtsp://192.168.1.50:8554/live",
            ]
        )
        self.assertEqual(urls.cam_a, "http://127.0.0.1:8081/video")
        self.assertEqual(urls.cam_b, "rtsp://192.168.1.50:8554/live")

        alias_urls = parse_args(
            [
                "--cam0",
                "http://127.0.0.1:8081/video",
                "--cam1",
                "http://127.0.0.1:8082/video",
            ]
        )
        self.assertEqual(alias_urls.cam_a, "http://127.0.0.1:8081/video")
        self.assertEqual(alias_urls.cam_b, "http://127.0.0.1:8082/video")

        alias_ints = parse_args(["--cam0", "0", "--cam1", "2"])
        self.assertEqual(alias_ints.cam_a, 0)
        self.assertEqual(alias_ints.cam_b, 2)

        with self.assertRaises(SystemExit):
            parse_args(["--cam-a", "ftp://127.0.0.1/video"])

    def test_camera_reader_url_uses_latest_frame_capture_and_ffmpeg(self) -> None:
        fake_frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
        mock_cap = mock.MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, fake_frame)
        mock_cap.get.return_value = 30.0

        with mock.patch("tracker_stage1.capture.cv2.VideoCapture", return_value=mock_cap) as vc:
            reader = CameraReader(
                "http://127.0.0.1:8081/video",
                640,
                480,
                30,
                cv2.CAP_DSHOW,
                "CamA",
            )
            try:
                vc.assert_called_once_with("http://127.0.0.1:8081/video", cv2.CAP_FFMPEG)
                mock_cap.set.assert_called_once_with(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.assertTrue(reader.is_url)
                self.assertIsNone(reader.index)
                self.assertEqual(reader.source, "http://127.0.0.1:8081/video")
                self.assertEqual(reader.actual_width, 1280)
                self.assertEqual(reader.actual_height, 720)
                frame, ts = reader.get_latest()
                self.assertIsNotNone(frame)
                self.assertGreater(ts, 0.0)
                self.assertTrue(len(reader.get_luma_window(0.0, ts + 1.0)) >= 1)
            finally:
                reader.close()

    def test_camera_reader_int_preserves_backend_and_props(self) -> None:
        fake_frame = np.full((480, 640, 3), 25, dtype=np.uint8)
        mock_cap = mock.MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, fake_frame)

        def fake_get(prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 640.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 480.0
            if prop == cv2.CAP_PROP_FPS:
                return 30.0
            return 0.0

        mock_cap.get.side_effect = fake_get

        with mock.patch("cam_sync_probe.cv2.VideoCapture", return_value=mock_cap) as vc:
            reader = CameraReader(2, 640, 480, 30, cv2.CAP_MSMF, "CamB")
            try:
                vc.assert_called_once_with(2, cv2.CAP_MSMF)
                self.assertFalse(reader.is_url)
                self.assertEqual(reader.index, 2)
                self.assertEqual(reader.source, 2)
                mock_cap.set.assert_any_call(cv2.CAP_PROP_BUFFERSIZE, 1)
                mock_cap.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 640)
                mock_cap.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                mock_cap.set.assert_any_call(cv2.CAP_PROP_FPS, 30)
            finally:
                reader.close()

    def test_flash_edge_offset_sign_matches_sync_engine(self) -> None:
        dark = np.full((120, 160, 3), 10, dtype=np.uint8)
        bright = np.full((120, 160, 3), 240, dtype=np.uint8)

        for lat_a_ms, lat_b_ms in ((40.0, 120.0), (110.0, 60.0)):
            cam_a = _make_blank_reader("CamA")
            cam_b = _make_blank_reader("CamB")
            t_flip = 10.0

            for dt_ms in (-150.0, -100.0, -50.0):
                cam_a._record_frame(dark, t_flip + dt_ms * 0.001)
                cam_b._record_frame(dark, t_flip + dt_ms * 0.001)

            cam_a._record_frame(dark, t_flip + (lat_a_ms - 10.0) * 0.001)
            cam_a._record_frame(bright, t_flip + lat_a_ms * 0.001)
            cam_a._record_frame(bright, t_flip + (lat_a_ms + 20.0) * 0.001)

            cam_b._record_frame(dark, t_flip + (lat_b_ms - 10.0) * 0.001)
            cam_b._record_frame(bright, t_flip + lat_b_ms * 0.001)
            cam_b._record_frame(bright, t_flip + (lat_b_ms + 20.0) * 0.001)

            la = detect_flash_edge_ms(cam_a, t_flip)
            lb = detect_flash_edge_ms(cam_b, t_flip)
            self.assertIsNotNone(la)
            self.assertIsNotNone(lb)
            assert la is not None and lb is not None
            measured_offset_ms = lb - la
            expected_offset_ms = lat_b_ms - lat_a_ms
            self.assertAlmostEqual(measured_offset_ms, expected_offset_ms, places=3)

            buf = FreshASyncBuffer()
            buf.push_a(TimestampedFrame(frame_id=1, ts=t_flip + lat_a_ms * 0.001, image=bright))
            buf.push_b(TimestampedFrame(frame_id=1, ts=t_flip + lat_b_ms * 0.001, image=bright))
            # Push a slightly later Cam B frame so candidate_a.ts + delay_s <= latest_b_ts holds
            # even under float rounding when delay_s == lat_b - lat_a.
            buf.push_b(TimestampedFrame(frame_id=2, ts=t_flip + (lat_b_ms + 5.0) * 0.001, image=bright))

            pair = buf.try_pop_pair(delay_ms=measured_offset_ms, max_sync_err_ms=5.0)
            self.assertIsNotNone(pair)
            assert pair is not None
            self.assertEqual(pair.frame_b.frame_id, 1)
            self.assertLess(abs(pair.sync_err_ms), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
