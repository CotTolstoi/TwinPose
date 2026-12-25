"""Automated verification suite for Stage 1 2-camera 3D pose tracking."""

from __future__ import annotations

import os
import ssl
import sys
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from tracker_stage1.calibration import (
    ROTATION_MODES,
    load_calibration,
    rotate_image,
    rotate_points,
    triangulate_keypoints,
    unrotate_points,
)
from tracker_stage1.capture import SyncBuffer, TimestampedFrame
from tracker_stage1 import pose_estimator as pe
from tracker_stage1.pose_estimator import GPU_EXECUTION_PROVIDERS, Halpe26PoseEstimator, init_body_with_feet

WORKSPACE_DIR = Path(__file__).resolve().parent
CALIBRATION_FILE = WORKSPACE_DIR / "calibration.toml"


class TestStage1Tracker(unittest.TestCase):
    def test_1_calibration_loader(self) -> None:
        toml_text = """[111f]
name = "111f"
id = "111f"
index = 0
size = [ 640, 480,]
matrix = [ [ 554.25, 0.0, 319.5,], [ 0.0, 554.25, 239.5,], [ 0.0, 0.0, 1.0,],]
distortions = [ 0.01, -0.02, 0.0, 0.0, 0.0,]
rotation = [ 0.0, 0.0, 0.0,]
translation = [ 0.0, 0.0, 0.0,]

[0002]
name = "0002"
id = "0002"
index = 2
size = [ 1280, 720,]
matrix = [ [ 910.0, 0.0, 639.5,], [ 0.0, 910.0, 359.5,], [ 0.0, 0.0, 1.0,],]
distortions = [ 0.02, 0.0, 0.0, 0.0, 0.0,]
rotation = [ 0.0, -0.5, 0.0,]
translation = [ 1200.0, 100.0, 760.0,]
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            fixture_path = Path(tmpdir) / "calibration.toml"
            fixture_path.write_text(toml_text, encoding="utf-8")
            cameras = load_calibration(fixture_path)

        self.assertEqual(len(cameras), 2)
        cam_a, cam_b = cameras[0], cameras[1]
        self.assertEqual(cam_a.name, "111f")
        self.assertEqual(cam_a.index, 0)
        self.assertEqual((cam_a.width, cam_a.height), (640, 480))
        self.assertAlmostEqual(float(cam_a.K[0, 0]), 554.25, places=4)
        self.assertTrue(np.allclose(cam_a.world_position, np.zeros(3), atol=1e-6))

        self.assertEqual(cam_b.name, "0002")
        self.assertEqual(cam_b.index, 2)
        self.assertEqual((cam_b.width, cam_b.height), (1280, 720))
        self.assertAlmostEqual(float(cam_b.K[0, 0]), 910.0, places=4)

        expected_sep_mm = float(np.linalg.norm([1200.0, 100.0, 760.0]))
        separation_mm = float(np.linalg.norm(cam_a.world_position - cam_b.world_position))
        self.assertAlmostEqual(separation_mm, expected_sep_mm, delta=1e-4)

        if CALIBRATION_FILE.is_file():
            live_cams = load_calibration(CALIBRATION_FILE)
            self.assertGreaterEqual(len(live_cams), 2)
            for cam in live_cams:
                self.assertGreater(cam.width, 0)
                self.assertGreater(cam.height, 0)
                self.assertEqual(cam.K.shape, (3, 3))
                self.assertEqual(cam.R.shape, (3, 3))
                self.assertGreater(float(cam.K[0, 0]), 0.0)
                self.assertGreater(float(cam.K[1, 1]), 0.0)
                self.assertTrue(bool(np.all(np.isfinite(cam.K))))
                self.assertTrue(bool(np.all(np.isfinite(cam.dist))))
                self.assertTrue(bool(np.all(np.isfinite(cam.R))))
                self.assertTrue(bool(np.all(np.isfinite(cam.tvec))))
                self.assertTrue(bool(np.all(np.isfinite(cam.world_position))))
            live_sep = float(np.linalg.norm(live_cams[0].world_position - live_cams[1].world_position))
            self.assertGreater(live_sep, 0.0)

    def test_2_rotation_round_trip(self) -> None:
        raw_w, raw_h = 640, 480
        markers_raw = np.array(
            [
                [17.0, 23.0],
                [319.0, 239.0],
                [610.0, 412.0],
                [42.0, 455.0],
            ],
            dtype=np.float64,
        )

        # Paint single-pixel markers on a synthetic 640x480 image and verify cv2.rotate matches math.
        img = np.zeros((raw_h, raw_w, 3), dtype=np.uint8)
        for idx, (x, y) in enumerate(markers_raw.astype(int), start=1):
            img[y, x] = (50 * idx, 255, 100)

        for mode in ROTATION_MODES:
            rot_img = rotate_image(img, mode)
            expected_rot = rotate_points(markers_raw, raw_w, raw_h, mode)

            # Locate each colored marker in the actual rotated image.
            found_rot = np.zeros_like(expected_rot)
            for idx in range(markers_raw.shape[0]):
                target_bgr = np.array([50 * (idx + 1), 255, 100], dtype=np.uint8)
                ys, xs = np.where(np.all(rot_img == target_bgr, axis=2))
                self.assertEqual(xs.size, 1, f"Marker {idx} missing after rotation {mode}")
                found_rot[idx] = [float(xs[0]), float(ys[0])]

            self.assertLess(float(np.max(np.abs(found_rot - expected_rot))), 1e-6)

            recovered_raw = unrotate_points(found_rot, raw_w, raw_h, mode)
            err = float(np.max(np.abs(recovered_raw - markers_raw)))
            self.assertLess(err, 1e-6, f"Round-trip error too large for mode={mode}: {err}")

            # Also verify sub-pixel float round-trip.
            sub_pts = markers_raw + np.array([[0.37, 0.81]], dtype=np.float64)
            sub_rec = unrotate_points(rotate_points(sub_pts, raw_w, raw_h, mode), raw_w, raw_h, mode)
            self.assertLess(float(np.max(np.abs(sub_rec - sub_pts))), 1e-6)

    def test_3_dlt_triangulation_round_trip(self) -> None:
        cam_a, cam_b = load_calibration(CALIBRATION_FILE)[:2]

        # Build 26 realistic synthetic 3D keypoints in front of both cameras (in mm).
        rng = np.random.default_rng(42)
        base = np.array([450.0, 50.0, 2200.0], dtype=np.float64)
        offsets = rng.uniform([-350.0, -750.0, -250.0], [350.0, 750.0, 250.0], size=(26, 3))
        pts_3d_gt = base + offsets

        proj_a, _ = cv2.projectPoints(
            pts_3d_gt.reshape(-1, 1, 3), cam_a.rvec, cam_a.tvec, cam_a.K, cam_a.dist
        )
        proj_b, _ = cv2.projectPoints(
            pts_3d_gt.reshape(-1, 1, 3), cam_b.rvec, cam_b.tvec, cam_b.K, cam_b.dist
        )
        kpts_a = proj_a.reshape(26, 2)
        kpts_b = proj_b.reshape(26, 2)
        scores = np.ones(26, dtype=np.float32)

        res = triangulate_keypoints(
            kpts_a,
            scores,
            kpts_b,
            scores,
            cam_a,
            cam_b,
            min_score=0.35,
            max_reproj_px=12.0,
        )
        self.assertTrue(bool(np.all(res.valid)))
        max_3d_err = float(np.max(np.linalg.norm(res.points_3d - pts_3d_gt, axis=1)))
        max_rep_err = float(np.max(res.reproj_err_px))
        self.assertLess(max_3d_err, 1e-3, f"3D DLT error {max_3d_err} mm >= 1e-3 mm")
        self.assertLess(max_rep_err, 1e-4, f"Reproj error {max_rep_err} px >= 1e-4 px")

        # Verify outlier rejection (epipolar/vertical perturbation -> reproj > max_reproj_px)
        # and behind-camera rejection.
        kpts_b_corrupt = kpts_b.copy()
        kpts_b_corrupt[0, 1] += 50.0
        behind_pt = np.array([[[0.0, 0.0, -500.0]]], dtype=np.float64)
        pa_beh, _ = cv2.projectPoints(behind_pt, cam_a.rvec, cam_a.tvec, cam_a.K, cam_a.dist)
        pb_beh, _ = cv2.projectPoints(behind_pt, cam_b.rvec, cam_b.tvec, cam_b.K, cam_b.dist)
        kpts_a_test = kpts_a.copy()
        kpts_a_test[1] = pa_beh.reshape(2)
        kpts_b_corrupt[1] = pb_beh.reshape(2)

        res_reject = triangulate_keypoints(
            kpts_a_test,
            scores,
            kpts_b_corrupt,
            scores,
            cam_a,
            cam_b,
            min_score=0.35,
            max_reproj_px=12.0,
        )
        self.assertFalse(bool(res_reject.valid[0]), "Outlier >12px should be rejected")
        self.assertFalse(bool(res_reject.valid[1]), "Behind-camera point (Z<=0) should be rejected")
        self.assertTrue(bool(np.all(res_reject.valid[2:])))

    def test_4_sync_buffer_offset_and_dedup(self) -> None:
        buf = SyncBuffer(maxlen=45)
        dummy_img = np.zeros((4, 4, 3), dtype=np.uint8)

        # Populate 30 Hz Cam A frames from t=0.0 to t=1.0s.
        for i in range(31):
            t_a = i / 30.0
            buf.push_a(TimestampedFrame(frame_id=i + 1, ts=t_a, image=dummy_img))

        # Cam B lags by 79 ms, so a Cam B frame at 0.500 + 0.079 should match Cam A near 0.500s (id=16, t=0.500).
        frame_b1 = TimestampedFrame(frame_id=100, ts=0.579, image=dummy_img)
        pair1 = buf.match(frame_b1, delay_ms=79.0, max_sync_err_ms=40.0)
        self.assertIsNotNone(pair1)
        assert pair1 is not None
        self.assertEqual(pair1.frame_a.frame_id, 16)
        self.assertAlmostEqual(pair1.frame_a.ts, 0.500, places=6)
        self.assertLess(abs(pair1.sync_err_ms), 1.0)

        # Duplicate Cam B frame ID must be skipped.
        self.assertIsNone(buf.match(frame_b1, delay_ms=79.0, max_sync_err_ms=40.0))

        # Next 60 Hz Cam B frame (+16.6 ms) should still match the same Cam A frame_id=16 (allowing cache hit).
        frame_b2 = TimestampedFrame(frame_id=101, ts=0.579 + 0.014, image=dummy_img)
        pair2 = buf.match(frame_b2, delay_ms=79.0, max_sync_err_ms=40.0)
        self.assertIsNotNone(pair2)
        assert pair2 is not None
        self.assertEqual(pair2.frame_a.frame_id, pair1.frame_a.frame_id)

        # Out-of-window Cam B frame (> 40 ms away from any Cam A frame) must be rejected.
        frame_b_late = TimestampedFrame(frame_id=102, ts=2.500, image=dummy_img)
        self.assertIsNone(buf.match(frame_b_late, delay_ms=79.0, max_sync_err_ms=40.0))

    def test_5_gpu_pose_inference_smoke(self) -> None:
        estimator = Halpe26PoseEstimator(mode="balanced", det_interval=1, allow_cpu=False)
        providers = estimator.active_providers
        self.assertTrue(
            any(p in GPU_EXECUTION_PROVIDERS for p in providers["detector"]),
            f"Detector not on GPU: {providers['detector']}",
        )
        self.assertTrue(
            any(p in GPU_EXECUTION_PROVIDERS for p in providers["pose"]),
            f"Pose model not on GPU: {providers['pose']}",
        )

        dummy_640x480 = np.zeros((480, 640, 3), dtype=np.uint8)
        # Warmup both detector and pose model on GPU (cuDNN autotune / kernel init).
        for _ in range(3):
            _ = estimator.infer(dummy_640x480, camera_key="smoke_warmup")
            _ = estimator._model.pose_model(dummy_640x480, bboxes=[[160, 40, 480, 440]])

        # Measure steady-state single-frame GPU inference latency (detector + pose model on dummy 640x480).
        t0 = time.perf_counter()
        _ = estimator.infer(dummy_640x480, camera_key="smoke_eval")
        kpts, scores = estimator._model.pose_model(dummy_640x480, bboxes=[[160, 40, 480, 440]])
        gpu_single_frame_ms = (time.perf_counter() - t0) * 1000.0

        self.assertEqual(tuple(kpts.shape), (1, 26, 2))
        self.assertEqual(tuple(scores.shape), (1, 26))
        print(
            f"\n[GPU SMOKE] provider={estimator.primary_gpu_provider} | "
            f"det={providers['detector']} | pose={providers['pose']} | "
            f"dummy_640x480_ms={gpu_single_frame_ms:.2f} ms"
        )

    def test_6_configure_cuda_dlls_prepends_nvidia_bins_to_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sp_root = Path(tmpdir)
            bin_dir = sp_root / "nvidia" / "cudnn" / "bin"
            x64_dir = bin_dir / "x64"
            x86_64_dir = bin_dir / "x86_64"
            x64_dir.mkdir(parents=True)
            x86_64_dir.mkdir(parents=True)

            fake_ort = mock.MagicMock()
            fake_ort.preload_dlls = mock.MagicMock()

            with (
                mock.patch.object(pe, "_CUDA_PRELOADED", False),
                mock.patch.object(pe, "_DLL_DIR_HANDLES", []),
                mock.patch.object(sys, "platform", "win32"),
                mock.patch.object(sys, "path", [str(sp_root)]),
                mock.patch.dict(os.environ, {"PATH": r"C:\Windows\System32"}, clear=False),
                mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}),
                mock.patch.object(os, "add_dll_directory", create=True) as mock_add_dir,
            ):
                pe.configure_cuda_dlls()
                parts = os.environ["PATH"].split(os.pathsep)
                self.assertEqual(parts[0], str(bin_dir))
                self.assertIn(str(x64_dir), parts[:3])
                self.assertIn(str(x86_64_dir), parts[:3])
                self.assertEqual(parts[-1], r"C:\Windows\System32")
                self.assertEqual(mock_add_dir.call_count, 3)

    def test_7_init_body_with_feet_wraps_ssl_and_url_errors(self) -> None:
        for exc in (
            ssl.SSLError("CERTIFICATE_VERIFY_FAILED"),
            urllib.error.URLError(ssl.SSLError("self-signed certificate in certificate chain")),
        ):
            def _boom(**_kwargs):
                raise exc

            with self.assertRaises(RuntimeError) as ctx:
                init_body_with_feet(_boom, mode="balanced", device="cuda")
            msg = str(ctx.exception)
            self.assertIn("huggingface.co", msg)
            self.assertIn("Kaspersky", msg)
            self.assertIn("HTTPS", msg)

    def test_8_cpu_fallback_error_message_includes_cuda_hints(self) -> None:
        fake_session = mock.MagicMock()
        fake_session.get_providers.return_value = ["CPUExecutionProvider"]
        fake_body = mock.MagicMock()
        fake_body.det_model.session = fake_session
        fake_body.pose_model.session = fake_session

        fake_ort = mock.MagicMock()
        fake_ort.get_available_providers.return_value = [
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
        fake_rtmlib = mock.MagicMock()
        fake_rtmlib.BodyWithFeet.return_value = fake_body

        with (
            mock.patch.object(pe, "configure_cuda_dlls"),
            mock.patch.dict(sys.modules, {"onnxruntime": fake_ort, "rtmlib": fake_rtmlib}),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                Halpe26PoseEstimator(mode="balanced", allow_cpu=False)

        msg = str(ctx.exception)
        self.assertIn("silently fell back to CPUExecutionProvider", msg)
        self.assertIn("onnxruntime-gpu[cuda,cudnn]", msg)
        self.assertIn("install.ps1", msg)
        self.assertIn("CUDA 13", msg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
