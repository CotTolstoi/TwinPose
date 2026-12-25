"""Automated offline verification suite for calibrate_stereo.py."""

from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from calibrate_stereo import (
    BoardConfig,
    create_charuco_detector,
    detect_charuco,
    is_valid_stereo_pair,
    main,
    mono_result_doubts,
    solve_mono_calibration,
    solve_stereo_calibration,
    write_calibration_toml,
)
from tracker_stage1.calibration import load_calibration, triangulate_keypoints


class TestCalibrateStereo(unittest.TestCase):
    def test_1_charuco_board_detection(self) -> None:
        cfg = BoardConfig(
            squares_x=5,
            squares_y=3,
            square_length_mm=55.0,
            marker_length_mm=44.0,
            aruco_dictionary_enum=2,
        )
        board, detector = create_charuco_detector(cfg)
        self.assertEqual(board.getChessboardCorners().shape, (8, 3))

        img = board.generateImage((900, 600), marginSize=40, borderBits=1)
        corners, ids = detect_charuco(detector, img)
        self.assertEqual(corners.shape, (8, 2))
        self.assertEqual(ids.shape, (8,))
        self.assertEqual(set(ids.tolist()), set(range(8)))

        obj_pts, img_pts = board.matchImagePoints(
            corners.reshape(-1, 1, 2), ids.reshape(-1, 1)
        )
        self.assertEqual(obj_pts.shape[0], 8)
        self.assertEqual(img_pts.shape[0], 8)

    def test_2_synthetic_mono_calibration_round_trip(self) -> None:
        board, _ = create_charuco_detector(BoardConfig())
        obj_corners = board.getChessboardCorners().astype(np.float64)
        all_ids = np.arange(obj_corners.shape[0], dtype=np.int32)

        K_gt = np.array(
            [[850.0, 0.0, 319.5], [0.0, 850.0, 239.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist_gt = np.array([-0.04, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

        poses = [
            ([0.15, 0.25, 0.05], [-110.0, -55.0, 650.0]),
            ([-0.20, 0.18, -0.10], [-90.0, -40.0, 750.0]),
            ([0.22, -0.22, 0.12], [-130.0, -70.0, 820.0]),
            ([-0.12, -0.25, -0.05], [-80.0, -50.0, 900.0]),
            ([0.30, 0.08, 0.20], [-140.0, -60.0, 700.0]),
            ([-0.28, -0.05, 0.15], [-70.0, -30.0, 780.0]),
            ([0.05, 0.32, -0.18], [-120.0, -45.0, 850.0]),
            ([-0.08, -0.30, 0.08], [-100.0, -65.0, 950.0]),
            ([0.18, -0.14, -0.22], [-60.0, -25.0, 680.0]),
            ([-0.16, 0.28, 0.25], [-150.0, -80.0, 880.0]),
        ]
        samples = []
        for rvec_l, tvec_l in poses:
            proj, _ = cv2.projectPoints(
                obj_corners.reshape(-1, 1, 3),
                np.array(rvec_l, dtype=np.float64),
                np.array(tvec_l, dtype=np.float64),
                K_gt,
                dist_gt,
            )
            samples.append((proj.reshape(-1, 2).astype(np.float32), all_ids))

        res = solve_mono_calibration(
            board,
            samples,
            image_size=(640, 480),
        )
        self.assertLess(res["reproj_err_px"], 0.05)
        self.assertLess(abs(res["fx"] - 850.0), 1.0)
        self.assertLess(abs(res["fy"] - 850.0), 1.0)
        self.assertEqual(res["cx"], (640 - 1) / 2.0)
        self.assertEqual(res["cy"], (480 - 1) / 2.0)
        self.assertLess(abs(res["distortions"][0] - (-0.04)), 1e-3)
        self.assertEqual(res["distortions"][1], 0.0)
        self.assertEqual(res["distortions"][2], 0.0)
        self.assertEqual(res["distortions"][3], 0.0)
        self.assertEqual(res["distortions"][4], 0.0)

    def test_3_synthetic_stereo_fix_intrinsic_and_toml(self) -> None:
        cfg = BoardConfig()
        board, _ = create_charuco_detector(cfg)
        obj_corners = board.getChessboardCorners().astype(np.float64)
        all_ids = np.arange(obj_corners.shape[0], dtype=np.int32)

        K_a = np.array(
            [[850.0, 0.0, 319.5], [0.0, 850.0, 239.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist_a = np.array([-0.038, 0.005, 0.0, 0.0, 0.0], dtype=np.float64)
        K_b = np.array(
            [[1030.0, 0.0, 639.5], [0.0, 1030.0, 359.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist_b = np.array([0.072, -0.015, 0.0, 0.0, 0.0], dtype=np.float64)

        intr_a = {"size": [640, 480], "matrix": K_a.tolist(), "distortions": dist_a.tolist()}
        intr_b = {"size": [1280, 720], "matrix": K_b.tolist(), "distortions": dist_b.tolist()}

        # Ground-truth stereo extrinsics: baseline 1460 mm, ~43 deg convergence around Y axis.
        conv_rad = math.radians(43.0)
        R_gt, _ = cv2.Rodrigues(np.array([0.05, -conv_rad, -0.03], dtype=np.float64))
        cam_b_world_pos = np.array([-1350.0, -180.0, 527.1622], dtype=np.float64)
        cam_b_world_pos *= 1460.0 / float(np.linalg.norm(cam_b_world_pos))
        t_gt = (-R_gt @ cam_b_world_pos.reshape(3, 1)).reshape(3, 1)

        rng = np.random.default_rng(123)
        pairs = []
        for i in range(16):
            rvec_a = rng.uniform([-0.35, -0.35, -0.25], [0.35, 0.35, 0.25])
            tvec_a = np.array(
                [
                    rng.uniform(-220.0, 80.0),
                    rng.uniform(-160.0, 60.0),
                    rng.uniform(1400.0, 2200.0),
                ],
                dtype=np.float64,
            )
            R_a, _ = cv2.Rodrigues(rvec_a)
            R_b = R_gt @ R_a
            t_b = (R_gt @ tvec_a.reshape(3, 1)) + t_gt
            rvec_b, _ = cv2.Rodrigues(R_b)

            proj_a, _ = cv2.projectPoints(obj_corners.reshape(-1, 1, 3), rvec_a, tvec_a, K_a, dist_a)
            proj_b, _ = cv2.projectPoints(obj_corners.reshape(-1, 1, 3), rvec_b, t_b, K_b, dist_b)
            pairs.append(
                (
                    proj_a.reshape(-1, 2).astype(np.float32),
                    all_ids,
                    proj_b.reshape(-1, 2).astype(np.float32),
                    all_ids,
                )
            )

        # Inject 1 gross outlier pair (+20 px vertical shift in Cam B).
        bad_a, bad_ids_a, bad_b, bad_ids_b = pairs[0]
        bad_b_corrupt = bad_b.copy()
        bad_b_corrupt[0, 1] += 20.0
        bad_b_corrupt[3, 1] -= 20.0
        pairs.append((bad_a.copy(), bad_ids_a, bad_b_corrupt, bad_ids_b))

        stereo_res = solve_stereo_calibration(
            board,
            pairs,
            intr_a,
            intr_b,
            outlier_thresh_px=2.5,
            min_pairs=8,
        )
        self.assertEqual(stereo_res["n_pairs_rejected"], 1)
        self.assertEqual(stereo_res["n_pairs_used"], 16)
        self.assertLess(stereo_res["reprojection_error_px"], 0.05)
        self.assertLess(abs(stereo_res["separation_mm"] - 1460.0), 0.5)

        with tempfile.TemporaryDirectory() as tmpdir:
            toml_path = Path(tmpdir) / "calibration.toml"
            # Write dummy initial file to confirm automatic .bak creation.
            toml_path.write_text("# old\n", encoding="utf-8")
            backup_path = write_calibration_toml(
                toml_path, intr_a, intr_b, stereo_res, cfg, backup=True
            )
            self.assertIsNotNone(backup_path)
            assert backup_path is not None
            self.assertTrue(backup_path.is_file())

            loaded = load_calibration(toml_path)
            self.assertEqual(len(loaded), 2)
            cam_a, cam_b = loaded[0], loaded[1]
            sep_loaded = float(np.linalg.norm(cam_a.world_position - cam_b.world_position))
            self.assertLess(abs(sep_loaded - 1460.0), 0.5)

            # Verify DLT triangulation using loaded calibration.toml.
            pts_3d_gt = np.array(
                [
                    [200.0, -100.0, 1900.0],
                    [450.0, 250.0, 2300.0],
                    [-120.0, 50.0, 2100.0],
                    [300.0, -400.0, 2000.0],
                ],
                dtype=np.float64,
            )
            pa, _ = cv2.projectPoints(pts_3d_gt.reshape(-1, 1, 3), cam_a.rvec, cam_a.tvec, cam_a.K, cam_a.dist)
            pb, _ = cv2.projectPoints(pts_3d_gt.reshape(-1, 1, 3), cam_b.rvec, cam_b.tvec, cam_b.K, cam_b.dist)
            scores = np.ones(pts_3d_gt.shape[0], dtype=np.float32)

            tri = triangulate_keypoints(
                pa.reshape(-1, 2),
                scores,
                pb.reshape(-1, 2),
                scores,
                cam_a,
                cam_b,
                min_score=0.35,
                max_reproj_px=12.0,
            )
            self.assertTrue(bool(np.all(tri.valid)))
            max_tri_err = float(np.max(np.linalg.norm(tri.points_3d - pts_3d_gt, axis=1)))
            self.assertLess(max_tri_err, 1e-2)

    def test_4_collinear_stereo_pair_gating(self) -> None:
        board, _ = create_charuco_detector(BoardConfig())
        all_ids = np.arange(8, dtype=np.int32)
        row0 = np.array([0, 1, 2, 3], dtype=np.int32)
        row1 = np.array([4, 5, 6, 7], dtype=np.int32)
        five_noncollinear = np.array([0, 1, 2, 4, 5], dtype=np.int32)
        six_noncollinear = np.array([0, 1, 2, 4, 5, 6], dtype=np.int32)

        self.assertFalse(is_valid_stereo_pair(board, row0, all_ids, min_common_corners=6))
        self.assertFalse(is_valid_stereo_pair(board, row0, all_ids, min_common_corners=4))
        self.assertFalse(is_valid_stereo_pair(board, row1, all_ids, min_common_corners=4))
        self.assertFalse(is_valid_stereo_pair(board, five_noncollinear, all_ids, min_common_corners=6))
        self.assertTrue(is_valid_stereo_pair(board, six_noncollinear, all_ids, min_common_corners=6))

    def test_5_noisy_5x3_stereo_symmetric_outlier_rejection(self) -> None:
        board, _ = create_charuco_detector(BoardConfig())
        obj_corners = board.getChessboardCorners().astype(np.float64)
        all_ids = np.arange(obj_corners.shape[0], dtype=np.int32)

        K_a = np.array(
            [[850.0, 0.0, 319.5], [0.0, 850.0, 239.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist_a = np.array([-0.04, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        K_b = np.array(
            [[1030.0, 0.0, 639.5], [0.0, 1030.0, 359.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist_b = np.array([0.07, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

        intr_a = {"size": [640, 480], "matrix": K_a.tolist(), "distortions": dist_a.tolist()}
        intr_b = {"size": [1280, 720], "matrix": K_b.tolist(), "distortions": dist_b.tolist()}

        conv_rad = math.radians(43.0)
        R_gt, _ = cv2.Rodrigues(np.array([0.05, -conv_rad, -0.03], dtype=np.float64))
        cam_b_world_pos = np.array([-1350.0, -180.0, 527.1622], dtype=np.float64)
        cam_b_world_pos *= 1460.0 / float(np.linalg.norm(cam_b_world_pos))
        t_gt = (-R_gt @ cam_b_world_pos.reshape(3, 1)).reshape(3, 1)

        rng = np.random.default_rng(42)
        pairs = []
        for _ in range(20):
            rvec_a = rng.uniform([-0.35, -0.35, -0.25], [0.35, 0.35, 0.25])
            tvec_a = np.array(
                [
                    rng.uniform(-220.0, 80.0),
                    rng.uniform(-160.0, 60.0),
                    rng.uniform(1400.0, 2200.0),
                ],
                dtype=np.float64,
            )
            R_a, _ = cv2.Rodrigues(rvec_a)
            R_b = R_gt @ R_a
            t_b = (R_gt @ tvec_a.reshape(3, 1)) + t_gt
            rvec_b, _ = cv2.Rodrigues(R_b)

            proj_a, _ = cv2.projectPoints(obj_corners.reshape(-1, 1, 3), rvec_a, tvec_a, K_a, dist_a)
            proj_b, _ = cv2.projectPoints(obj_corners.reshape(-1, 1, 3), rvec_b, t_b, K_b, dist_b)

            pts_a = proj_a.reshape(-1, 2) + rng.normal(0.0, 0.5, size=(obj_corners.shape[0], 2))
            pts_b = proj_b.reshape(-1, 2) + rng.normal(0.0, 0.5, size=(obj_corners.shape[0], 2))
            pairs.append(
                (
                    pts_a.astype(np.float32),
                    all_ids,
                    pts_b.astype(np.float32),
                    all_ids,
                )
            )

        # Corrupt 1 of the 20 pairs with a +20 px vertical outlier shift in Cam B.
        bad_a, bad_ids_a, bad_b, bad_ids_b = pairs[19]
        bad_b_corrupt = bad_b.copy()
        bad_b_corrupt[:, 1] += 20.0
        pairs[19] = (bad_a, bad_ids_a, bad_b_corrupt, bad_ids_b)

        stereo_res = solve_stereo_calibration(
            board,
            pairs,
            intr_a,
            intr_b,
            outlier_thresh_px=2.5,
            min_pairs=8,
            min_common_corners=6,
        )
        self.assertEqual(stereo_res["n_pairs_rejected"], 1)
        self.assertEqual(stereo_res["n_pairs_used"], 19)
        self.assertEqual(stereo_res["rejected_pair_indices"], [19])
        self.assertLess(stereo_res["reprojection_error_cam_a_px"], 1.0)
        self.assertLess(stereo_res["reprojection_error_cam_b_px"], 1.0)
        self.assertLessEqual(abs(stereo_res["separation_mm"] - 1460.0), 10.0)


def _mono_views(max_tilt_deg: float, distance_mm: tuple[float, float], n: int = 25) -> list[np.ndarray]:
    """Corners of a board held in front of a 1280x720 camera with fx=970, with 0.25 px of noise."""
    board, _ = create_charuco_detector(BoardConfig())
    obj = board.getChessboardCorners().astype(np.float64)
    K = np.array([[970.0, 0.0, 639.5], [0.0, 970.0, 359.5], [0.0, 0.0, 1.0]])
    rng = np.random.default_rng(3)
    views = []
    for _ in range(n):
        axis = rng.uniform(0.0, 2.0 * math.pi)
        tilt = math.radians(rng.uniform(0.2, 1.0) * max_tilt_deg)
        z = rng.uniform(*distance_mm)
        R, _ = cv2.Rodrigues(np.array([math.cos(axis), math.sin(axis), 0.0]) * tilt)
        t = np.array([rng.uniform(-0.3, 0.3) * z, rng.uniform(-0.15, 0.15) * z, z]) - R @ obj.mean(axis=0)
        proj, _ = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t, K, np.zeros(5))
        views.append((proj.reshape(-1, 2) + rng.normal(0.0, 0.25, (len(obj), 2))).astype(np.float32))
    return views


GOOD_VIEWS = _mono_views(40.0, (400.0, 1200.0))
FLAT_VIEWS = _mono_views(4.0, (400.0, 1200.0))
FAR_VIEWS = _mono_views(30.0, (1800.0, 2300.0))


def _intrinsics(fx: float, source: str = "http://phone.test:8080/video", size: tuple[int, int] = (1280, 720)) -> dict:
    K = [[fx, 0.0, (size[0] - 1) / 2], [0.0, fx, (size[1] - 1) / 2], [0.0, 0.0, 1.0]]
    return {"size": list(size), "matrix": K, "distortions": [0.0] * 5, "source": source}


class TestMonoGuard(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "intrinsics.json"

    def _run(
        self,
        views: list[np.ndarray],
        previous: dict | None = None,
        answer: str = "",
        source: str = "http://phone.test:8080/video",
        flags: tuple[str, ...] = (),
    ) -> tuple[int, str]:
        """Run the mono command on prepared corners; answer is the key pressed in the confirmation window."""
        if previous is not None:
            self.path.write_text(json.dumps({"111f": previous, "0002": {"kept": 1}}), encoding="utf-8")
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        cap = mock.Mock(actual_width=1280, actual_height=720)
        cap.read.return_value = (True, frame)
        keys = [ord(" ")] * len(views) + [ord(c) for c in answer]
        log = io.StringIO()
        with (
            mock.patch("calibrate_stereo.LatestFrameCapture", return_value=cap),
            mock.patch("calibrate_stereo.detect_charuco", side_effect=[(v, np.arange(8, dtype=np.int32)) for v in views]),
            mock.patch.multiple(
                "calibrate_stereo.cv2",
                namedWindow=mock.DEFAULT,
                resizeWindow=mock.DEFAULT,
                imshow=mock.DEFAULT,
                destroyAllWindows=mock.DEFAULT,
                getWindowProperty=mock.Mock(return_value=1.0),
                waitKey=mock.Mock(side_effect=keys),  # any further question fails the test
            ),
            contextlib.redirect_stdout(log),
        ):
            code = main(["mono", "--cam", "a", "--source", source, "--out", str(self.path), *flags])
        return code, log.getvalue()

    def _saved_fx(self) -> float:
        return json.loads(self.path.read_text(encoding="utf-8"))["111f"]["fx"]

    def test_good_views_are_saved_without_a_question(self) -> None:
        code, log = self._run(GOOD_VIEWS)
        self.assertEqual(code, 0, log)
        self.assertAlmostEqual(self._saved_fx(), 970.0, delta=30.0)
        code, log = self._run(GOOD_VIEWS, _intrinsics(907.0))
        self.assertEqual(code, 0, log)
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["0002"], {"kept": 1})

    def test_far_from_previous_needs_confirmation(self) -> None:
        for previous_fx in (615.0, 2036.0):
            code, log = self._run(GOOD_VIEWS, _intrinsics(previous_fx), answer="n")
            self.assertEqual(code, 1)
            self.assertIn(f"fx={previous_fx:.0f} px saved before", log)
            self.assertIn("NOT saved", log)
            self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["111f"], _intrinsics(previous_fx))
            self.assertEqual(list(self.path.parent.glob("*.bak")), [])

        code, _ = self._run(GOOD_VIEWS, _intrinsics(615.0), answer="xy")
        self.assertEqual(code, 0)
        self.assertAlmostEqual(self._saved_fx(), 970.0, delta=30.0)
        self.assertEqual(len(list(self.path.parent.glob("*.bak"))), 1)

        code, log = self._run(GOOD_VIEWS, _intrinsics(615.0), flags=("--force",))
        self.assertEqual(code, 0)
        self.assertIn("WARNING", log)

    def test_flat_or_distant_views_need_confirmation(self) -> None:
        for views in (FLAT_VIEWS, FAR_VIEWS):
            code, log = self._run(views, answer="n")
            self.assertEqual(code, 1)
            self.assertIn("do not determine the focal length", log)
            self.assertFalse(self.path.exists())

    def test_previous_value_is_compared_at_the_same_zoom_and_rate(self) -> None:
        url = "twincam://phone.test:8090"
        zoomed = _intrinsics(1940.0, f"{url}?zoom=2")
        self.assertEqual(self._run(GOOD_VIEWS, zoomed, source=url)[0], 0)  # 970 at zoom 1
        self.assertEqual(self._run(GOOD_VIEWS, _intrinsics(970.0, f"{url}?zoom=2"), "n", source=url)[0], 1)
        # Phones crop differently above 30 FPS, so there is nothing to compare with.
        fast = _intrinsics(1500.0, f"{url}?fps=120")
        self.assertEqual(self._run(GOOD_VIEWS, fast, source=url)[0], 0)
        self.assertEqual(self._run(GOOD_VIEWS, _intrinsics(1500.0, size=(640, 480)))[0], 0)

    def test_values_from_the_real_rig(self) -> None:
        def doubts(previous_fx: float, fx: float, dfov: float) -> list[str]:
            res = {
                "size": [1280, 720], "fx": fx, "fx_std_pct": 1.0, "dfov_deg": dfov,
                "name": "111f", "index": 0, "source": "http://phone.test:8080/video",
            }  # fmt: skip
            return mono_result_doubts(res, _intrinsics(previous_fx))

        self.assertEqual(len(doubts(985.36, 614.72, 100.13)), 1)
        self.assertEqual(len(doubts(906.67, 2036.01, 39.66)), 1)
        for previous_fx, fx, dfov in ((985.36, 934.53, 76.32), (906.67, 1035.11, 70.70), (1035.11, 1006.92, 72.20)):
            self.assertEqual(doubts(previous_fx, fx, dfov), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
