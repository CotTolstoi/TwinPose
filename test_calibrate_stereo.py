"""Automated offline verification suite for calibrate_stereo.py."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from calibrate_stereo import (
    BoardConfig,
    create_charuco_detector,
    detect_charuco,
    is_valid_stereo_pair,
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
