"""Automated 12-test verification, real-replay regression, and GPU benchmark suite for Stage 2 FBT."""

from __future__ import annotations

import inspect
import json
import math
import socket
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

from tracker_stage1.calibration import BONE_PAIRS, load_calibration, triangulate_keypoints
from tracker_stage2.alignment import WorldAlignment, compute_tpose_alignment
from tracker_stage2.filtering import SMOOTH_PRESETS, MotionPredictor, QuaternionOneEuroFilter, SkeletonFilter
from tracker_stage2.gestures import AudioFeedback, MacroGestureDetector
from tracker_stage2.math_unity import (
    euler_zxy_to_rotmat,
    quat_to_rotmat,
    rotmat_to_euler_zxy,
    rotmat_to_quat,
)
from tracker_stage2.osc_sender import VRChatOSCSender, decode_osc_packet
from tracker_stage2.replay import RawStreamRecorder, RawStreamReplayer
from tracker_stage2.rig import TRACKER_PROFILES, VRChatRigSynthesizer
from tracker_stage2.roi_pose_tracker import RoiPoseTracker, compute_roi_bbox_from_keypoints
from tracker_stage2.sync_engine import FreshASyncBuffer, TimestampedFrame
from tracker_stage2.telemetry_stage2 import Stage2Telemetry


def _make_neutral_unity_skeleton_m(yaw_deg: float = 0.0, offset_m: np.ndarray | None = None) -> np.ndarray:
    """Create an anatomically realistic 26-joint Halpe-26 skeleton in Unity meters."""
    pts = np.zeros((26, 3), dtype=np.float64)
    # Standing neutral facing +Z, +X right, +Y up, sole at y=0.00
    pts[19] = [0.0, 0.92, 0.0]       # hip
    pts[11] = [-0.11, 0.92, 0.0]     # left_hip
    pts[12] = [0.11, 0.92, 0.0]      # right_hip
    pts[13] = [-0.11, 0.50, 0.01]    # left_knee
    pts[14] = [0.11, 0.50, 0.01]     # right_knee
    pts[15] = [-0.11, 0.08, 0.0]     # left_ankle
    pts[16] = [0.11, 0.08, 0.0]      # right_ankle
    pts[24] = [-0.11, 0.02, -0.04]   # left_heel
    pts[25] = [0.11, 0.02, -0.04]    # right_heel
    pts[20] = [-0.10, 0.02, 0.16]    # left_big_toe
    pts[21] = [0.10, 0.02, 0.16]     # right_big_toe
    pts[22] = [-0.14, 0.02, 0.14]    # left_small_toe
    pts[23] = [0.14, 0.02, 0.14]     # right_small_toe

    pts[18] = [0.0, 1.44, 0.0]       # neck
    pts[5] = [-0.19, 1.44, 0.0]      # left_shoulder
    pts[6] = [0.19, 1.44, 0.0]       # right_shoulder
    pts[7] = [-0.42, 1.42, 0.0]      # left_elbow
    pts[8] = [0.42, 1.42, 0.0]       # right_elbow
    pts[9] = [-0.66, 1.40, 0.0]      # left_wrist
    pts[10] = [0.66, 1.40, 0.0]      # right_wrist

    pts[17] = [0.0, 1.66, 0.0]       # head
    pts[0] = [0.0, 1.58, 0.10]       # nose
    pts[1] = [-0.03, 1.60, 0.09]     # left_eye
    pts[2] = [0.03, 1.60, 0.09]      # right_eye
    pts[3] = [-0.08, 1.58, 0.0]      # left_ear
    pts[4] = [0.08, 1.58, 0.0]       # right_ear

    if abs(yaw_deg) > 1e-9:
        R = euler_zxy_to_rotmat(0.0, yaw_deg, 0.0)
        pts = pts @ R.T
    if offset_m is not None:
        pts = pts + np.asarray(offset_m, dtype=np.float64).reshape(1, 3)
    return pts


class TestStage2FBT(unittest.TestCase):
    def test_1_unity_zxy_euler_and_quat_contract(self) -> None:
        # Canonical rotations: Yaw +90 (turn right), Pitch +90 (pitch down), Roll +90
        R_yaw = euler_zxy_to_rotmat(0.0, 90.0, 0.0)
        np.testing.assert_allclose(R_yaw @ np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), atol=1e-6)
        e_yaw = rotmat_to_euler_zxy(R_yaw)
        np.testing.assert_allclose(e_yaw, np.array([0.0, 90.0, 0.0]), atol=1e-6)

        R_pitch45 = euler_zxy_to_rotmat(45.0, 0.0, 0.0)
        e_pitch45 = rotmat_to_euler_zxy(R_pitch45)
        np.testing.assert_allclose(e_pitch45, np.array([45.0, 0.0, 0.0]), atol=1e-6)

        R_pitch90 = euler_zxy_to_rotmat(90.0, 0.0, 0.0)
        np.testing.assert_allclose(R_pitch90 @ np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]), atol=1e-6)
        R_pitch90_rec = euler_zxy_to_rotmat(*rotmat_to_euler_zxy(R_pitch90))
        np.testing.assert_allclose(R_pitch90_rec, R_pitch90, atol=1e-6)

        R_roll90 = euler_zxy_to_rotmat(0.0, 0.0, 90.0)
        e_roll90 = rotmat_to_euler_zxy(R_roll90)
        np.testing.assert_allclose(e_roll90, np.array([0.0, 0.0, 90.0]), atol=1e-6)

        # 200 random 3D rotations round-trip
        rng = np.random.default_rng(2026)
        for _ in range(200):
            rx = float(rng.uniform(-85.0, 85.0))
            ry = float(rng.uniform(-179.0, 179.0))
            rz = float(rng.uniform(-179.0, 179.0))
            R = euler_zxy_to_rotmat(rx, ry, rz)
            q = rotmat_to_quat(R)
            R_q = quat_to_rotmat(q)
            e_rec = rotmat_to_euler_zxy(R_q)
            R_rec = euler_zxy_to_rotmat(*e_rec)
            self.assertLess(float(np.max(np.abs(R_rec - R))), 1e-6)

        # Gimbal-lock edge cases (+/-89.99 deg and +/-90 deg)
        for rx_edge, tol in ((-90.0, 1e-6), (-89.99, 2e-4), (89.99, 2e-4), (90.0, 1e-6)):
            for ry_edge in (-120.0, 0.0, 47.0, 135.0):
                R = euler_zxy_to_rotmat(rx_edge, ry_edge, 25.0)
                R_rec = euler_zxy_to_rotmat(*rotmat_to_euler_zxy(R))
                self.assertLess(float(np.max(np.abs(R_rec - R))), tol)

    def test_2_tpose_alignment_and_handedness(self) -> None:
        unity_gt = _make_neutral_unity_skeleton_m()
        # Map into an arbitrary tilted right-handed OpenCV world (mm)
        # Note: OpenCV is right-handed (+X right, +Y down, +Z forward); apply a reflection + 3D rotation + translation
        R_tilt = euler_zxy_to_rotmat(10.0, -25.0, 6.0)
        M_flip = np.diag([1.0, -1.0, 1.0])  # right-handed reflection from Unity (+Y up) to CV (+Y down)
        R_cv = R_tilt @ M_flip
        t_cv_mm = np.array([350.0, 750.0, 2200.0], dtype=np.float64)

        pts_cv_mm = (unity_gt * 1000.0) @ R_cv.T + t_cv_mm
        samples_pts = np.repeat(pts_cv_mm[None, :, :], 20, axis=0)
        samples_val = np.ones((20, 26), dtype=bool)

        align = compute_tpose_alignment(
            samples_pts,
            samples_val,
            sole_offset_mm=20.0,
            scale_factor=1.0,
            calibration_meta={"separation_mm": 1465.1},
        )
        det_m = float(np.linalg.det(align.M_cv_to_unity))
        self.assertAlmostEqual(det_m, -1.0, places=5)

        unity_out = align.cv_to_unity(pts_cv_mm)
        # Right foot -> +X, Left foot -> -X
        self.assertGreater(unity_out[16, 0], 0.05)
        self.assertLess(unity_out[15, 0], -0.05)
        # Toes point +Z relative to heels
        self.assertGreater(unity_out[20, 2], unity_out[24, 2] + 0.12)
        self.assertGreater(unity_out[21, 2], unity_out[25, 2] + 0.12)
        # Floor sits at Y = 0.000 +/- 0.002 m (heels/toes sit at +sole_offset = +0.020 m)
        min_foot_y = float(np.min(unity_out[[20, 21, 24, 25], 1]))
        self.assertAlmostEqual(min_foot_y - 0.020, 0.0, delta=0.002)

        # Real-world bone lengths preserved < 1 mm
        for bname, (ia, ib) in BONE_PAIRS.items():
            len_gt = float(np.linalg.norm(unity_gt[ia] - unity_gt[ib]))
            len_out = float(np.linalg.norm(unity_out[ia] - unity_out[ib]))
            self.assertLess(abs(len_gt - len_out), 0.001, msg=f"{bname} length drift")

        # Save/load round-trip + stale calibration warning check
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "tpose_alignment.json"
            align.save(p)
            loaded, warn_ok = WorldAlignment.load(p, {"separation_mm": 1465.1})
            self.assertIsNone(warn_ok)
            np.testing.assert_allclose(loaded.M_cv_to_unity, align.M_cv_to_unity, atol=1e-9)
            np.testing.assert_allclose(loaded.origin_cv_mm, align.origin_cv_mm, atol=1e-9)

            _, warn_stale = WorldAlignment.load(p, {"separation_mm": 1520.0})
            self.assertIsNotNone(warn_stale)

    def test_3_fresh_a_sync_engine(self) -> None:
        buf = FreshASyncBuffer(maxlen_a=60, maxlen_b=120)
        dummy_img = np.zeros((4, 4, 3), dtype=np.uint8)
        rng = np.random.default_rng(77)

        # Simulate 10.0 seconds: Cam A @ 30 Hz, Cam B @ 60 Hz with +79 ms lag
        events: list[tuple[float, str, int]] = []
        for i in range(300):
            ta = i / 30.0 + float(rng.uniform(-0.0005, 0.0005))
            events.append((max(0.0, ta), "A", i + 1))
        for j in range(606):
            tb = (j / 60.0) + 0.079 + float(rng.uniform(-0.0005, 0.0005))
            events.append((tb, "B", j + 1))
        events.sort(key=lambda x: x[0])

        paired_a_ids: list[int] = []
        sync_errs_ms: list[float] = []
        for ts, cam, fid in events:
            fr = TimestampedFrame(frame_id=fid, ts=ts, image=dummy_img)
            if cam == "A":
                buf.push_a(fr)
            else:
                buf.push_b(fr)
            pair = buf.try_pop_pair(delay_ms=79.0, max_sync_err_ms=40.0)
            if pair is not None:
                paired_a_ids.append(pair.frame_a.frame_id)
                sync_errs_ms.append(abs(pair.sync_err_ms))

        # Drain any trailing pairs
        while True:
            pair = buf.try_pop_pair(delay_ms=79.0, max_sync_err_ms=40.0)
            if pair is None:
                break
            paired_a_ids.append(pair.frame_a.frame_id)
            sync_errs_ms.append(abs(pair.sync_err_ms))

        self.assertEqual(len(paired_a_ids), len(set(paired_a_ids)), "Duplicate Cam A frame emitted!")
        self.assertGreaterEqual(len(paired_a_ids), 295)
        med_err = float(np.median(sync_errs_ms))
        self.assertLess(med_err, 5.0)
        print(f"\n[test_3] FreshASyncBuffer: pairs={len(paired_a_ids)}/300, dup=0, med|sync_err|={med_err:.2f} ms")

    def test_4_roi_bbox_tracker_and_gpu_smoke(self) -> None:
        # Unit check for keypoint-to-bbox expansion, clamping, and <6 joint fallback
        kpts = np.full((26, 2), 100.0, dtype=np.float64)
        kpts[:6] = np.array([[10.0, 10.0], [120.0, 10.0], [10.0, 200.0], [120.0, 200.0], [60.0, 100.0], [80.0, 150.0]])
        scores = np.zeros(26, dtype=np.float32)
        scores[:6] = 0.9
        bbox = compute_roi_bbox_from_keypoints(kpts, scores, img_w=640, img_h=480, min_joints=6, pad_ratio=0.30)
        self.assertIsNotNone(bbox)
        assert bbox is not None
        self.assertGreaterEqual(float(bbox[0]), 0.0)
        self.assertGreaterEqual(float(bbox[1]), 0.0)
        self.assertLessEqual(float(bbox[2]), 640.0)
        self.assertLessEqual(float(bbox[3]), 480.0)

        scores_low = scores.copy()
        scores_low[5] = 0.1
        self.assertIsNone(compute_roi_bbox_from_keypoints(kpts, scores_low, img_w=640, img_h=480, min_joints=6))

        # Real RTX 3090 GPU smoke & latency benchmark (YOLOX+RTMPose vs ROI-only RTMPose)
        tracker = RoiPoseTracker(mode="balanced", roi_pad=0.30, roi_min_joints=6, allow_cpu=False)
        provs = tracker.active_providers
        self.assertIn("CUDAExecutionProvider", provs["detector"])
        self.assertIn("CUDAExecutionProvider", provs["pose"])

        def _make_dummy_person_frame(w: int, h: int) -> np.ndarray:
            img = np.zeros((h, w, 3), dtype=np.uint8)
            cx, cy = w // 2, h // 2
            cv2.circle(img, (cx, cy - h // 4), h // 14, (220, 200, 190), -1)
            cv2.rectangle(img, (cx - w // 12, cy - h // 6), (cx + w // 12, cy + h // 8), (180, 180, 220), -1)
            return img

        img_a = _make_dummy_person_frame(640, 480)
        img_b = _make_dummy_person_frame(1280, 720)
        box_a = [180.0, 60.0, 460.0, 420.0]
        box_b = [420.0, 80.0, 860.0, 640.0]

        # Warmup
        for _ in range(5):
            _ = tracker._model.det_model(img_a)
            _ = tracker._model.pose_model(img_a, bboxes=[box_a])
            _ = tracker._model.det_model(img_b)
            _ = tracker._model.pose_model(img_b, bboxes=[box_b])

        full_a_ms, roi_a_ms = [], []
        full_b_ms, roi_b_ms = [], []
        for _ in range(20):
            t0 = time.perf_counter()
            _ = tracker._model.det_model(img_a)
            _ = tracker._model.pose_model(img_a, bboxes=[box_a])
            full_a_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            _ = tracker._model.pose_model(img_a, bboxes=[box_a])
            roi_a_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            _ = tracker._model.det_model(img_b)
            _ = tracker._model.pose_model(img_b, bboxes=[box_b])
            full_b_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            _ = tracker._model.pose_model(img_b, bboxes=[box_b])
            roi_b_ms.append((time.perf_counter() - t0) * 1000.0)

        # Verify RoiPoseTracker uses ROI cache without calling YOLOX when bbox is seeded
        tracker._cam_bboxes["cam_a"] = np.array(box_a, dtype=np.float32)
        res_roi = tracker.infer(img_a, camera_key="cam_a", force_yolox=False)
        self.assertFalse(res_roi.used_yolox)
        self.assertEqual(tracker.roi_hits.get("cam_a", 0), 1)

        med_full_a = float(np.median(full_a_ms))
        med_roi_a = float(np.median(roi_a_ms))
        med_full_b = float(np.median(full_b_ms))
        med_roi_b = float(np.median(roi_b_ms))
        self.assertLess(med_roi_a, med_full_a)
        self.assertLess(med_roi_b, med_full_b)
        print(
            f"\n[test_4] RTX 3090 Benchmark (median of 20 frames):"
            f"\n  Cam A (640x480):  YOLOX+RTMPose={med_full_a:.2f} ms vs ROI-only RTMPose={med_roi_a:.2f} ms"
            f"\n  Cam B (1280x720): YOLOX+RTMPose={med_full_b:.2f} ms vs ROI-only RTMPose={med_roi_b:.2f} ms"
        )

    def test_5_filtering_and_quaternion_continuity(self) -> None:
        base_pts = _make_neutral_unity_skeleton_m()
        base_val = np.ones(26, dtype=bool)
        flt = SkeletonFilter(preset="balanced", max_jump_m=0.28, max_hold_ms=150.0)

        # Warm up 10 clean frames
        for i in range(10):
            out = flt.update(base_pts, base_val, ts=i / 30.0)
            self.assertTrue(bool(out.valid[15]))

        # Inject +0.8 m single-frame glitch on left_ankle (15)
        glitched = base_pts.copy()
        glitched[15, 1] += 0.80
        out_glitch = flt.update(glitched, base_val, ts=10 / 30.0)
        self.assertEqual(out_glitch.rejected_outliers, 1)
        self.assertLess(float(np.linalg.norm(out_glitch.points_3d_m[15] - base_pts[15])), 0.05)

        # Short occlusion hold (< 150 ms) then expire (> 150 ms)
        occl_val = base_val.copy()
        occl_val[16] = False
        for k in range(1, 4):  # 33ms, 66ms, 100ms
            out_hold = flt.update(base_pts, occl_val, ts=(10 + k) / 30.0)
            self.assertTrue(bool(out_hold.valid[16]))
            self.assertLess(out_hold.confidence[16], 1.0)
        out_exp = flt.update(base_pts, occl_val, ts=(10 + 7) / 30.0)  # > 200ms
        self.assertFalse(bool(out_exp.valid[16]))

        # Static noise variance reduction > 70%
        flt_noise = SkeletonFilter(preset="balanced")
        rng = np.random.default_rng(11)
        raw_samples, filt_samples = [], []
        for i in range(100):
            noisy = base_pts + rng.normal(0.0, 0.015, size=(26, 3))
            res = flt_noise.update(noisy, base_val, ts=i / 30.0)
            raw_samples.append(noisy[11].copy())
            filt_samples.append(res.points_3d_m[11].copy())
        raw_var = float(np.sum(np.var(np.array(raw_samples[20:]), axis=0)))
        filt_var = float(np.sum(np.var(np.array(filt_samples[20:]), axis=0)))
        self.assertLess(filt_var, raw_var * 0.30)

        # Quaternion continuity across +/-180 deg yaw boundary
        qflt = QuaternionOneEuroFilter(min_cutoff=2.0, beta=0.1)
        yaws_in = [170.0, 174.0, 178.0, -178.0, -174.0, -170.0]
        prev_yaw = None
        for idx, yaw in enumerate(yaws_in):
            q_in = rotmat_to_quat(euler_zxy_to_rotmat(0.0, yaw, 0.0))
            q_out = qflt(q_in, t=idx / 30.0)
            _, ry_out, _ = rotmat_to_euler_zxy(quat_to_rotmat(q_out))
            if prev_yaw is not None:
                diff = (ry_out - prev_yaw + 180.0) % 360.0 - 180.0
                self.assertLess(abs(diff), 10.0)
                self.assertGreater(diff, 0.0)
            prev_yaw = ry_out

    def test_6_rig_6dof_poses_and_fallbacks(self) -> None:
        rig = VRChatRigSynthesizer(preset="snappy", floor_clamp_m=0.02)
        val = np.ones(26, dtype=bool)

        # Neutral pose -> Hip & Chest near (0, 0, 0)
        pts_neutral = _make_neutral_unity_skeleton_m(yaw_deg=0.0)
        poses_n = rig.synthesize(pts_neutral, val, ts=0.0, profile="8pt", include_head=True)
        self.assertEqual(set(poses_n.keys()), set(TRACKER_PROFILES["8pt"]) | {"head"})
        self.assertLess(float(np.max(np.abs(poses_n["1"].rotation_deg))), 3.0)
        self.assertLess(float(np.max(np.abs(poses_n["4"].rotation_deg))), 3.0)

        # Body rotated +90 deg to user's right -> Hip yaw near +90 deg
        rig_turn = VRChatRigSynthesizer(preset="snappy")
        pts_turn = _make_neutral_unity_skeleton_m(yaw_deg=90.0)
        poses_t = rig_turn.synthesize(pts_turn, val, ts=0.0, profile="3pt", include_head=True)
        self.assertLess(abs(float(poses_t["1"].rotation_deg[1]) - 90.0), 3.0)

        # Lifting & pitching right foot forward/down (+30 deg pitch around +X)
        rig_foot = VRChatRigSynthesizer(preset="snappy")
        pts_kick = _make_neutral_unity_skeleton_m(yaw_deg=0.0)
        pts_kick[16] += np.array([0.0, 0.30, 0.15])
        pts_kick[25] = pts_kick[16] + np.array([0.0, -0.04, -0.04])
        # Pitch toe down by 30 deg relative to heel
        pitch_rad = math.radians(30.0)
        pts_kick[21] = pts_kick[25] + np.array([0.0, -0.20 * math.sin(pitch_rad), 0.20 * math.cos(pitch_rad)])
        pts_kick[23] = pts_kick[21] + np.array([0.04, 0.0, -0.02])
        poses_k = rig_foot.synthesize(pts_kick, val, ts=0.0, profile="3pt", include_head=False)
        self.assertGreater(poses_k["3"].position_m[1], 0.35)
        self.assertGreater(poses_k["3"].rotation_deg[0], 20.0)

        # Full toe occlusion fallback -> zero NaNs across all profiles
        val_no_toes = val.copy()
        val_no_toes[[20, 21, 22, 23]] = False
        for prof in ("3pt", "6pt", "8pt"):
            poses_occ = rig_foot.synthesize(pts_kick, val_no_toes, ts=0.1, profile=prof, include_head=True)
            for tid in TRACKER_PROFILES[prof]:
                self.assertIn(tid, poses_occ)
                self.assertTrue(bool(np.all(np.isfinite(poses_occ[tid].position_m))))
                self.assertTrue(bool(np.all(np.isfinite(poses_occ[tid].rotation_deg))))

    def test_7_osc_wire_protocol_udp_loopback(self) -> None:
        rig = VRChatRigSynthesizer(preset="snappy")
        pts = _make_neutral_unity_skeleton_m(yaw_deg=15.0)
        poses = rig.synthesize(pts, np.ones(26, dtype=bool), ts=0.0, profile="8pt", include_head=True)

        recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        recv_sock.bind(("127.0.0.1", 0))
        recv_sock.settimeout(1.0)
        port = recv_sock.getsockname()[1]

        sender = VRChatOSCSender(host="127.0.0.1", port=port, dry_run=False)
        try:
            for prof in ("3pt", "6pt", "8pt"):
                ok = sender.send_trackers(poses, TRACKER_PROFILES[prof], include_head=False)
                self.assertTrue(ok)
                raw, _ = recv_sock.recvfrom(4096)
                self.assertTrue(raw.startswith(b"#bundle\x00"))
                self.assertEqual(len(raw) % 4, 0)
                decoded = decode_osc_packet(raw)
                expected_n = len(TRACKER_PROFILES[prof]) * 2
                self.assertEqual(len(decoded), expected_n)

                addr_map = {addr: (tags, vals) for addr, tags, vals in decoded}
                for tid in TRACKER_PROFILES[prof]:
                    p_addr = f"/tracking/trackers/{tid}/position"
                    r_addr = f"/tracking/trackers/{tid}/rotation"
                    self.assertEqual(addr_map[p_addr][0], ",fff")
                    self.assertEqual(addr_map[r_addr][0], ",fff")
                    np.testing.assert_allclose(addr_map[p_addr][1], poses[tid].position_m, atol=1e-6)
                    np.testing.assert_allclose(addr_map[r_addr][1], poses[tid].rotation_deg, atol=1e-5)

            # Head pulse wire check
            self.assertTrue(sender.send_head_pulse(poses["head"]))
            raw_h, _ = recv_sock.recvfrom(4096)
            dec_h = decode_osc_packet(raw_h)
            self.assertEqual(
                {a for a, _, _ in dec_h},
                {"/tracking/trackers/head/position", "/tracking/trackers/head/rotation"},
            )
        finally:
            sender.close()
            recv_sock.close()

    def test_8_end_to_end_synthetic_replay_and_summary(self) -> None:
        cal_path = Path("calibration.toml")
        cameras = load_calibration(cal_path)
        cam_a, cam_b = cameras[0], cameras[1]

        # Place synthetic person inside mutual overlap frustum of calibrated Cam A and Cam B
        R_cv = np.diag([1.0, -1.0, 1.0])
        origin_cv_mm = np.array([-650.0, 620.0, 2900.0], dtype=np.float64)

        rng = np.random.default_rng(31415)
        recorder = RawStreamRecorder()
        n_frames = 150

        for i in range(n_frames):
            ts = i / 30.0
            if i < 30:
                yaw_deg = 0.0
                walk_phase = 0.0
                walk_amp = 0.0
            else:
                alpha = (i - 30) / (n_frames - 30)
                yaw_deg = 90.0 * alpha
                walk_phase = 2.0 * math.pi * 1.2 * (ts - 1.0)
                walk_amp = 0.14

            pts_u = _make_neutral_unity_skeleton_m(yaw_deg=0.0)
            if walk_amp > 0.0:
                # Rigid-bone leg marching (hip flexion + knee bend preserving exact femur/tibia lengths)
                l_phase = max(0.0, math.sin(walk_phase))
                r_phase = max(0.0, -math.sin(walk_phase))
                l_femur = float(np.linalg.norm(pts_u[13] - pts_u[11]))
                l_tibia = float(np.linalg.norm(pts_u[15] - pts_u[13]))
                r_femur = float(np.linalg.norm(pts_u[14] - pts_u[12]))
                r_tibia = float(np.linalg.norm(pts_u[16] - pts_u[14]))

                if l_phase > 0.0:
                    th_h = l_phase * 0.55
                    th_k = l_phase * 0.90
                    pts_u[13] = pts_u[11] + np.array([0.0, -l_femur * math.cos(th_h), l_femur * math.sin(th_h)])
                    new_ank = pts_u[13] + np.array([0.0, -l_tibia * math.cos(th_h - th_k), l_tibia * math.sin(th_h - th_k)])
                    d_ank = new_ank - pts_u[15]
                    pts_u[[15, 20, 22, 24]] += d_ank

                if r_phase > 0.0:
                    th_h = r_phase * 0.55
                    th_k = r_phase * 0.90
                    pts_u[14] = pts_u[12] + np.array([0.0, -r_femur * math.cos(th_h), r_femur * math.sin(th_h)])
                    new_ank = pts_u[14] + np.array([0.0, -r_tibia * math.cos(th_h - th_k), r_tibia * math.sin(th_h - th_k)])
                    d_ank = new_ank - pts_u[16]
                    pts_u[[16, 21, 23, 25]] += d_ank

            if abs(yaw_deg) > 1e-9:
                R_yaw = euler_zxy_to_rotmat(0.0, yaw_deg, 0.0)
                pts_u = pts_u @ R_yaw.T

            pts_cv_mm = (pts_u * 1000.0) @ R_cv.T + origin_cv_mm

            proj_a, _ = cv2.projectPoints(pts_cv_mm.reshape(-1, 1, 3), cam_a.rvec, cam_a.tvec, cam_a.K, cam_a.dist)
            proj_b, _ = cv2.projectPoints(pts_cv_mm.reshape(-1, 1, 3), cam_b.rvec, cam_b.tvec, cam_b.K, cam_b.dist)
            kp_a = proj_a.reshape(26, 2) + rng.normal(0.0, 1.5, size=(26, 2))
            kp_b = proj_b.reshape(26, 2) + rng.normal(0.0, 1.5, size=(26, 2))

            # Inject 2 gross outlier frames
            if i == 65:
                kp_a[15, 1] += 65.0
            elif i == 110:
                kp_b[14, 0] -= 70.0

            scores = np.full(26, 0.9, dtype=np.float32)
            tri = triangulate_keypoints(kp_a, scores, kp_b, scores, cam_a, cam_b, min_score=0.35, max_reproj_px=25.0)
            recorder.append(ts, tri.points_3d, tri.valid, tri.reproj_err_px, sync_err_ms=2.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            npz_path = recorder.save(tmp / "synthetic_raw.npz")
            replayer = RawStreamReplayer(npz_path)
            self.assertEqual(len(replayer), n_frames)

            align = compute_tpose_alignment(
                replayer.points_3d_cv_mm[:30],
                replayer.valid[:30],
                sole_offset_mm=20.0,
                calibration_meta={"separation_mm": 1465.1},
            )
            skel_filter = SkeletonFilter(preset="balanced", bone_lengths_m=align.bone_lengths_m)
            rig = VRChatRigSynthesizer(preset="balanced")

            recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            recv_sock.bind(("127.0.0.1", 0))
            recv_sock.settimeout(1.0)
            osc = VRChatOSCSender(host="127.0.0.1", port=recv_sock.getsockname()[1], dry_run=False)

            telemetry = Stage2Telemetry(
                active_providers={"detector": ["CUDAExecutionProvider"], "pose": ["CUDAExecutionProvider"]},
                config={"profile": "6pt", "smooth_preset": "balanced"},
                sync_mode="fresh_a",
            )

            try:
                for fr in replayer:
                    unity_raw = align.cv_to_unity(fr.points_3d_cv_mm)
                    filt = skel_filter.update(unity_raw, fr.valid, fr.ts)
                    poses = rig.synthesize(filt.points_3d_m, filt.valid, fr.ts, profile="6pt", include_head=True)
                    sent = osc.send_trackers(poses, TRACKER_PROFILES["6pt"], include_head=False)
                    self.assertTrue(sent)
                    raw_pkt, _ = recv_sock.recvfrom(4096)
                    for _, _, vals in decode_osc_packet(raw_pkt):
                        self.assertTrue(all(math.isfinite(v) for v in vals))

                    telemetry.record_frame(
                        ts=fr.ts,
                        sync_ms=0.01,
                        sync_err_ms=fr.sync_err_ms,
                        infer_a_ms=5.0,
                        infer_b_ms=5.5,
                        dlt_ms=0.2,
                        filter_rig_osc_ms=0.4,
                        cam_a_cached=False,
                        reproj_err_px=fr.reproj_err_px,
                        tri_valid=fr.valid,
                        raw_pts_cv_mm=fr.points_3d_cv_mm,
                        raw_valid=fr.valid,
                        filt_pts_unity_m=filt.points_3d_m,
                        filt_valid=filt.valid,
                        poses=poses,
                        osc_sent=sent,
                        rejected_outliers=filt.rejected_outliers,
                        held_joints=filt.held_joints,
                    )
            finally:
                osc.close()
                recv_sock.close()

            telemetry.set_runtime_totals(
                {"cam_a": {"roi_hits": 149, "yolox_calls": 1, "roi_hit_rate": 0.9933}},
                osc.packets_sent,
                osc.messages_sent,
                osc.packets_dropped,
            )
            summary_path = telemetry.save_json(tmp / "out")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            self.assertEqual(summary["frames_processed"], n_frames)
            self.assertEqual(summary["cam_a_cache_hits"], 0)
            self.assertEqual(summary["osc"]["packets_sent"], n_frames)

            raw_b = summary["raw_bone_length_stability_mm"]
            filt_b = summary["filtered_bone_length_stability_mm"]
            print("\n[test_8] End-to-End Synthetic Bone Length std (raw vs filtered):")
            for bname in ("left_femur", "right_femur", "left_tibia", "right_tibia"):
                raw_std = float(raw_b[bname]["std_mm"])
                filt_std = float(filt_b[bname]["std_mm"])
                print(f"  {bname}: raw_std={raw_std:.2f} mm -> filtered_std={filt_std:.2f} mm")
                self.assertLess(filt_std, 12.0)

    def test_9_filtering_sustained_swap_and_parent_relative_hold(self) -> None:
        base_pts = _make_neutral_unity_skeleton_m()
        base_val = np.ones(26, dtype=bool)
        bone_lens = {
            "left_femur": float(np.linalg.norm(base_pts[13] - base_pts[11])),
            "right_femur": float(np.linalg.norm(base_pts[14] - base_pts[12])),
            "left_tibia": float(np.linalg.norm(base_pts[15] - base_pts[13])),
            "right_tibia": float(np.linalg.norm(base_pts[16] - base_pts[14])),
        }
        flt = SkeletonFilter(preset="balanced", bone_lengths_m=bone_lens, max_hold_ms=150.0)

        # Warm up 15 clean frames
        for i in range(15):
            res = flt.update(base_pts, base_val, ts=i / 30.0)
            self.assertEqual(res.rejected_outliers, 0)

        # Inject 5-frame sustained 855 mm right-ankle swap (must NEVER bypass via 3-frame reset)
        t_idx = 15
        for k in range(5):
            swapped = base_pts.copy()
            vec = np.array([-0.35, -0.78, 0.0], dtype=np.float64)
            swapped[16] = swapped[14] + vec * (0.855 / float(np.linalg.norm(vec)))
            res_sw = flt.update(swapped, base_val, ts=(t_idx + k) / 30.0)
            self.assertGreaterEqual(res_sw.rejected_outliers, 1, msg=f"Swap frame {k} bypassed gate!")
            self.assertTrue(bool(res_sw.valid[16]))
            r_tib_out = float(np.linalg.norm(res_sw.points_3d_m[16] - res_sw.points_3d_m[14]))
            self.assertLess(abs(r_tib_out - bone_lens["right_tibia"]) / bone_lens["right_tibia"], 0.21)

        # Recover with 10 clean frames (frames t_idx .. t_idx + 9)
        t_idx += 5
        for k in range(10):
            flt.update(base_pts, base_val, ts=(t_idx + k) / 30.0)

        # 4-frame left-ankle occlusion (33, 67, 100, 133 ms <= 150 ms) while left_knee moves +0.15 m
        t_last_clean = t_idx + 9
        rest_l_tibia = bone_lens["left_tibia"]
        occl_val = base_val.copy()
        occl_val[15] = False
        for k in range(1, 5):
            moved = base_pts.copy()
            shift = np.array([0.0, 0.0, 0.15 * (k / 4.0)], dtype=np.float64)
            moved[11] += shift
            moved[13] += shift
            res_occ = flt.update(moved, occl_val, ts=(t_last_clean + k) / 30.0)
            self.assertTrue(bool(res_occ.valid[15]))
            self.assertLess(res_occ.confidence[15], 1.0)
            l_tib_len = float(np.linalg.norm(res_occ.points_3d_m[15] - res_occ.points_3d_m[13]))
            self.assertLess(
                abs(l_tib_len - rest_l_tibia),
                0.015,
                msg=f"Frame {k}: tibia drift {(l_tib_len - rest_l_tibia) * 1000:.1f} mm",
            )

    def test_10_filtering_real_replay_regression(self) -> None:
        npz_path = Path("stage2_out/live_raw_30s.npz")
        align_path = Path("tpose_alignment.json")
        if not (npz_path.is_file() and align_path.is_file()):
            self.skipTest("Real replay assets (live_raw_30s.npz / tpose_alignment.json) not present")

        replayer = RawStreamReplayer(npz_path)
        align, _ = WorldAlignment.load(align_path)
        flt = SkeletonFilter(preset="balanced", bone_lengths_m=align.bone_lengths_m)
        rig = VRChatRigSynthesizer(preset="balanced")

        leg_bones = ("left_femur", "right_femur", "left_tibia", "right_tibia")
        raw_d: dict[str, list[float]] = {b: [] for b in leg_bones}
        filt_d: dict[str, list[float]] = {b: [] for b in leg_bones}
        valid_counts = {"1": 0, "2": 0, "3": 0, "head": 0}
        n_frames = len(replayer)

        for fr in replayer:
            u_raw = align.cv_to_unity(fr.points_3d_cv_mm)
            res = flt.update(u_raw, fr.valid, fr.ts)
            if np.any(res.valid):
                self.assertTrue(bool(np.all(np.isfinite(res.points_3d_m[res.valid]))))
            poses = rig.synthesize(res.points_3d_m, res.valid, fr.ts, profile="3pt", include_head=True)

            for bname in leg_bones:
                ia, ib = BONE_PAIRS[bname]
                if bool(fr.valid[ia]) and bool(fr.valid[ib]):
                    raw_d[bname].append(float(np.linalg.norm(u_raw[ia] - u_raw[ib])) * 1000.0)
                if bool(res.valid[ia]) and bool(res.valid[ib]):
                    filt_d[bname].append(float(np.linalg.norm(res.points_3d_m[ia] - res.points_3d_m[ib])) * 1000.0)

            for tid in valid_counts:
                tp = poses.get(tid)
                if tp is not None and tp.valid:
                    self.assertTrue(bool(np.all(np.isfinite(tp.position_m))))
                    self.assertTrue(bool(np.all(np.isfinite(tp.rotation_deg))))
                    valid_counts[tid] += 1

        for bname in leg_bones:
            r_std = float(np.std(raw_d[bname], ddof=1))
            f_std = float(np.std(filt_d[bname], ddof=1))
            self.assertLess(f_std, r_std, msg=f"{bname}: filtered std {f_std:.2f} >= raw {r_std:.2f}")
            if "tibia" in bname:
                self.assertLess(f_std, 28.0, msg=f"{bname}: filtered std {f_std:.2f} >= 28.0 mm")
            else:
                self.assertLess(f_std, 24.0, msg=f"{bname}: filtered std {f_std:.2f} >= 24.0 mm")

        for tid, cnt in valid_counts.items():
            rate = cnt / n_frames
            self.assertGreaterEqual(rate, 0.93, msg=f"3pt tracker {tid} valid rate {rate * 100:.1f}% < 93%")

    def test_11_macro_gestures_hold_cooldown_and_zero_false_positives(self) -> None:
        cfg_path = Path("gestures_config.json")
        self.assertTrue(cfg_path.is_file(), "Missing gestures_config.json")
        val = np.ones(26, dtype=bool)

        def _pose_for_gesture(name: str) -> np.ndarray:
            p = _make_neutral_unity_skeleton_m()
            p[7] = [-0.26, 1.15, 0.0]
            p[9] = [-0.24, 0.92, 0.05]
            p[8] = [0.26, 1.15, 0.0]
            p[10] = [0.24, 0.92, 0.05]
            if name == "both_hands_above_head":
                p[9] = [-0.18, 1.90, 0.0]
                p[10] = [0.18, 1.90, 0.0]
            elif name == "crossed_wrists_chest":
                p[9] = [0.05, 1.22, 0.18]
                p[10] = [-0.05, 1.22, 0.16]
            elif name == "right_hand_to_ear":
                p[10] = p[4] + np.array([0.08, 0.0, 0.02])
            elif name == "left_hand_to_ear":
                p[9] = p[3] + np.array([-0.08, 0.0, 0.02])
            return p

        # 1) Verify synthetic hold completion for all 4 default enabled gestures
        for gname in ("both_hands_above_head", "crossed_wrists_chest", "right_hand_to_ear", "left_hand_to_ear"):
            det = MacroGestureDetector.from_config_file(cfg_path, audio=AudioFeedback(enabled=False))
            pose = _pose_for_gesture(gname)
            fired: list[str] = []
            for i in range(40):
                evs, _ = det.update(pose, val, ts=i / 30.0)
                fired.extend(e.name for e in evs)
            self.assertEqual(fired, [gname], msg=f"Gesture {gname} did not fire cleanly: {fired}")

        # 2) Abort on excessive wrist speed (> 0.22 m/s)
        det_spd = MacroGestureDetector.from_config_file(cfg_path, audio=AudioFeedback(enabled=False))
        base_ear = _pose_for_gesture("right_hand_to_ear")
        fired_spd: list[str] = []
        for i in range(45):
            p = base_ear.copy()
            p[10, 0] += 0.04 * math.sin(i * 1.2)
            evs, _ = det_spd.update(p, val, ts=i / 30.0)
            fired_spd.extend(e.name for e in evs)
        self.assertEqual(fired_spd, [])

        # 3) Abort on premature drop (< 0.75 s)
        det_drop = MacroGestureDetector.from_config_file(cfg_path, audio=AudioFeedback(enabled=False))
        neutral = _pose_for_gesture("neutral")
        fired_drop: list[str] = []
        for i in range(40):
            p = base_ear if i < 12 else neutral
            evs, _ = det_drop.update(p, val, ts=i / 30.0)
            fired_drop.extend(e.name for e in evs)
        self.assertEqual(fired_drop, [])

        # 4) Cooldown enforcement (>= 2.0 s between consecutive triggers)
        det_cd = MacroGestureDetector.from_config_file(cfg_path, audio=AudioFeedback(enabled=False))
        fired_cd: list[float] = []
        for i in range(140):
            evs, _ = det_cd.update(base_ear, val, ts=i / 30.0)
            fired_cd.extend(e.ts for e in evs if e.name == "right_hand_to_ear")
        self.assertGreaterEqual(len(fired_cd), 2)
        self.assertGreaterEqual(fired_cd[1] - fired_cd[0], 2.0)

        # 5) Real 877-frame zero false-positive stress test + CPU budget (< 0.5 ms median)
        npz_path = Path("stage2_out/live_raw_30s.npz")
        align_path = Path("tpose_alignment.json")
        if npz_path.is_file() and align_path.is_file():
            replayer = RawStreamReplayer(npz_path)
            align, _ = WorldAlignment.load(align_path)
            flt = SkeletonFilter(preset="balanced", bone_lengths_m=align.bone_lengths_m)
            det_real = MacroGestureDetector.from_config_file(cfg_path, audio=AudioFeedback(enabled=False))
            fp_events: list[str] = []
            update_ms: list[float] = []
            for fr in replayer:
                res = flt.update(align.cv_to_unity(fr.points_3d_cv_mm), fr.valid, fr.ts)
                t0 = time.perf_counter()
                evs, _ = det_real.update(res.points_3d_m, res.valid, fr.ts)
                update_ms.append((time.perf_counter() - t0) * 1000.0)
                fp_events.extend(e.name for e in evs)
            med_ms = float(np.median(update_ms))
            self.assertEqual(fp_events, [], msg=f"Unexpected false positives on live_raw_30s: {fp_events}")
            self.assertLess(med_ms, 0.5, msg=f"Gesture detector too slow: {med_ms:.3f} ms")
            print(f"\n[test_11] MacroGestureDetector on 877 real frames: FP=0, median={med_ms:.4f} ms")

    def test_12_osc_input_pulser_udp_loopback_and_safe_release(self) -> None:
        recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        recv_sock.bind(("127.0.0.1", 0))
        recv_sock.settimeout(0.5)
        port = recv_sock.getsockname()[1]

        sender = VRChatOSCSender(host="127.0.0.1", port=port, dry_run=False)
        try:
            # Pulse /input/Voice: 1 immediately, 0 after 80 ms
            self.assertTrue(sender.trigger_input_pulse("/input/Voice", duration_ms=80.0, now_s=100.0))
            pkt1, _ = recv_sock.recvfrom(1024)
            self.assertEqual(decode_osc_packet(pkt1), [("/input/Voice", ",i", (1,))])

            # Before 80 ms -> no release yet
            self.assertEqual(sender.poll_input_pulses(now_s=100.05), [])
            # After 80 ms -> releases to 0
            self.assertEqual(sender.poll_input_pulses(now_s=100.09), ["/input/Voice"])
            pkt0, _ = recv_sock.recvfrom(1024)
            self.assertEqual(decode_osc_packet(pkt0), [("/input/Voice", ",i", (0,))])

            # Active pulse must be flushed to 0 automatically on sender.close()
            self.assertTrue(sender.trigger_input_pulse("/input/QuickMenuToggleLeft", duration_ms=80.0, now_s=200.0))
            pkt_qm1, _ = recv_sock.recvfrom(1024)
            self.assertEqual(decode_osc_packet(pkt_qm1), [("/input/QuickMenuToggleLeft", ",i", (1,))])

            sender.close()
            pkt_qm0, _ = recv_sock.recvfrom(1024)
            self.assertEqual(decode_osc_packet(pkt_qm0), [("/input/QuickMenuToggleLeft", ",i", (0,))])
        finally:
            sender.close()
            recv_sock.close()

    def test_13_roi_tracker_ssl_error_and_cpu_fallback_hints(self) -> None:
        from tracker_stage2 import roi_pose_tracker as rpt

        fake_ort = mock.MagicMock()
        fake_ort.get_available_providers.return_value = [
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]

        # 1) SSL / URLError wrapping on BodyWithFeet download
        for exc in (
            ssl.SSLError("CERTIFICATE_VERIFY_FAILED"),
            urllib.error.URLError("connection reset"),
        ):
            fake_rtmlib_err = mock.MagicMock()
            fake_rtmlib_err.BodyWithFeet.side_effect = exc
            with (
                mock.patch.object(rpt, "configure_cuda_dlls"),
                mock.patch.dict(sys.modules, {"onnxruntime": fake_ort, "rtmlib": fake_rtmlib_err}),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    RoiPoseTracker(mode="balanced", allow_cpu=False)
            self.assertIn("huggingface.co", str(ctx.exception))
            self.assertIn("HTTPS", str(ctx.exception))

        # 2) Silent CPU fallback hint includes install.ps1 / CUDA 13 guidance
        fake_session = mock.MagicMock()
        fake_session.get_providers.return_value = ["CPUExecutionProvider"]
        fake_body = mock.MagicMock()
        fake_body.det_model.session = fake_session
        fake_body.pose_model.session = fake_session
        fake_rtmlib_cpu = mock.MagicMock()
        fake_rtmlib_cpu.BodyWithFeet.return_value = fake_body
        with (
            mock.patch.object(rpt, "configure_cuda_dlls"),
            mock.patch.dict(sys.modules, {"onnxruntime": fake_ort, "rtmlib": fake_rtmlib_cpu}),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                RoiPoseTracker(mode="balanced", allow_cpu=False)
        msg = str(ctx.exception)
        self.assertIn("silently fell back to CPUExecutionProvider", msg)
        self.assertIn("onnxruntime-gpu[cuda,cudnn]", msg)
        self.assertIn("install.ps1", msg)
        self.assertIn("CUDA 13", msg)

    def _make_mocked_roi_tracker(
        self,
        *,
        redetect_interval: int = 0,
        lower_missing_frames: int = 3,
        height_shrink_ratio: float = 0.60,
        lower_redetect_cooldown: int = 15,
    ) -> tuple[RoiPoseTracker, mock.MagicMock, mock.MagicMock]:
        from tracker_stage2 import roi_pose_tracker as rpt

        fake_ort = mock.MagicMock()
        fake_ort.get_available_providers.return_value = [
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
        fake_session = mock.MagicMock()
        fake_session.get_providers.return_value = ["CUDAExecutionProvider"]
        fake_det = mock.MagicMock()
        fake_det.session = fake_session
        fake_pose = mock.MagicMock()
        fake_pose.session = fake_session
        fake_body = mock.MagicMock()
        fake_body.det_model = fake_det
        fake_body.pose_model = fake_pose
        fake_rtmlib = mock.MagicMock()
        fake_rtmlib.BodyWithFeet.return_value = fake_body

        with (
            mock.patch.object(rpt, "configure_cuda_dlls"),
            mock.patch.dict(sys.modules, {"onnxruntime": fake_ort, "rtmlib": fake_rtmlib}),
        ):
            tracker = RoiPoseTracker(
                mode="balanced",
                redetect_interval=redetect_interval,
                lower_missing_frames=lower_missing_frames,
                height_shrink_ratio=height_shrink_ratio,
                lower_redetect_cooldown=lower_redetect_cooldown,
                allow_cpu=False,
            )
        return tracker, fake_det, fake_pose

    @staticmethod
    def _make_halpe26_2d(
        *,
        include_lower: bool = True,
        y_top: float = 100.0,
        y_hip: float = 320.0,
        y_knee: float = 470.0,
        y_ankle: float = 610.0,
        score_upper: float = 0.9,
        score_lower: float = 0.9,
    ) -> tuple[np.ndarray, np.ndarray]:
        kpts = np.zeros((1, 26, 2), dtype=np.float32)
        scores = np.zeros((1, 26), dtype=np.float32)
        upper_pts = {
            0: (640.0, y_top + 20.0),
            5: (590.0, y_top + 80.0),
            6: (690.0, y_top + 80.0),
            7: (560.0, y_top + 130.0),
            8: (720.0, y_top + 130.0),
            9: (560.0, y_top),
            10: (720.0, y_top),
            11: (610.0, y_hip),
            12: (670.0, y_hip),
        }
        for idx, (x, y) in upper_pts.items():
            kpts[0, idx] = (x, y)
            scores[0, idx] = score_upper

        lower_pts = {
            13: (610.0, y_knee),
            14: (670.0, y_knee),
            15: (610.0, y_ankle),
            16: (670.0, y_ankle),
        }
        for idx, (x, y) in lower_pts.items():
            kpts[0, idx] = (x, y)
            scores[0, idx] = score_lower if include_lower else 0.05
        return kpts, scores

    def test_14_roi_lower_body_loss_raises_arms_recovery(self) -> None:
        from tracker_stage2.roi_pose_tracker import LOWER_BODY_JOINT_INDICES

        self.assertEqual(LOWER_BODY_JOINT_INDICES, (13, 14, 15, 16))
        tracker, fake_det, fake_pose = self._make_mocked_roi_tracker(
            redetect_interval=0,
            lower_missing_frames=3,
            height_shrink_ratio=0.60,
            lower_redetect_cooldown=15,
        )
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        full_box = np.array([[500.0, 60.0, 780.0, 660.0]], dtype=np.float32)
        fake_det.return_value = full_box

        # Frame 0: initial YOLOX detects full body
        fake_pose.return_value = self._make_halpe26_2d(include_lower=True)
        res0 = tracker.infer(img, camera_key="cam_b")
        self.assertTrue(res0.used_yolox)
        seeded_bottom = float(tracker._cam_bboxes["cam_b"][3])
        self.assertGreater(seeded_bottom, 600.0)

        # Frames 1 & 2: raised arms, >=6 upper joints, lower joints 13..16 lost
        fake_pose.return_value = self._make_halpe26_2d(include_lower=False, y_top=80.0, y_hip=260.0)
        res1 = tracker.infer(img, camera_key="cam_b")
        self.assertFalse(res1.used_yolox)
        self.assertGreaterEqual(float(tracker._cam_bboxes["cam_b"][3]), seeded_bottom - 1e-3)

        res2 = tracker.infer(img, camera_key="cam_b")
        self.assertFalse(res2.used_yolox)
        self.assertGreaterEqual(float(tracker._cam_bboxes["cam_b"][3]), seeded_bottom - 1e-3)
        self.assertEqual(tracker.forced_lower_redetects.get("cam_b", 0), 0)

        # Frame 3: 3rd consecutive frame without 13..16 arms forced YOLOX on next frame
        res3 = tracker.infer(img, camera_key="cam_b")
        self.assertFalse(res3.used_yolox)
        self.assertTrue(tracker._cam_force_next_yolox["cam_b"])

        # Frame 4: forced YOLOX fires and recovers legs
        fake_pose.return_value = self._make_halpe26_2d(include_lower=True)
        res4 = tracker.infer(img, camera_key="cam_b")
        self.assertTrue(res4.used_yolox)
        self.assertEqual(fake_det.call_count, 2)
        self.assertEqual(tracker.forced_lower_redetects["cam_b"], 1)
        self.assertEqual(tracker._cam_missing_lower_frames["cam_b"], 0)
        self.assertEqual(tracker._cam_redetect_cooldown["cam_b"], 15)
        self.assertGreater(float(tracker._cam_bboxes["cam_b"][3]), 600.0)
        self.assertEqual(tracker.get_stats()["cam_b"]["forced_lower_redetects"], 1)

        # reset_camera clears per-camera lower-body guard state
        tracker.reset_camera("cam_b")
        self.assertEqual(tracker._cam_missing_lower_frames["cam_b"], 0)
        self.assertNotIn("cam_b", tracker._cam_ref_height)
        self.assertEqual(tracker._cam_redetect_cooldown["cam_b"], 0)
        self.assertFalse(tracker._cam_force_next_yolox["cam_b"])

    def test_15_roi_height_shrink_triggers_forced_yolox(self) -> None:
        tracker, fake_det, fake_pose = self._make_mocked_roi_tracker(
            redetect_interval=0,
            lower_missing_frames=3,
            height_shrink_ratio=0.60,
            lower_redetect_cooldown=15,
        )
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        fake_det.return_value = np.array([[500.0, 60.0, 780.0, 660.0]], dtype=np.float32)

        # Frame 0: full body establishes reference height (~600+ px)
        fake_pose.return_value = self._make_halpe26_2d(
            include_lower=True, y_top=80.0, y_hip=320.0, y_knee=470.0, y_ankle=620.0
        )
        res0 = tracker.infer(img, camera_key="cam_a")
        self.assertTrue(res0.used_yolox)
        ref_h = tracker._cam_ref_height["cam_a"]
        self.assertGreater(ref_h, 500.0)

        # Frame 1: bbox height suddenly shrinks to < 60% of ref_h even with lower joints visible
        fake_pose.return_value = self._make_halpe26_2d(
            include_lower=True, y_top=120.0, y_hip=200.0, y_knee=220.0, y_ankle=240.0
        )
        res1 = tracker.infer(img, camera_key="cam_a")
        self.assertFalse(res1.used_yolox)
        self.assertTrue(tracker._cam_force_next_yolox["cam_a"])

        # Frame 2: forced YOLOX fires immediately
        fake_pose.return_value = self._make_halpe26_2d(include_lower=True)
        res2 = tracker.infer(img, camera_key="cam_a")
        self.assertTrue(res2.used_yolox)
        self.assertEqual(tracker.forced_lower_redetects["cam_a"], 1)
        self.assertEqual(fake_det.call_count, 2)

    def test_16_roi_sustained_occlusion_cooldown_preserves_hit_rate(self) -> None:
        tracker, fake_det, fake_pose = self._make_mocked_roi_tracker(
            redetect_interval=0,
            lower_missing_frames=3,
            height_shrink_ratio=0.60,
            lower_redetect_cooldown=15,
        )
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        fake_det.return_value = np.array([[500.0, 60.0, 780.0, 660.0]], dtype=np.float32)

        # Frame 0: initial full-body detection
        fake_pose.return_value = self._make_halpe26_2d(include_lower=True)
        tracker.infer(img, camera_key="cam_b")

        # 40 consecutive frames with real leg occlusion (no joints 13..16)
        fake_pose.return_value = self._make_halpe26_2d(include_lower=False, y_top=100.0, y_hip=320.0)
        for _ in range(40):
            tracker.infer(img, camera_key="cam_b")

        stats = tracker.get_stats()["cam_b"]
        self.assertLessEqual(stats["forced_lower_redetects"], 3)
        self.assertGreaterEqual(stats["forced_lower_redetects"], 2)
        self.assertGreater(stats["roi_hit_rate"], 0.90)

    def test_17_redetect_interval_default_zero_and_explicit_45(self) -> None:
        import run_stage2_fbt

        # CLI and RoiPoseTracker default to 0; an explicit 45 is preserved
        self.assertEqual(run_stage2_fbt.parse_args([]).redetect_interval, 0)
        self.assertEqual(run_stage2_fbt.parse_args(["--redetect-interval", "45"]).redetect_interval, 45)
        self.assertEqual(inspect.signature(RoiPoseTracker).parameters["redetect_interval"].default, 0)

        # Explicit 45 fires periodic YOLOX on frame 45
        tracker_45, fake_det_45, fake_pose_45 = self._make_mocked_roi_tracker(redetect_interval=45)
        self.assertEqual(tracker_45.redetect_interval, 45)
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        fake_det_45.return_value = np.array([[500.0, 60.0, 780.0, 660.0]], dtype=np.float32)
        fake_pose_45.return_value = self._make_halpe26_2d(include_lower=True)
        for _ in range(46):
            tracker_45.infer(img, camera_key="cam_a")
        self.assertEqual(fake_det_45.call_count, 2)  # frame 0 and frame 45
        self.assertEqual(tracker_45.forced_lower_redetects.get("cam_a", 0), 0)

        # redetect_interval=0 disables periodic YOLOX on frame 45
        tracker_0, fake_det_0, fake_pose_0 = self._make_mocked_roi_tracker(redetect_interval=0)
        self.assertEqual(tracker_0.redetect_interval, 0)
        fake_det_0.return_value = np.array([[500.0, 60.0, 780.0, 660.0]], dtype=np.float32)
        fake_pose_0.return_value = self._make_halpe26_2d(include_lower=True)
        for _ in range(46):
            tracker_0.infer(img, camera_key="cam_a")
        self.assertEqual(fake_det_0.call_count, 1)  # only frame 0

    def test_18_dual_video_roundtrip_and_mjpg_fallback(self) -> None:
        import csv

        from tracker_stage1.capture import SyncedPair
        from tracker_stage2 import video_session as vs
        from tracker_stage2.video_session import DualVideoReader, DualVideoRecorder

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cal_src = tmp / "calibration.toml"
            align_src = tmp / "tpose_alignment.json"
            cal_src.write_text("[metadata]\nversion = 1\n", encoding="utf-8")
            align_src.write_text('{"sole_offset_mm": 20.0}\n', encoding="utf-8")

            session_dir = tmp / "session_roundtrip"
            input_pairs: list[SyncedPair] = []
            for idx in range(8):
                img_a = np.full((120, 160, 3), (idx * 30 % 255, 60, 200), dtype=np.uint8)
                img_b = np.full((108, 192, 3), (40, idx * 28 % 255, 180), dtype=np.uint8)
                ts_a = 1000.0 + idx * (1.0 / 30.0)
                ts_b = ts_a + 0.008 + idx * 0.0005
                input_pairs.append(
                    SyncedPair(
                        frame_a=TimestampedFrame(frame_id=10 + idx, ts=ts_a, image=img_a),
                        frame_b=TimestampedFrame(frame_id=20 + idx, ts=ts_b, image=img_b),
                        sync_err_ms=-1.5 + idx * 0.25,
                        sync_lookup_ms=0.1,
                    )
                )

            with DualVideoRecorder(
                session_dir,
                fps=30.0,
                max_queue=32,
                calibration_path=cal_src,
                alignment_path=align_src,
                meta={"tag": "roundtrip_test"},
            ) as rec:
                for p in input_pairs:
                    self.assertTrue(rec.record(p))
            rec_summary = rec.summary()

            self.assertEqual(rec_summary["frames_written"], len(input_pairs))
            self.assertEqual(rec_summary["frames_dropped"], 0)
            self.assertIn(rec_summary["codec"], ("mp4v", "MJPG"))
            self.assertTrue((session_dir / "calibration.toml").is_file())
            self.assertTrue((session_dir / "tpose_alignment.json").is_file())
            self.assertEqual(
                (session_dir / "calibration.toml").read_text(encoding="utf-8"),
                cal_src.read_text(encoding="utf-8"),
            )
            self.assertEqual(
                (session_dir / "tpose_alignment.json").read_text(encoding="utf-8"),
                align_src.read_text(encoding="utf-8"),
            )

            meta = json.loads((session_dir / "meta.json").read_text(encoding="utf-8"))
            for key in (
                "format_version",
                "codec",
                "cam_a_file",
                "cam_b_file",
                "width_a",
                "height_a",
                "width_b",
                "height_b",
                "fps",
                "frames_written",
                "frames_dropped",
                "created_at",
                "tag",
            ):
                self.assertIn(key, meta)
            self.assertEqual(meta["width_a"], 160)
            self.assertEqual(meta["height_a"], 120)
            self.assertEqual(meta["width_b"], 192)
            self.assertEqual(meta["height_b"], 108)
            self.assertEqual(meta["tag"], "roundtrip_test")
            self.assertTrue((session_dir / meta["cam_a_file"]).is_file())
            self.assertTrue((session_dir / meta["cam_b_file"]).is_file())

            with (session_dir / "timestamps.csv").open("r", newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(
                rows[0],
                ["pair_idx", "frame_id_a", "frame_id_b", "ts_a", "ts_b", "sync_err_ms"],
            )
            self.assertEqual(len(rows) - 1, len(input_pairs))

            with DualVideoReader(session_dir) as reader:
                self.assertEqual(len(reader), len(input_pairs))
                self.assertEqual(reader.calibration_path, session_dir / "calibration.toml")
                self.assertEqual(reader.alignment_path, session_dir / "tpose_alignment.json")
                restored = list(reader.iter_pairs(realtime=False))

            self.assertEqual(len(restored), len(input_pairs))
            for orig, got in zip(input_pairs, restored):
                self.assertEqual(got.frame_a.frame_id, orig.frame_a.frame_id)
                self.assertEqual(got.frame_b.frame_id, orig.frame_b.frame_id)
                self.assertAlmostEqual(got.frame_a.ts, orig.frame_a.ts, places=9)
                self.assertAlmostEqual(got.frame_b.ts, orig.frame_b.ts, places=9)
                self.assertAlmostEqual(got.sync_err_ms, orig.sync_err_ms, places=6)
                self.assertEqual(got.frame_a.image.shape, (120, 160, 3))
                self.assertEqual(got.frame_b.image.shape, (108, 192, 3))
                self.assertLess(float(np.abs(got.frame_a.image.mean(axis=(0, 1)) - orig.frame_a.image.mean(axis=(0, 1))).max()), 15.0)
                self.assertLess(float(np.abs(got.frame_b.image.mean(axis=(0, 1)) - orig.frame_b.image.mean(axis=(0, 1))).max()), 15.0)

            # Verify automatic fallback from mp4v to MJPG when mp4v fails to open
            real_writer = cv2.VideoWriter

            class _ClosedWriter:
                def isOpened(self) -> bool:
                    return False

                def release(self) -> None:
                    pass

            def _fail_mp4v(filename: str, *args: object, **kwargs: object) -> object:
                if args[0] == cv2.VideoWriter_fourcc(*"mp4v"):
                    return _ClosedWriter()
                return real_writer(filename, *args, **kwargs)

            fb_dir = tmp / "session_mjpg_fallback"
            with mock.patch.object(vs.cv2, "VideoWriter", side_effect=_fail_mp4v):
                with DualVideoRecorder(fb_dir, fps=30.0) as fb_rec:
                    fb_rec.record(input_pairs[0])
            fb_meta = json.loads((fb_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(fb_meta["codec"], "MJPG")
            self.assertEqual(fb_meta["cam_a_file"], "cam_a.avi")
            self.assertEqual(fb_meta["cam_b_file"], "cam_b.avi")
            self.assertTrue((fb_dir / "cam_a.avi").is_file())
            self.assertTrue((fb_dir / "cam_b.avi").is_file())

    def test_19_dual_video_recorder_queue_overflow_non_blocking(self) -> None:
        import threading

        from tracker_stage1.capture import SyncedPair
        from tracker_stage2 import video_session as vs
        from tracker_stage2.video_session import DualVideoRecorder

        started = threading.Event()
        release = threading.Event()
        real_open = vs._open_pair_writers

        def _blocking_open(
            output_dir: Path,
            fps: float,
            size_a: tuple[int, int],
            size_b: tuple[int, int],
        ) -> tuple[cv2.VideoWriter, cv2.VideoWriter, str, str, str]:
            started.set()
            release.wait(timeout=5.0)
            return real_open(output_dir, fps, size_a, size_b)

        with tempfile.TemporaryDirectory() as tmpdir:
            session_dir = Path(tmpdir) / "overflow_session"
            img_a = np.zeros((32, 32, 3), dtype=np.uint8)
            img_b = np.zeros((32, 32, 3), dtype=np.uint8)

            with mock.patch.object(vs, "_open_pair_writers", side_effect=_blocking_open):
                rec = DualVideoRecorder(session_dir, fps=30.0, max_queue=2)
                # Send first pair so writer pops it and blocks inside _open_pair_writers
                rec.record(
                    SyncedPair(
                        frame_a=TimestampedFrame(frame_id=0, ts=1.0, image=img_a),
                        frame_b=TimestampedFrame(frame_id=0, ts=1.0, image=img_b),
                        sync_err_ms=0.0,
                        sync_lookup_ms=0.0,
                    )
                )
                self.assertTrue(started.wait(timeout=2.0))

                t0 = time.perf_counter()
                for idx in range(1, 20):
                    rec.record(
                        SyncedPair(
                            frame_a=TimestampedFrame(frame_id=idx, ts=1.0 + idx * 0.03, image=img_a),
                            frame_b=TimestampedFrame(frame_id=idx, ts=1.0 + idx * 0.03, image=img_b),
                            sync_err_ms=0.0,
                            sync_lookup_ms=0.0,
                        )
                    )
                push_elapsed_s = time.perf_counter() - t0
                dropped_during_burst = rec.frames_dropped

                release.set()
                summary = rec.close()

            self.assertLess(push_elapsed_s, 0.5)
            self.assertGreater(dropped_during_burst, 0)
            self.assertGreater(summary["frames_dropped"], 0)
            self.assertEqual(summary["frames_written"] + summary["frames_dropped"], 20)

    def test_20_run_stage2_cli_video_flags_and_mutual_exclusion(self) -> None:
        import contextlib
        import io
        import run_stage2_fbt

        defaults = run_stage2_fbt.parse_args([])
        self.assertIsNone(defaults.record_video_dir)
        self.assertIsNone(defaults.replay_video_dir)
        self.assertFalse(defaults.replay_realtime)
        self.assertFalse(defaults._calibration_explicit)
        self.assertFalse(defaults._alignment_explicit)

        rec_args = run_stage2_fbt.parse_args(["--record-video-dir", "recordings/test_rec"])
        self.assertEqual(rec_args.record_video_dir, Path("recordings/test_rec"))
        self.assertIsNone(rec_args.replay_video_dir)
        self.assertFalse(rec_args._calibration_explicit)

        rep_args = run_stage2_fbt.parse_args(
            [
                "--replay-video-dir",
                "recordings/test_rep",
                "--replay-realtime",
                "--calibration",
                "custom_cal.toml",
                "--alignment",
                "custom_align.json",
            ]
        )
        self.assertEqual(rep_args.replay_video_dir, Path("recordings/test_rep"))
        self.assertTrue(rep_args.replay_realtime)
        self.assertTrue(rep_args._calibration_explicit)
        self.assertTrue(rep_args._alignment_explicit)
        self.assertEqual(rep_args.calibration, Path("custom_cal.toml"))
        self.assertEqual(rep_args.alignment, Path("custom_align.json"))

        stderr_buf = io.StringIO()
        with contextlib.redirect_stderr(stderr_buf):
            with self.assertRaises(SystemExit) as ctx:
                run_stage2_fbt.parse_args(
                    [
                        "--record-video-dir",
                        "recordings/a",
                        "--replay-video-dir",
                        "recordings/b",
                    ]
                )
        self.assertEqual(ctx.exception.code, 2)

    def test_21_balanced_preset_follows_fast_kick_and_stays_quiet_at_rest(self) -> None:
        """A ~2.5 m/s leg swing must not be delayed or cut short, while a still foot stays smoothed."""
        base = _make_neutral_unity_skeleton_m()
        valid = np.ones(26, dtype=bool)
        rng = np.random.default_rng(7)
        flt = SkeletonFilter(preset="balanced", max_jump_m=0.45)
        swing_joints = (15, 20, 22, 24)  # left ankle, toes, heel
        truth, raw, filt = [], [], []
        for i in range(150):
            t = i / 30.0
            clean = base.copy()
            if t >= 2.0:  # 2 s at rest, then a 1 Hz swing with 0.4 m amplitude
                clean[list(swing_joints), 2] += 0.4 * math.sin(2.0 * math.pi * (t - 2.0))
            noisy = clean + rng.normal(0.0, 0.006, size=(26, 3))
            res = flt.update(noisy, valid, ts=t)
            truth.append(clean[15].copy())
            raw.append(noisy[15].copy())
            filt.append(res.points_3d_m[15].copy())
        truth_a, raw_a, filt_a = np.array(truth), np.array(raw), np.array(filt)

        speed = np.linalg.norm(np.gradient(truth_a, 1.0 / 30.0, axis=0), axis=1)
        err = np.linalg.norm(filt_a - truth_a, axis=1)
        self.assertLess(float(np.median(err[speed > 1.5])), 0.070)
        self.assertGreater(float(np.ptp(filt_a[60:, 2])), 0.92 * float(np.ptp(truth_a[60:, 2])))

        rest = slice(15, 58)
        self.assertLess(float(np.var(filt_a[rest], axis=0).sum()), 0.40 * float(np.var(raw_a[rest], axis=0).sum()))

    def test_22_balanced_preset_follows_fast_rotation_and_stays_quiet_at_rest(self) -> None:
        """A fast foot turn (~380 deg/s peak) must not trail behind, while a still foot stays smoothed."""
        rng = np.random.default_rng(5)
        flt = QuaternionOneEuroFilter(**SMOOTH_PRESETS["balanced"]["quat"])

        def yaw_quat(deg: float) -> np.ndarray:
            return rotmat_to_quat(euler_zxy_to_rotmat(0.0, deg, 0.0))

        def angle_deg(q0: np.ndarray, q1: np.ndarray) -> float:
            return math.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(q0, q1))))))

        fast_err, rest_raw, rest_filt = [], [], []
        for i in range(150):
            t = i / 30.0
            phase = 2.0 * math.pi * (t - 2.0)
            clean = 60.0 * math.sin(phase) if t >= 2.0 else 0.0  # 2 s at rest, then a 1 Hz turn
            noisy_q = yaw_quat(clean + float(rng.normal(0.0, 1.0)))
            out_q = flt(noisy_q, t)
            if t >= 2.0 and abs(math.cos(phase)) > 0.6:
                fast_err.append(angle_deg(out_q, yaw_quat(clean)))
            elif 0.5 <= t < 1.95:
                rest_raw.append(angle_deg(noisy_q, yaw_quat(0.0)))
                rest_filt.append(angle_deg(out_q, yaw_quat(0.0)))
        self.assertLess(float(np.median(fast_err)), 8.0)
        self.assertLess(float(np.mean(np.square(rest_filt))), 0.50 * float(np.mean(np.square(rest_raw))))

    def test_23_motion_predictor_leads_fast_joints_and_ignores_rest(self) -> None:
        base = _make_neutral_unity_skeleton_m()
        valid = np.ones(26, dtype=bool)
        valid[9] = False
        pts = base.copy()
        pts[9] = np.nan

        off = MotionPredictor(0.0)
        np.testing.assert_array_equal(off.update(pts, valid, 0.0), pts)

        pred = MotionPredictor(50.0)
        rng = np.random.default_rng(3)
        for i in range(30):  # left leg at a steady 2 m/s, ankle 16 only jitters by ~1 mm
            cur = pts.copy()
            cur[[11, 13, 15], 2] += 2.0 * i / 30.0
            cur[16] += rng.normal(0.0, 0.001, 3)
            out = pred.update(cur, valid, i / 30.0)
        self.assertAlmostEqual(float(out[15, 2] - cur[15, 2]), 0.10, delta=0.01)
        np.testing.assert_allclose(out[16], cur[16], atol=1e-9)
        self.assertTrue(bool(np.all(np.isnan(out[9]))))

        # A joint that reappears after an occlusion must not be thrown forward by the jump.
        hidden = valid.copy()
        hidden[15] = False
        pred.update(cur, hidden, 30 / 30.0)
        moved = cur.copy()
        moved[15, 2] += 0.5
        np.testing.assert_allclose(pred.update(moved, valid, 31 / 30.0)[15], moved[15], atol=1e-9)
        with self.assertRaises(ValueError):
            MotionPredictor(-1.0)

    def test_24_motion_predictor_keeps_bone_lengths(self) -> None:
        base = _make_neutral_unity_skeleton_m()
        valid = np.ones(26, dtype=bool)
        shin = base[15] - base[13]

        def kick(angle_rad: float) -> np.ndarray:
            cur = base.copy()
            c, s = math.cos(angle_rad), math.sin(angle_rad)
            cur[15] = base[13] + np.array([shin[0], c * shin[1] - s * shin[2], s * shin[1] + c * shin[2]])
            return cur

        # Shin swings out by 1.5 rad in 0.3 s (up to ~3 m/s at the ankle) and stops dead.
        pred = MotionPredictor(50.0)
        end = kick(-1.5)
        travel = kick(-1.5)[15] - kick(-1.49)[15]
        travel /= np.linalg.norm(travel)
        past_end = []
        lead = []
        for i in range(40):
            t = i / 30.0
            u = min(1.0, max(0.0, t - 0.2) / 0.3)
            cur = kick(-1.5 * 0.5 * (1.0 - math.cos(math.pi * u)))
            out = pred.update(cur, valid, t)
            self.assertAlmostEqual(float(np.linalg.norm(out[15] - out[13])), float(np.linalg.norm(shin)), delta=0.005)
            lead.append(float(np.linalg.norm(out[15] - cur[15])))
            past_end.append(float(np.dot(out[15] - end[15], travel)))
        self.assertGreater(max(lead), 0.08)
        self.assertLess(max(past_end), 0.076)  # 0.08 when bones may stretch
        np.testing.assert_allclose(out, end, atol=1e-9)

        # A squat over a planted foot: the knee leads, the foot must not slide with it.
        pred.reset()
        for i in range(15):
            cur = base.copy()
            cur[[11, 13], 1] -= 1.5 * i / 30.0
            out = pred.update(cur, valid, i / 30.0)
        self.assertLess(float(out[13, 1] - cur[13, 1]), -0.05)
        np.testing.assert_allclose(out[15], cur[15], atol=1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
