"""Automated 12-test verification, real-replay regression, and GPU benchmark suite for Stage 2 FBT."""

from __future__ import annotations

import json
import math
import socket
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from tracker_stage1.calibration import BONE_PAIRS, load_calibration, triangulate_keypoints
from tracker_stage2.alignment import WorldAlignment, compute_tpose_alignment
from tracker_stage2.filtering import QuaternionOneEuroFilter, SkeletonFilter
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
