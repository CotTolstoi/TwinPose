"""Unit tests for Blender UDP telemetry sender, coordinate conversions, and CLI flags."""

from __future__ import annotations

import json
import socket

import numpy as np

from run_stage2_fbt import parse_args
from tracker_stage2.alignment import (
    IDX_HEAD,
    IDX_HIP,
    IDX_LEFT_ANKLE,
    IDX_LEFT_ELBOW,
    IDX_LEFT_HEEL,
    IDX_LEFT_HIP,
    IDX_LEFT_KNEE,
    IDX_LEFT_SHOULDER,
    IDX_LEFT_WRIST,
    IDX_NECK,
    IDX_RIGHT_ANKLE,
    IDX_RIGHT_ELBOW,
    IDX_RIGHT_HEEL,
    IDX_RIGHT_HIP,
    IDX_RIGHT_KNEE,
    IDX_RIGHT_SHOULDER,
    IDX_RIGHT_WRIST,
)
from tracker_stage2.blender_sender import (
    MAX_DATAGRAM_BYTES,
    RIG_ID_TO_TRACKER_NAME,
    BlenderUDPSender,
    unity_pos_to_blender,
    unity_rotmat_to_blender,
    unity_rotmat_to_blender_quat_wxyz,
)
from tracker_stage2.math_unity import euler_zxy_to_rotmat, quat_to_rotmat
from tracker_stage2.rig import (
    IDX_LEFT_BIG_TOE,
    IDX_LEFT_EAR,
    IDX_LEFT_SMALL_TOE,
    IDX_NOSE,
    IDX_RIGHT_BIG_TOE,
    IDX_RIGHT_EAR,
    IDX_RIGHT_SMALL_TOE,
    VRChatRigSynthesizer,
)


def _make_standing_unity_skeleton() -> tuple[np.ndarray, np.ndarray]:
    """Build a canonical standing skeleton in Unity meters (X right, Y up, Z forward)."""
    pts = np.zeros((26, 3), dtype=np.float64)
    val = np.ones(26, dtype=bool)

    pts[IDX_NOSE] = [0.0, 1.56, 0.10]
    pts[IDX_LEFT_EAR] = [-0.08, 1.58, 0.0]
    pts[IDX_RIGHT_EAR] = [0.08, 1.58, 0.0]
    pts[IDX_HEAD] = [0.0, 1.58, 0.0]
    pts[IDX_NECK] = [0.0, 1.42, 0.0]
    pts[IDX_HIP] = [0.0, 0.90, 0.0]

    pts[IDX_LEFT_SHOULDER] = [-0.18, 1.40, 0.0]
    pts[IDX_RIGHT_SHOULDER] = [0.18, 1.40, 0.0]
    pts[IDX_LEFT_ELBOW] = [-0.36, 1.22, 0.04]
    pts[IDX_RIGHT_ELBOW] = [0.36, 1.22, 0.04]
    pts[IDX_LEFT_WRIST] = [-0.50, 1.05, 0.08]
    pts[IDX_RIGHT_WRIST] = [0.50, 1.05, 0.08]

    pts[IDX_LEFT_HIP] = [-0.10, 0.90, 0.0]
    pts[IDX_RIGHT_HIP] = [0.10, 0.90, 0.0]
    pts[IDX_LEFT_KNEE] = [-0.10, 0.48, 0.02]
    pts[IDX_RIGHT_KNEE] = [0.10, 0.48, 0.02]
    pts[IDX_LEFT_ANKLE] = [-0.10, 0.02, 0.0]
    pts[IDX_RIGHT_ANKLE] = [0.10, 0.02, 0.0]

    pts[IDX_LEFT_BIG_TOE] = [-0.09, 0.01, 0.16]
    pts[IDX_LEFT_SMALL_TOE] = [-0.12, 0.01, 0.14]
    pts[IDX_LEFT_HEEL] = [-0.10, 0.01, -0.04]

    pts[IDX_RIGHT_BIG_TOE] = [0.09, 0.01, 0.16]
    pts[IDX_RIGHT_SMALL_TOE] = [0.12, 0.01, 0.14]
    pts[IDX_RIGHT_HEEL] = [0.10, 0.01, -0.04]

    # Fill remaining face indices (1, 2) cleanly so all 26 are finite
    pts[1] = [-0.03, 1.59, 0.09]
    pts[2] = [0.03, 1.59, 0.09]
    return pts, val


def test_unity_to_blender_coordinates_and_no_mirroring() -> None:
    p_u = np.array([0.25, 1.50, 0.60], dtype=np.float64)
    p_b = unity_pos_to_blender(p_u)
    np.testing.assert_allclose(p_b, [0.25, 0.60, 1.50], atol=1e-9)

    pts_u, _ = _make_standing_unity_skeleton()
    pts_b = unity_pos_to_blender(pts_u)
    assert pts_b.shape == (26, 3)

    # Left stays -X, Right stays +X (no mirroring), +Y_u becomes +Z_b, +Z_u becomes +Y_b
    assert pts_b[IDX_LEFT_HIP, 0] < 0.0
    assert pts_b[IDX_RIGHT_HIP, 0] > 0.0
    assert pts_b[IDX_HEAD, 2] > pts_b[IDX_HIP, 2] > pts_b[IDX_LEFT_ANKLE, 2] > 0.0
    assert pts_b[IDX_LEFT_BIG_TOE, 1] > pts_b[IDX_LEFT_HEEL, 1]


def test_unity_to_blender_rotations_and_quaternion_wxyz() -> None:
    # Identity rotation
    R_id = np.eye(3, dtype=np.float64)
    R_b_id = unity_rotmat_to_blender(R_id)
    np.testing.assert_allclose(R_b_id, np.eye(3), atol=1e-9)
    q_id = unity_rotmat_to_blender_quat_wxyz(R_id)
    np.testing.assert_allclose(q_id, [1.0, 0.0, 0.0, 0.0], atol=1e-9)

    # 90 deg yaw to the right in Unity (+90 deg around Unity +Y turns +Z forward into +X right)
    R_yaw_r = euler_zxy_to_rotmat(0.0, 90.0, 0.0)
    R_b_yaw = unity_rotmat_to_blender(R_yaw_r)
    assert abs(np.linalg.det(R_b_yaw) - 1.0) < 1e-7
    np.testing.assert_allclose(R_b_yaw.T @ R_b_yaw, np.eye(3), atol=1e-7)
    # Local forward (column 1 in Blender) should point along +X_b
    np.testing.assert_allclose(R_b_yaw[:, 1], [1.0, 0.0, 0.0], atol=1e-7)
    # Local up (column 2 in Blender) should stay +Z_b
    np.testing.assert_allclose(R_b_yaw[:, 2], [0.0, 0.0, 1.0], atol=1e-7)

    # Quaternion round-trip check
    q_wxyz = unity_rotmat_to_blender_quat_wxyz(R_yaw_r)
    assert abs(np.linalg.norm(q_wxyz) - 1.0) < 1e-9
    q_xyzw = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float64)
    np.testing.assert_allclose(quat_to_rotmat(q_xyzw), R_b_yaw, atol=1e-7)

    # Canonical standing rig pose check
    pts_u, val = _make_standing_unity_skeleton()
    rig = VRChatRigSynthesizer(preset="balanced")
    poses = rig.synthesize(pts_u, val, ts=1.0, profile="8pt", include_head=True)
    for tid in ("1", "2", "3", "4", "head"):
        R_b = unity_rotmat_to_blender(poses[tid].rotation_matrix)
        assert abs(np.linalg.det(R_b) - 1.0) < 1e-6
        # Local +Z (up) points strongly upward in Blender (+Z_b)
        assert R_b[2, 2] > 0.9
        # Local +Y (forward) points forward in Blender (+Y_b)
        assert R_b[1, 1] > 0.9


def test_packet_schema_size_under_4kb_and_roundtrip() -> None:
    pts_u, val = _make_standing_unity_skeleton()
    rig = VRChatRigSynthesizer(preset="balanced")
    poses = rig.synthesize(pts_u, val, ts=12.345, profile="8pt", include_head=True)

    sender = BlenderUDPSender()
    try:
        pkt = sender.build_packet(ts=12.345, points_unity_m=pts_u, valid=val, poses=poses, frame_id=42)
        raw = sender.encode_packet(pkt)
    finally:
        sender.close()

    assert len(raw) < MAX_DATAGRAM_BYTES
    decoded = json.loads(raw.decode("utf-8"))
    assert decoded["v"] == 1
    assert decoded["frame_id"] == 42
    assert len(decoded["valid_mask"]) == 26
    assert all(m == 1 for m in decoded["valid_mask"])
    assert set(decoded["trackers"].keys()) == set(RIG_ID_TO_TRACKER_NAME.values())

    for tname, tdata in decoded["trackers"].items():
        assert len(tdata["p"]) == 3
        assert len(tdata["q"]) == 4
        assert abs(np.linalg.norm(tdata["q"]) - 1.0) < 1e-3, f"Bad quat norm for {tname}"
    assert decoded["joints"]["head"][2] > decoded["joints"]["hip"][2] > decoded["joints"]["left_ankle"][2]
    assert decoded["trackers"]["left_foot"]["p"][2] >= 0.019


def test_nonblocking_send_without_listener_and_udp_loopback() -> None:
    pts_u, val = _make_standing_unity_skeleton()
    rig = VRChatRigSynthesizer(preset="balanced")
    poses = rig.synthesize(pts_u, val, ts=1.0, profile="8pt", include_head=True)

    # Obtain an unused ephemeral port with no listener
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
    unused_port = probe.getsockname()[1]
    probe.close()

    with BlenderUDPSender(host="127.0.0.1", port=unused_port) as sender:
        for i in range(25):
            ok = sender.send_frame(ts=1.0 + i * 0.033, points_unity_m=pts_u, valid=val, poses=poses)
            assert isinstance(ok, bool)
        assert sender.packets_sent == 25
        assert sender.last_send_ms < 5.0

    # Real loopback round-trip test
    rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_sock.bind(("127.0.0.1", 0))
    rx_sock.settimeout(1.0)
    rx_port = rx_sock.getsockname()[1]
    try:
        with BlenderUDPSender(host="127.0.0.1", port=rx_port) as sender:
            assert sender.send_frame(ts=2.5, points_unity_m=pts_u, valid=val, poses=poses, frame_id=7)
        data, _ = rx_sock.recvfrom(65535)
        msg = json.loads(data.decode("utf-8"))
        assert msg["frame_id"] == 7
        assert "waist" in msg["trackers"]
        assert "left_foot" in msg["trackers"]
        assert msg["joints"]["right_hip"][0] > 0.0
        assert msg["joints"]["left_hip"][0] < 0.0
    finally:
        rx_sock.close()


def test_run_stage2_fbt_blender_cli_flags() -> None:
    default_args = parse_args([])
    assert default_args.blender_preview is False
    assert default_args.blender_host == "127.0.0.1"
    assert default_args.blender_port == 9870

    custom_args = parse_args(
        [
            "--blender-preview",
            "--blender-host",
            "127.0.0.1",
            "--blender-port",
            "9911",
            "--tracker-backend",
            "steamvr",
        ]
    )
    assert custom_args.blender_preview is True
    assert custom_args.blender_host == "127.0.0.1"
    assert custom_args.blender_port == 9911
    assert custom_args.tracker_backend == "steamvr"
