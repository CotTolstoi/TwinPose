"""Unit and contract tests for SlimeVR SteamVR backend and OSC decoupling."""

from __future__ import annotations

import math
import os
import struct
import time

import numpy as np
import pytest

import run_stage2_fbt
from tracker_stage2.gestures import GestureEvent
from tracker_stage2.math_unity import euler_zxy_to_rotmat, quat_to_rotmat
from tracker_stage2.osc_sender import VRChatOSCSender, decode_osc_packet
from tracker_stage2.rig import TRACKER_PROFILES, TrackerPose
from tracker_stage2.steamvr_sender import (
    DATA_SOURCE_FULL,
    ROLE_CHEST,
    ROLE_LEFT_ELBOW,
    ROLE_LEFT_FOOT,
    ROLE_LEFT_KNEE,
    ROLE_RIGHT_ELBOW,
    ROLE_RIGHT_FOOT,
    ROLE_RIGHT_KNEE,
    ROLE_WAIST,
    STATUS_OK,
    TRACKER_SPECS,
    SteamVRSlimeSender,
    decode_bridge_frames,
    decode_protobuf_message,
    encode_position,
    encode_tracker_added,
    encode_tracker_status,
    frame_bridge_message,
    unity_pose_to_openvr,
)
from tracker_stage2.telemetry_stage2 import Stage2Telemetry


def _make_pose(
    tid: str,
    pos: tuple[float, float, float],
    euler_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> TrackerPose:
    R = euler_zxy_to_rotmat(*euler_deg)
    return TrackerPose(
        tracker_id=tid,
        position_m=np.array(pos, dtype=np.float64),
        rotation_deg=np.array(euler_deg, dtype=np.float64),
        rotation_matrix=R,
        valid=True,
    )


def test_protobuf_wire_encoding_and_bridge_framing() -> None:
    ta_bytes = encode_tracker_added(
        tracker_id=1,
        tracker_serial="VRCT_Waist",
        tracker_name="VRChatTracker Waist",
        tracker_role=ROLE_WAIST,
        manufacturer="VRChatTracker",
    )
    # ProtobufMessage.tracker_added is field 3, wire type 2 -> tag 0x1A
    assert ta_bytes[0] == 0x1A
    framed_ta = frame_bridge_message(ta_bytes)
    (wrapped_len,) = struct.unpack("<I", framed_ta[:4])
    assert wrapped_len == len(ta_bytes) + 4
    frames = decode_bridge_frames(framed_ta)
    assert len(frames) == 1
    variant, fields = decode_protobuf_message(frames[0])
    assert variant == "tracker_added"
    assert fields == {
        "tracker_id": 1,
        "tracker_serial": "VRCT_Waist",
        "tracker_name": "VRChatTracker Waist",
        "tracker_role": ROLE_WAIST,
        "manufacturer": "VRChatTracker",
    }

    # Verify Position encodes x/y/z even when 0.0 (optional proto3 presence!)
    pos_bytes = encode_position(
        tracker_id=2,
        x=0.0,
        y=0.95,
        z=-0.125,
        qx=0.0,
        qy=0.0,
        qz=0.0,
        qw=1.0,
        data_source=DATA_SOURCE_FULL,
    )
    assert pos_bytes[0] == 0x0A  # ProtobufMessage.position = field 1, wire type 2
    framed_pos = frame_bridge_message(pos_bytes)
    variant_p, fields_p = decode_protobuf_message(decode_bridge_frames(framed_pos)[0])
    assert variant_p == "position"
    assert fields_p["tracker_id"] == 2
    assert fields_p["x"] == pytest.approx(0.0, abs=1e-6)
    assert fields_p["y"] == pytest.approx(0.95, abs=1e-6)
    assert fields_p["z"] == pytest.approx(-0.125, abs=1e-6)
    assert fields_p["qx"] == pytest.approx(0.0, abs=1e-6)
    assert fields_p["qy"] == pytest.approx(0.0, abs=1e-6)
    assert fields_p["qz"] == pytest.approx(0.0, abs=1e-6)
    assert fields_p["qw"] == pytest.approx(1.0, abs=1e-6)
    assert fields_p["data_source"] == DATA_SOURCE_FULL

    st_bytes = encode_tracker_status(tracker_id=3, status=STATUS_OK)
    assert st_bytes[0] == 0x22  # ProtobufMessage.tracker_status = field 4, wire type 2
    variant_s, fields_s = decode_protobuf_message(st_bytes)
    assert variant_s == "tracker_status"
    assert fields_s == {"tracker_id": 3, "status": STATUS_OK}


def test_tracker_specs_match_slimevr_roles() -> None:
    expected_roles = {
        "1": ROLE_WAIST,
        "2": ROLE_LEFT_FOOT,
        "3": ROLE_RIGHT_FOOT,
        "4": ROLE_CHEST,
        "5": ROLE_LEFT_KNEE,
        "6": ROLE_RIGHT_KNEE,
        "7": ROLE_LEFT_ELBOW,
        "8": ROLE_RIGHT_ELBOW,
    }
    for tid, role in expected_roles.items():
        assert TRACKER_SPECS[tid].tracker_role == role
        assert TRACKER_SPECS[tid].tracker_id == int(tid)


def test_unity_to_openvr_coordinate_and_quaternion_invariants() -> None:
    # Identity orientation: +Z forward in Unity -> (x, y, -z) position, identity quat
    p_ovr, q_ovr = unity_pose_to_openvr(
        np.array([0.25, 1.10, 0.40]),
        np.eye(3, dtype=np.float64),
    )
    assert p_ovr == pytest.approx((0.25, 1.10, -0.40), abs=1e-7)
    assert math.isclose(sum(v * v for v in q_ovr), 1.0, rel_tol=1e-9, abs_tol=1e-9)
    assert q_ovr == pytest.approx((0.0, 0.0, 0.0, 1.0), abs=1e-7)

    # Yaw +90 deg in Unity maps local +Z forward -> world +X right.
    # In OpenVR (local -Z forward), the converted rotation must map local [0, 0, -1] -> world [+1, 0, 0].
    R_unity_yaw90 = euler_zxy_to_rotmat(0.0, 90.0, 0.0)
    _, q_yaw = unity_pose_to_openvr(np.zeros(3), R_unity_yaw90)
    assert math.isclose(sum(v * v for v in q_yaw), 1.0, rel_tol=1e-9, abs_tol=1e-9)
    assert q_yaw[3] >= 0.0
    R_ovr = quat_to_rotmat(np.array(q_yaw, dtype=np.float64))
    assert np.linalg.det(R_ovr) == pytest.approx(1.0, abs=1e-6)
    fwd_world = R_ovr @ np.array([0.0, 0.0, -1.0])
    assert fwd_world == pytest.approx(np.array([1.0, 0.0, 0.0]), abs=1e-6)

    # Arbitrary multi-axis rotation preserves unit norm & proper SO(3) determinant
    R_arb = euler_zxy_to_rotmat(18.0, -37.0, 12.0)
    _, q_arb = unity_pose_to_openvr(np.array([-0.1, 0.8, -0.3]), R_arb)
    assert math.isclose(sum(v * v for v in q_arb), 1.0, rel_tol=1e-9, abs_tol=1e-9)
    assert np.linalg.det(quat_to_rotmat(np.array(q_arb))) == pytest.approx(1.0, abs=1e-6)


def test_steamvr_sender_nonblocking_when_absent_and_live_pipe_roundtrip() -> None:
    pipe_name = rf"\\.\pipe\VRChatTrackerTest_{os.getpid()}_{int(time.time() * 1000)}"
    sender = SteamVRSlimeSender(pipe_name=pipe_name, dry_run=False)
    poses_3pt = {
        "1": _make_pose("1", (0.0, 0.95, 0.10)),
        "2": _make_pose("2", (-0.12, 0.05, 0.02)),
        "3": _make_pose("3", (0.12, 0.05, -0.02)),
    }
    try:
        # Must never block or crash when SteamVR is closed / no client connected
        t0 = time.perf_counter()
        for _ in range(30):
            res = sender.send_poses(poses_3pt, TRACKER_PROFILES["3pt"])
            assert res is False
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 250.0
        assert sender.connected is False

        if os.name == "nt":
            # Connect a simulated SlimeVR-OpenVR-Driver client to the pipe
            import threading

            chunks: list[bytes] = []
            stop_read = threading.Event()
            with open(pipe_name, "r+b", buffering=0) as client:
                fd = client.fileno()

                def _reader() -> None:
                    while not stop_read.is_set():
                        try:
                            data = os.read(fd, 4096)
                            if not data:
                                break
                            chunks.append(data)
                        except OSError:
                            break

                rt = threading.Thread(target=_reader, daemon=True)
                rt.start()

                deadline = time.perf_counter() + 2.0
                while not sender.connected and time.perf_counter() < deadline:
                    time.sleep(0.01)
                assert sender.connected is True

                sender.send_poses(poses_3pt, TRACKER_PROFILES["3pt"])
                time.sleep(0.08)

                # Expand profile dynamically to 6pt and send another frame
                poses_6pt = dict(poses_3pt)
                poses_6pt.update(
                    {
                        "4": _make_pose("4", (0.0, 1.30, 0.08)),
                        "5": _make_pose("5", (-0.12, 0.50, 0.04)),
                        "6": _make_pose("6", (0.12, 0.50, 0.04)),
                    }
                )
                sender.send_poses(poses_6pt, TRACKER_PROFILES["6pt"])
                time.sleep(0.08)

                sender.close()
                stop_read.set()
                rt.join(timeout=1.0)

            raw = b"".join(chunks)
            decoded = [decode_protobuf_message(p) for p in decode_bridge_frames(raw)]
            added_ids = {f["tracker_id"] for kind, f in decoded if kind == "tracker_added"}
            pos_ids = {f["tracker_id"] for kind, f in decoded if kind == "position"}
            assert added_ids == {1, 2, 3, 4, 5, 6}
            assert {1, 2, 3}.issubset(pos_ids)
    finally:
        sender.close()


def test_osc_decoupling_in_steamvr_mode_and_vrchat_features() -> None:
    osc = VRChatOSCSender(dry_run=True, enable_trackers=False)
    poses = {
        "1": _make_pose("1", (0.0, 1.0, 0.0)),
        "2": _make_pose("2", (-0.1, 0.05, 0.0)),
        "3": _make_pose("3", (0.1, 0.05, 0.0)),
        "head": _make_pose("head", (0.0, 1.65, 0.0)),
    }

    # Tracker and head alignment packets must be completely suppressed
    assert osc.send_trackers(poses, TRACKER_PROFILES["3pt"], include_head=True) is False
    assert osc.send_head_pulse(poses["head"]) is False
    assert osc.packets_sent == 0
    assert osc.last_packet_bytes == b""

    # VRChat-only OSC features must still work normally
    assert osc.trigger_input_pulse("/input/Voice", duration_ms=80.0, now_s=1.0) is True
    assert decode_osc_packet(osc.last_packet_bytes) == [("/input/Voice", ",i", (1,))]
    released = osc.poll_input_pulses(now_s=1.10)
    assert released == ["/input/Voice"]
    assert decode_osc_packet(osc.last_packet_bytes) == [("/input/Voice", ",i", (0,))]

    assert osc.send_avatar_param("FBTActive", True) is True
    assert decode_osc_packet(osc.last_packet_bytes) == [("/avatar/parameters/FBTActive", ",T", (True,))]

    assert osc.send_avatar_param("/avatar/parameters/FBTScore", 0.75) is True
    assert decode_osc_packet(osc.last_packet_bytes) == [("/avatar/parameters/FBTScore", ",f", (0.75,))]

    assert osc.send_chatbox_input("FBT ON", send_immediately=True, notify=False) is True
    assert decode_osc_packet(osc.last_packet_bytes) == [("/chatbox/input", ",sTF", ("FBT ON", True, False))]
    osc.close()


def test_cli_flags_and_gesture_routing_separation() -> None:
    default_args = run_stage2_fbt.parse_args([])
    assert default_args.tracker_backend == "steamvr"
    assert default_args.osc_gestures is True

    osc_args = run_stage2_fbt.parse_args(["--tracker-backend", "osc", "--no-osc-gestures"])
    assert osc_args.tracker_backend == "osc"
    assert osc_args.osc_gestures is False

    osc = VRChatOSCSender(dry_run=True, enable_trackers=False)
    telemetry = Stage2Telemetry({"detector": ["test"], "pose": ["test"]}, {})
    poses = {"head": _make_pose("head", (0.0, 1.65, 0.0))}
    events = [
        GestureEvent("both_hands_above_head", "local", "head_pulse", 0.0, 1.0),
        GestureEvent("right_hand_to_ear", "osc_input", "/input/Voice", 80.0, 1.0),
    ]
    tracking_on = run_stage2_fbt._apply_gesture_events(
        events,
        poses,
        osc,
        telemetry,
        tracking_enabled=True,
        now_s=1.0,
        tracker_backend="steamvr",
        osc_gestures_enabled=True,
    )
    assert tracking_on is True
    # Only /input/Voice was emitted; head_pulse was skipped in steamvr mode
    assert osc.packets_sent == 1
    assert decode_osc_packet(osc.last_packet_bytes) == [("/input/Voice", ",i", (1,))]
    osc.close()
