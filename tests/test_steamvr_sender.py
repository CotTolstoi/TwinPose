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
    DEFAULT_STEAMVR_PIPE,
    ROLE_CHEST,
    ROLE_LEFT_ELBOW,
    ROLE_LEFT_FOOT,
    ROLE_LEFT_KNEE,
    ROLE_RIGHT_ELBOW,
    ROLE_RIGHT_FOOT,
    ROLE_RIGHT_KNEE,
    ROLE_WAIST,
    STATUS_DISCONNECTED,
    STATUS_OK,
    TRACKER_SPECS,
    SteamVRSlimeSender,
    decode_bridge_frames,
    decode_protobuf_message,
    encode_position,
    encode_tracker_added,
    encode_tracker_status,
    encode_version,
    frame_bridge_message,
    is_named_pipe_available,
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


# ---------------------------------------------------------------------------
# Live pipe behaviour against an imitation of the driver (a separate pipe name per test)
# ---------------------------------------------------------------------------

windows_only = pytest.mark.skipif(os.name != "nt", reason="Windows named pipes")

POSES_3PT = {
    "1": _make_pose("1", (0.0, 0.95, 0.10)),
    "2": _make_pose("2", (-0.12, 0.05, 0.02)),
    "3": _make_pose("3", (0.12, 0.05, -0.02)),
}


def _wait_until(condition, timeout_s: float = 5.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return bool(condition())


@pytest.fixture
def pipe_pair():
    """Factory: a sender and a fake driver connected through a test-only pipe."""
    from tools.steamvr_pipe_check import FakeSlimeVRDriver

    opened = []

    def make(sender_kwargs: dict | None = None, **driver_kwargs):
        pipe_name = rf"\\.\pipe\TwinPoseTest_{os.getpid()}_{time.time_ns()}"
        sender = SteamVRSlimeSender(pipe_name=pipe_name, **(sender_kwargs or {}))
        driver = FakeSlimeVRDriver(pipe_name, reconnect_s=0.05, **driver_kwargs)
        opened.append((sender, driver))
        assert _wait_until(lambda: sender.connected and driver.connected.is_set())
        return sender, driver

    yield make
    for sender, driver in opened:
        driver.paused.clear()
        sender.close()
        driver.stop()


def _positions(driver) -> list[dict[str, object]]:
    return [f for variant, f in driver.messages if variant == "position"]


@windows_only
def test_each_tracker_is_registered_before_its_first_pose(pipe_pair) -> None:
    sender, driver = pipe_pair()
    sender.send_poses(POSES_3PT, TRACKER_PROFILES["3pt"])
    assert _wait_until(lambda: len(_positions(driver)) == 3)

    expected = [("VRCT_Waist", ROLE_WAIST), ("VRCT_LeftFoot", ROLE_LEFT_FOOT), ("VRCT_RightFoot", ROLE_RIGHT_FOOT)]
    registered = driver.messages[:6]
    for i, (serial, role) in enumerate(expected):
        assert registered[2 * i][0] == "tracker_added"
        assert registered[2 * i][1]["tracker_serial"] == serial
        assert registered[2 * i][1]["tracker_role"] == role
        assert registered[2 * i + 1] == ("tracker_status", {"tracker_id": i + 1, "status": STATUS_OK})
    assert driver.errors == []
    assert sender.packets_sent == 9
    assert sender.packets_dropped == 0
    sender.close()
    stats = sender.get_telemetry()
    assert (stats["connected"], stats["ever_connected"]) == (False, True)


@windows_only
@pytest.mark.parametrize("busy", [False, True])
def test_close_reports_trackers_disconnected(pipe_pair, busy: bool) -> None:
    for _ in range(3):
        sender, driver = pipe_pair()
        sender.send_poses(POSES_3PT, TRACKER_PROFILES["3pt"])
        assert _wait_until(lambda: len(driver.devices) == 3)
        if busy:
            sender.send_poses(POSES_3PT, TRACKER_PROFILES["3pt"])
        sender.close()
        assert _wait_until(lambda: not driver.connected.is_set())
        # Nothing may follow the report: any pose would switch the tracker on again in SteamVR.
        assert driver.messages[-3:] == [
            ("tracker_status", {"tracker_id": tid, "status": STATUS_DISCONNECTED}) for tid in (1, 2, 3)
        ]
        assert not any(dev.connected for dev in driver.devices.values())
        assert driver.errors == []


@windows_only
def test_frozen_driver_blocks_neither_poses_nor_close(pipe_pair) -> None:
    sender, driver = pipe_pair(other_devices=0)
    poses = {tid: _make_pose(tid, (0.0, 1.0, 0.0)) for tid in TRACKER_PROFILES["8pt"]}
    sender.send_poses(poses, TRACKER_PROFILES["8pt"])
    assert _wait_until(lambda: len(_positions(driver)) == 8)

    driver.paused.set()

    def send_until_dropped() -> bool:
        t0 = time.perf_counter()
        sender.send_poses(poses, TRACKER_PROFILES["8pt"])
        slowest.append(time.perf_counter() - t0)
        time.sleep(0.01)
        return not sender.connected

    slowest: list[float] = []
    assert _wait_until(send_until_dropped, timeout_s=10.0)  # the 8 KB buffer fills, then a write times out
    assert sorted(slowest)[len(slowest) // 2] < 0.02
    assert sender.packets_dropped >= 8

    # Reading again: the driver finds the pipe closed, reconnects, and gets every tracker anew.
    driver.paused.clear()
    assert _wait_until(lambda: sender.reconnect_count == 1 and sender.connected)
    before = len(_positions(driver))
    sender.send_poses(poses, TRACKER_PROFILES["8pt"])
    assert _wait_until(lambda: len(_positions(driver)) >= before + 8)
    assert driver.errors == []

    driver.paused.set()
    t0 = time.perf_counter()
    sender.close()
    assert time.perf_counter() - t0 < 1.5


@windows_only
def test_short_driver_pause_loses_nothing(pipe_pair) -> None:
    sender, driver = pipe_pair()
    sent = 0
    for i in range(20):
        if i == 5:
            driver.paused.set()
        if i == 15:
            driver.paused.clear()
        sender.send_poses(POSES_3PT, TRACKER_PROFILES["3pt"])
        sent += 3
        time.sleep(0.02)
    assert _wait_until(lambda: len(_positions(driver)) + sender.packets_dropped == sent)
    assert sender.reconnect_count == 0
    assert driver.errors == []


@windows_only
def test_trackers_are_registered_again_after_driver_restart(pipe_pair) -> None:
    sender, driver = pipe_pair()
    sender.send_poses(POSES_3PT, TRACKER_PROFILES["3pt"])
    assert _wait_until(lambda: len(_positions(driver)) == 3)

    driver.drop_connection()
    assert _wait_until(lambda: sender.reconnect_count == 1 and sender.connected)
    sender.send_poses(POSES_3PT, TRACKER_PROFILES["3pt"])
    assert _wait_until(lambda: len(_positions(driver)) == 6)

    added = [f["tracker_id"] for variant, f in driver.messages if variant == "tracker_added"]
    assert added == [1, 2, 3, 1, 2, 3]
    assert sender.packets_sent == 18
    assert sender.packets_dropped == 0


@windows_only
def test_empty_tracker_list_switches_trackers_off_and_poses_bring_them_back(pipe_pair) -> None:
    sender, driver = pipe_pair()
    sender.send_poses(POSES_3PT, TRACKER_PROFILES["3pt"])
    assert _wait_until(lambda: len(_positions(driver)) == 3)
    sender.send_poses({}, ())
    assert _wait_until(lambda: not any(dev.connected for dev in driver.devices.values()))
    sender.send_poses(POSES_3PT, TRACKER_PROFILES["3pt"])
    assert _wait_until(lambda: all(dev.connected for dev in driver.devices.values()))


def test_poses_replaced_before_sending_count_as_dropped_only_while_connected() -> None:
    sender = SteamVRSlimeSender(pipe_name=r"\\.\pipe\TwinPoseTest_unused", auto_start=False)
    for _ in range(3):
        sender.send_poses(POSES_3PT, TRACKER_PROFILES["3pt"])
    assert sender.packets_dropped == 0  # SteamVR closed: there is nobody to miss them

    sender.connected = True
    sender.send_poses(POSES_3PT, TRACKER_PROFILES["3pt"])
    sender.send_poses(POSES_3PT, TRACKER_PROFILES["3pt"])
    assert sender.packets_dropped == 6

    broken = dict(POSES_3PT)
    broken["1"] = _make_pose("1", (float("nan"), 1.0, 0.0))
    sender._pending_batch, sender._pending_msg_count = None, 0
    sender.send_poses(broken, TRACKER_PROFILES["3pt"])
    assert sender.packets_dropped == 7
    assert len(decode_bridge_frames(sender.last_packet_bytes)) == 2


@windows_only
def test_all_driver_messages_arrive_even_when_split() -> None:
    pipe_name = rf"\\.\pipe\TwinPoseTest_{os.getpid()}_{time.time_ns()}"
    got: list[tuple[str, dict[str, object]]] = []
    sender = SteamVRSlimeSender(pipe_name=pipe_name, on_driver_message=lambda variant, f: got.append((variant, f)))
    try:
        assert _wait_until(lambda: is_named_pipe_available(pipe_name))
        stream = frame_bridge_message(encode_version())
        stream += b"".join(
            frame_bridge_message(encode_position(i, 0.1, 1.7, 0.2, 0.0, 0.0, 0.0, 1.0)) for i in range(1, 1001)
        )
        with open(pipe_name, "r+b", buffering=0) as client:
            for start in range(0, len(stream), 997):  # never on a message boundary
                os.write(client.fileno(), stream[start : start + 997])
            assert _wait_until(lambda: len(got) == 1001)
        assert got[0] == ("version", {"protocol_version": 2})
        assert [f["tracker_id"] for _, f in got[1:]] == list(range(1, 1001))
    finally:
        sender.close()


@windows_only
def test_looking_for_the_pipe_does_not_connect_to_it() -> None:
    pipe_name = rf"\\.\pipe\TwinPoseTest_{os.getpid()}_{time.time_ns()}"
    assert is_named_pipe_available(pipe_name) is False
    sender = SteamVRSlimeSender(pipe_name=pipe_name)
    try:
        assert _wait_until(lambda: is_named_pipe_available(pipe_name))
        time.sleep(0.1)
        assert sender.connected is False
        assert sender._has_connected_once is False
    finally:
        sender.close()


# ---------------------------------------------------------------------------
# Axes and handedness, compared with values worked out by hand
# ---------------------------------------------------------------------------

_H = math.sqrt(0.5)


@windows_only
@pytest.mark.parametrize(
    ("euler_deg", "expected_quat"),
    [
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
        ((0.0, 90.0, 0.0), (0.0, -_H, 0.0, _H)),  # turn right: clockwise from above, negative about +Y
        ((90.0, 0.0, 0.0), (-_H, 0.0, 0.0, _H)),  # tilt forward: forward axis points down
        ((0.0, 0.0, 90.0), (0.0, 0.0, _H, _H)),  # right side goes up
    ],
)
def test_known_pose_reaches_the_driver_in_openvr_axes(pipe_pair, euler_deg, expected_quat) -> None:
    sender, driver = pipe_pair()
    sender.send_poses({"2": _make_pose("2", (-0.2, 0.1, 0.5), euler_deg)}, ("2",))
    assert _wait_until(lambda: len(_positions(driver)) == 1)
    foot = driver.devices[2]
    assert foot.position == pytest.approx((-0.2, 0.1, -0.5), abs=1e-6)  # left, up, forward = -Z
    assert foot.quat == pytest.approx(expected_quat, abs=1e-6)


@pytest.mark.parametrize("turn_right_deg", [0.0, 90.0])
def test_person_in_front_of_camera_ends_up_unmirrored_in_openvr(turn_right_deg: float) -> None:
    """OpenCV points -> T-pose alignment -> rig -> OpenVR, for a person who faces the camera."""
    from test_stage2_fbt import _make_neutral_unity_skeleton_m
    from tracker_stage2.alignment import compute_tpose_alignment
    from tracker_stage2.rig import VRChatRigSynthesizer

    def seen_by_camera(body_m: np.ndarray) -> np.ndarray:
        # Camera 1.2 m high, person 3 m away: their right is image left, their forward is towards the camera.
        x, y, z = body_m.T
        return np.column_stack([-x, 1.2 - y, 3.0 - z]) * 1000.0

    valid = np.ones(26, dtype=bool)
    tpose = seen_by_camera(_make_neutral_unity_skeleton_m())
    align = compute_tpose_alignment(np.repeat(tpose[None], 5, axis=0), np.ones((5, 26), dtype=bool))

    body = _make_neutral_unity_skeleton_m()
    body[[13, 15, 20, 22, 24]] += (0.0, 0.3, 0.4)  # left leg up and forward
    body = body @ euler_zxy_to_rotmat(0.0, turn_right_deg, 0.0).T
    poses = VRChatRigSynthesizer().synthesize(align.cv_to_unity(seen_by_camera(body)), valid, ts=0.0, profile="3pt")
    waist, left, right = (unity_pose_to_openvr(poses[t].position_m, poses[t].rotation_matrix) for t in "123")

    # OpenVR: +X right, +Y up, -Z forward. After a right turn the person's forward is +X and right is +Z.
    c, s = math.cos(math.radians(turn_right_deg)), math.sin(math.radians(turn_right_deg))
    fwd, side = np.array([s, 0.0, -c]), np.array([c, 0.0, s])
    assert np.dot(left[0], side) == pytest.approx(-0.11, abs=0.005)
    assert np.dot(right[0], side) == pytest.approx(0.11, abs=0.005)
    assert np.dot(left[0], fwd) - np.dot(right[0], fwd) == pytest.approx(0.4, abs=0.005)
    assert left[0][1] - right[0][1] == pytest.approx(0.3, abs=0.005)
    for _, quat in (waist, right):
        R = quat_to_rotmat(np.array(quat))
        assert np.dot(R @ [0.0, 0.0, -1.0], fwd) > 0.98
        assert np.dot(R @ [1.0, 0.0, 0.0], side) > 0.98


# ---------------------------------------------------------------------------
# tools/steamvr_pipe_check.py
# ---------------------------------------------------------------------------


@windows_only
def test_pipe_check_tool_passes_with_fake_driver_and_fails_without(capsys) -> None:
    from tools import steamvr_pipe_check as check

    assert check.main(["--fake-driver", "--step-s", "0.2"]) == 0
    out = capsys.readouterr().out
    assert "The driver answered: protocol 2" in out
    assert "RESULT: OK" in out

    ok, stats = check.run_check(rf"\\.\pipe\TwinPoseTest_{os.getpid()}_{time.time_ns()}", 0.1, 0.2)
    assert ok is False
    assert stats["connected"] is False
    with pytest.raises(ValueError):
        check.FakeSlimeVRDriver(DEFAULT_STEAMVR_PIPE)


@windows_only
def test_pipe_check_tool_does_not_start_when_it_cannot_work(monkeypatch) -> None:
    from tools import steamvr_pipe_check as check

    def must_not_run(*_args):
        raise AssertionError("the real pipe must stay untouched")

    monkeypatch.setattr(check, "run_check", must_not_run)
    monkeypatch.setattr(check, "is_named_pipe_available", lambda _name: True)
    assert check.main([]) == 2
    monkeypatch.setattr(check, "is_named_pipe_available", lambda _name: False)
    monkeypatch.setattr(check, "_steamvr_running", lambda: False)
    assert check.main([]) == 2


@windows_only
def test_pipe_check_path_moves_what_it_says() -> None:
    from tools.steamvr_pipe_check import REST_POSITIONS, STEPS, path_poses

    for step in range(len(STEPS)):
        for tid, pose in path_poses(step, 1.0).items():
            assert pose.position_m == pytest.approx(REST_POSITIONS[tid], abs=1e-9)
    peak = {
        (step, tid): unity_pose_to_openvr(p.position_m, p.rotation_matrix)[0]
        for step in range(len(STEPS))
        for tid, p in path_poses(step, 0.5).items()
    }
    assert peak[1, "1"] == pytest.approx((0.0, 1.3, 0.0), abs=1e-9)
    assert peak[2, "2"] == pytest.approx((-0.15, 0.5, -0.4), abs=1e-9)  # forward is -Z
    assert peak[3, "3"] == pytest.approx((0.65, 0.1, 0.0), abs=1e-9)
    # After the right turn the left foot is farther forward than the right one.
    assert peak[4, "2"] == pytest.approx((0.0, 0.1, -0.65), abs=1e-9)
    assert peak[4, "3"] == pytest.approx((0.0, 0.1, -0.35), abs=1e-9)
