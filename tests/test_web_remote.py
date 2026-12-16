"""Unit and integration tests for LAN Web Remote (PWA, WebSocket, OSC locomotion, dispatch)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import struct
import time
import urllib.request

import numpy as np

from run_stage2_fbt import Stage2ControlState, dispatch_remote_command, parse_args
from tracker_stage2.alignment import TposeCalibrator
from tracker_stage2.filtering import SkeletonFilter
from tracker_stage2.osc_sender import VRChatOSCSender, decode_osc_packet
from tracker_stage2.rig import TrackerPose, VRChatRigSynthesizer
from tracker_stage2.web_remote import LocomotionOSCController, RemoteCommand, WebRemoteServer


def _ws_send_masked_text(sock: socket.socket, text: str) -> None:
    payload = text.encode("utf-8")
    n = len(payload)
    header = bytearray([0x81])
    if n < 126:
        header.append(0x80 | n)
    elif n <= 0xFFFF:
        header.append(0x80 | 126)
        header.extend(struct.pack(">H", n))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack(">Q", n))
    mask = os.urandom(4)
    header.extend(mask)
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    sock.sendall(bytes(header) + masked)


def _ws_recv_text(sock: socket.socket) -> str:
    def recv_exact(k: int) -> bytes:
        buf = bytearray()
        while len(buf) < k:
            chunk = sock.recv(k - len(buf))
            if not chunk:
                raise EOFError("EOF")
            buf.extend(chunk)
        return bytes(buf)

    b1, b2 = recv_exact(2)
    length = b2 & 0x7F
    if length == 126:
        (length,) = struct.unpack(">H", recv_exact(2))
    elif length == 127:
        (length,) = struct.unpack(">Q", recv_exact(8))
    if b2 & 0x80:
        _ = recv_exact(4)
    data = recv_exact(length)
    return data.decode("utf-8")


def test_parse_args_web_remote_flags() -> None:
    args_default = parse_args([])
    assert args_default.web_remote is False
    assert args_default.web_remote_port == 8090

    args_custom = parse_args(["--web-remote", "--web-remote-port", "8199"])
    assert args_custom.web_remote is True
    assert args_custom.web_remote_port == 8199


def test_dispatch_remote_command_flow() -> None:
    state = Stage2ControlState(profile="3pt", smooth_preset="balanced", osc_enabled=True)
    calibrator = TposeCalibrator(countdown_s=3.0, target_frames=10)
    skel_filter = SkeletonFilter(preset="balanced")
    rig = VRChatRigSynthesizer(preset="balanced")
    osc = VRChatOSCSender(dry_run=True, enable_trackers=True)

    # T-pose align
    assert not calibrator.is_active
    dispatch_remote_command(RemoteCommand("tpose"), state, now_s=10.0, calibrator=calibrator)
    assert calibrator.is_active

    # Profile switch
    dispatch_remote_command(RemoteCommand("set_profile", "6pt"), state, now_s=10.1)
    assert state.profile == "6pt"
    dispatch_remote_command(RemoteCommand("set_profile", "8pt"), state, now_s=10.2)
    assert state.profile == "8pt"

    # Smoothing switch propagates to filter and rig (supports low/balanced/high and snappy/balanced/smooth)
    dispatch_remote_command(
        RemoteCommand("set_smoothing", "high"),
        state,
        now_s=10.3,
        skel_filter=skel_filter,
        rig=rig,
    )
    assert state.smooth_preset == "smooth"
    assert skel_filter.preset == "smooth"
    assert rig.preset == "smooth"

    dispatch_remote_command(
        RemoteCommand("set_smoothing", "low"),
        state,
        now_s=10.35,
        skel_filter=skel_filter,
        rig=rig,
    )
    assert state.smooth_preset == "snappy"
    assert skel_filter.preset == "snappy"
    assert rig.preset == "snappy"

    # Pause / Resume
    dispatch_remote_command(RemoteCommand("toggle_pause"), state, now_s=10.4)
    assert state.osc_enabled is False
    dispatch_remote_command(RemoteCommand("toggle_pause"), state, now_s=10.5)
    assert state.osc_enabled is True

    # Head align pulse (OSC mode)
    head_pose = TrackerPose(
        tracker_id="head",
        position_m=np.array([0.0, 1.65, 0.0]),
        rotation_deg=np.array([0.0, 15.0, 0.0]),
        rotation_matrix=np.eye(3, dtype=np.float64),
        valid=True,
    )
    prev_packets = osc.packets_sent
    dispatch_remote_command(
        RemoteCommand("head_align"),
        state,
        now_s=10.6,
        osc=osc,
        poses={"head": head_pose},
        use_steamvr=False,
    )
    assert osc.packets_sent == prev_packets + 1
    decoded_head = decode_osc_packet(osc.last_packet_bytes)
    assert decoded_head[0][0] == "/tracking/trackers/head/position"

    # SteamVR recenter callback
    called = {"recenter": False}

    def fake_recenter() -> tuple[bool, str]:
        called["recenter"] = True
        return True, "Recentered OK"

    msg = dispatch_remote_command(
        RemoteCommand("steamvr_recenter"),
        state,
        now_s=10.7,
        on_steamvr_recenter=fake_recenter,
    )
    assert called["recenter"] is True
    assert "Recentered" in msg

    # VRChat calibrate OSC pulse + poll release
    dispatch_remote_command(
        RemoteCommand("vrchat_calibrate"),
        state,
        now_s=10.8,
        osc=osc,
        osc_gestures_enabled=True,
    )
    decoded_cal = decode_osc_packet(osc.last_packet_bytes)
    assert decoded_cal[0] == ("/input/QuickMenuToggleLeft", ",i", (1,))
    released = osc.poll_input_pulses(now_s=11.0)
    assert "/input/QuickMenuToggleLeft" in released
    osc.close()


def test_locomotion_osc_deadzone_throttle_and_failsafe() -> None:
    sent_packets: list[bytes] = []
    ctrl = LocomotionOSCController(
        dry_run=True,
        deadzone=0.08,
        throttle_hz=30.0,
        failsafe_timeout_s=0.50,
        send_fn=lambda data: sent_packets.append(data) or True,
    )

    # Inside deadzone -> clamped to 0.0 (no movement packets needed initially)
    ctrl.update_axes(vertical=0.05, horizontal=-0.07, now_s=1.00)
    assert not ctrl.is_moving
    assert len(sent_packets) == 0

    # Active movement sends /input/Vertical and /input/Horizontal immediately
    ctrl.update_axes(vertical=1.5, horizontal=-0.5, now_s=1.01)
    assert ctrl.is_moving
    decoded = [decode_osc_packet(p)[0] for p in sent_packets]
    assert ("/input/Vertical", ",f", (1.0,)) in decoded
    assert ("/input/Horizontal", ",f", (-0.5,)) in decoded

    # Update within < 33ms is throttled
    count_before = len(sent_packets)
    ctrl.update_axes(vertical=0.8, horizontal=-0.4, now_s=1.02)
    assert len(sent_packets) == count_before

    # Update after >= 34ms transmits again
    ctrl.update_axes(vertical=0.75, horizontal=-0.25, now_s=1.05)
    assert len(sent_packets) == count_before + 2

    # Jump and Run toggle send int32 messages
    ctrl.update_axes(jump=1, toggle_run=True, now_s=1.06)
    last_two = [decode_osc_packet(p)[0] for p in sent_packets[-2:]]
    assert ("/input/Jump", ",i", (1,)) in last_two
    assert ("/input/Run", ",i", (1,)) in last_two
    assert ctrl.run_enabled is True

    # Timeout failsafe (>500ms without heartbeat while moving) zeros all movement axes + jump
    assert ctrl.check_failsafe(now_s=1.40) is False
    assert ctrl.check_failsafe(now_s=1.60) is True
    assert not ctrl.is_moving
    assert ctrl.last_failsafe_reason == "timeout"
    zero_msgs = [decode_osc_packet(p)[0] for p in sent_packets[-4:]]
    assert ("/input/Vertical", ",f", (0.0,)) in zero_msgs
    assert ("/input/Horizontal", ",f", (0.0,)) in zero_msgs
    assert ("/input/LookHorizontal", ",f", (0.0,)) in zero_msgs
    assert ("/input/Jump", ",i", (0,)) in zero_msgs

    # Disconnect failsafe zeros active movement
    ctrl.update_axes(look_horizontal=-1.0, now_s=2.0)
    assert ctrl.is_moving
    sent_packets.clear()
    zero_cnt = ctrl.on_client_disconnect(now_s=2.05)
    assert zero_cnt == 4
    assert not ctrl.is_moving
    assert ctrl.last_failsafe_reason == "disconnect"
    ctrl.close()


def test_web_remote_http_and_websocket_integration() -> None:
    sent_packets: list[bytes] = []
    loco = LocomotionOSCController(
        dry_run=True,
        failsafe_timeout_s=0.50,
        send_fn=lambda data: sent_packets.append(data) or True,
    )
    server = WebRemoteServer(host="127.0.0.1", port=0, locomotion=loco)
    server.start()
    try:
        base = f"http://127.0.0.1:{server.actual_port}"
        server.update_telemetry({"hz": 61.2, "cam_a_roi_pct": 98.5, "cam_b_roi_pct": 97.0, "profile": "6pt"})

        with urllib.request.urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "touch-action: none" in html
            assert "T-Pose Align" in html

        with urllib.request.urlopen(f"{base}/manifest.webmanifest") as resp:
            manifest = json.loads(resp.read().decode("utf-8"))
            assert manifest["display"] == "standalone"

        with urllib.request.urlopen(f"{base}/api/status") as resp:
            status = json.loads(resp.read().decode("utf-8"))
            assert status["hz"] == 61.2
            assert status["profile"] == "6pt"

        # POST /api/command enqueues command
        req = urllib.request.Request(
            f"{base}/api/command",
            data=json.dumps({"action": "set_smoothing", "value": "low"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
        cmds = server.poll_commands()
        assert len(cmds) == 1
        assert cmds[0].action == "set_smoothing"
        assert cmds[0].value == "low"

        # Raw WebSocket handshake + telemetry + locomotion + disconnect zeroing
        ws_key = base64.b64encode(b"0123456789abcdef").decode("ascii")
        expected_accept = base64.b64encode(
            hashlib.sha1((ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")

        sock = socket.create_connection(("127.0.0.1", server.actual_port), timeout=2.0)
        handshake = (
            f"GET /ws HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{server.actual_port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {ws_key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        sock.sendall(handshake.encode("ascii"))
        raw_hdr = b""
        while b"\r\n\r\n" not in raw_hdr:
            raw_hdr += sock.recv(1024)
        hdr_text = raw_hdr.decode("ascii")
        assert "101 Switching Protocols" in hdr_text
        assert expected_accept in hdr_text

        # Initial telemetry push arrives immediately
        telem_msg = json.loads(_ws_recv_text(sock))
        assert telem_msg["type"] == "telemetry"
        assert telem_msg["data"]["hz"] == 61.2

        # Send locomotion + command via WebSocket
        _ws_send_masked_text(sock, json.dumps({"type": "locomotion", "vertical": 0.9, "horizontal": 0.0}))
        _ws_send_masked_text(sock, json.dumps({"type": "command", "action": "tpose"}))
        time.sleep(0.08)

        assert loco.is_moving
        ws_cmds = server.poll_commands()
        assert any(c.action == "tpose" for c in ws_cmds)

        # Abruptly close WebSocket -> server must immediately zero movement axes
        sent_packets.clear()
        sock.close()
        deadline = time.perf_counter() + 1.5
        while loco.is_moving and time.perf_counter() < deadline:
            time.sleep(0.02)
        assert not loco.is_moving
        assert any(decode_osc_packet(p)[0] == ("/input/Vertical", ",f", (0.0,)) for p in sent_packets)
    finally:
        server.stop()
