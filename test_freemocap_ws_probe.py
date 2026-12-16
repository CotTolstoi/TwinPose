"""Local self-test for freemocap_ws_probe.py simulating FreeMoCap WS protocol."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import struct
import sys
import tempfile
import time
import websockets
from websockets.exceptions import ConnectionClosed


def build_mock_image_payload(frame_number: int) -> bytes:
    """Build a synthetic FreeMoCap/skellycam binary image payload (header=0)."""
    jpeg_stub = b"\xff\xd8\xff\xe0MOCKJPEG\xff\xd9"
    header = struct.pack("<B7xqi4x", 0, frame_number, 1)
    cam_id = b"cam0".ljust(16, b"\x00")
    frame_meta = struct.pack(
        "<B7xq16s5i4x",
        1,
        frame_number,
        cam_id,
        0,
        640,
        480,
        3,
        len(jpeg_stub),
    )
    footer = struct.pack("<B7xqi4x", 2, frame_number, 1)
    return header + frame_meta + jpeg_stub + footer


def build_mock_keypoints_payload(frame_number: int) -> bytes:
    """Build a synthetic FreeMoCap binary keypoints payload (header=3)."""
    point_names = ["nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip"]
    names_blob = b"\x00".join(p.encode("utf-8") for p in point_names) + b"\x00"
    names_prefix = struct.pack("<I", len(names_blob)) + names_blob
    pad_len = (-len(names_prefix)) % 4
    names_section = names_prefix + (b"\x00" * pad_len)

    floats: list[float] = []
    for idx in range(len(point_names)):
        floats.extend([0.1 * idx + frame_number * 0.001, 0.5 + 0.05 * idx, 1.2, 0.99])
    array_bytes = struct.pack(f"<{len(floats)}f", *floats)
    block_data = names_section + array_bytes

    header = struct.pack("<B7xqI4x", 3, frame_number, 1)
    block_header = struct.pack(
        "<4B16s32s2I",
        4,  # KEYPOINTS_BLOCK_HEADER
        0,  # KEYPOINTS_3D
        0,  # FLOAT32
        3,  # dims
        b"".ljust(16, b"\x00"),
        b"rtmpose_wholebody".ljust(32, b"\x00"),
        len(point_names),
        len(block_data),
    )
    footer = struct.pack("<B7xqI4x", 5, frame_number, 1)
    return header + block_header + block_data + footer


async def mock_freemocap_handler(websocket: websockets.ServerConnection) -> None:
    """Emit initial handshake JSON, then ACK-gated live frames at ~30 Hz."""
    await websocket.send(
        json.dumps(
            {
                "message_type": "tracker_schemas",
                "schemas": {
                    "rtmpose_wholebody": {
                        "name": "rtmpose_wholebody",
                        "tracked_points": [
                            "nose",
                            "left_shoulder",
                            "right_shoulder",
                            "left_hip",
                            "right_hip",
                        ],
                        "connections": [["left_shoulder", "right_shoulder"]],
                    }
                },
            }
        )
    )
    await websocket.send(
        json.dumps(
            {
                "message_type": "app_state",
                "server_pid": 12345,
                "state": {"camera_groups": {}, "realtime_pipelines": []},
            }
        )
    )
    await websocket.send(
        json.dumps(
            {
                "message_type": "log_record",
                "levelname": "INFO",
                "message": "Mock relay started",
            }
        )
    )

    last_acked = -1
    ack_event = asyncio.Event()

    async def recv_acks() -> None:
        nonlocal last_acked
        try:
            async for msg in websocket:
                if isinstance(msg, str) and msg.startswith("{"):
                    data = json.loads(msg)
                    if "frameNumber" in data:
                        last_acked = int(data["frameNumber"])
                        ack_event.set()
        except ConnectionClosed:
            return

    recv_task = asyncio.create_task(recv_acks())
    frame_idx = 0
    try:
        while True:
            if frame_idx > 0:
                while last_acked < frame_idx - 1:
                    ack_event.clear()
                    await asyncio.wait_for(ack_event.wait(), timeout=2.0)

            await websocket.send(
                json.dumps(
                    {
                        "message_type": "frontend_payload",
                        "frame_number": frame_idx,
                        "timestamp": round(time.time(), 6),
                    }
                )
            )
            await websocket.send(build_mock_image_payload(frame_idx))
            await websocket.send(build_mock_keypoints_payload(frame_idx))
            frame_idx += 1
            await asyncio.sleep(0.03)
    except (ConnectionClosed, TimeoutError):
        return
    finally:
        recv_task.cancel()
        try:
            await recv_task
        except asyncio.CancelledError:
            pass


async def run_self_test() -> None:
    """Start ACK-gated mock server, run probe for 2s, and verify outputs."""
    probe_script = Path(__file__).resolve().parent / "freemocap_ws_probe.py"
    if not probe_script.is_file():
        raise AssertionError(f"Probe script not found: {probe_script}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_dir = Path(tmp_dir) / "probe_out"
        async with websockets.serve(mock_freemocap_handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            ws_uri = f"ws://127.0.0.1:{port}/websocket/connect"

            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                str(probe_script),
                "--url",
                ws_uri,
                "--duration",
                "2",
                "--out-dir",
                str(out_dir),
                "--max-sample-bytes",
                "400",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(), timeout=20.0
            )
            stdout_text = stdout_bytes.decode("utf-8", errors="replace")
            stderr_text = stderr_bytes.decode("utf-8", errors="replace")

            assert proc.returncode == 0, (
                f"Probe exited with {proc.returncode}\n"
                f"STDOUT:\n{stdout_text}\nSTDERR:\n{stderr_text}"
            )

        summary_path = out_dir / "summary.json"
        assert summary_path.is_file(), "summary.json was not created"

        for expected_file in (
            "sample_msg_tracker_schemas.json",
            "sample_msg_app_state.json",
            "sample_msg_log_record.json",
            "sample_msg_frontend_payload.json",
            "sample_bin_0.bin",
            "sample_bin_1.bin",
            "sample_bin_2.bin",
        ):
            assert (out_dir / expected_file).is_file(), f"Missing {expected_file}"

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary["connected_url"] == ws_uri
        assert summary["ack_enabled"] is True
        assert summary["acks_sent"] >= 10, f"Too few ACKs sent: {summary['acks_sent']}"
        assert summary["message_type"] == "mixed"

        handshake = summary["handshake_metadata"]
        assert handshake["total_messages"] == 3, f"Unexpected handshake count: {handshake}"

        live = summary["live_frames"]
        assert live["total_messages"] >= 30, f"Too few live messages: {live['total_messages']}"
        assert live["effective_hz"] > 0.0

        delta = live["inter_frame_delta_ms"]
        for key in ("min", "p50", "p95", "p99", "max", "stalls_gt_100ms"):
            assert delta[key] is not None, f"Missing delta metric: {key}"
        assert 0.0 <= delta["min"] <= delta["p50"] <= delta["p95"] <= delta["p99"] <= delta["max"]

        streams = summary["live_by_stream"]
        assert streams["binary_image"]["total_messages"] >= 10
        assert streams["binary_keypoints"]["total_messages"] >= 10
        assert streams["frontend_payload"]["total_messages"] >= 10

        bin_samples = summary["binary_samples"]
        formats = [entry["decoded"]["format"] for entry in bin_samples]
        assert "image_payload" in formats
        assert "keypoints_payload" in formats

        kp_decoded = next(
            entry["decoded"]
            for entry in bin_samples
            if entry["decoded"]["format"] == "keypoints_payload"
        )
        assert kp_decoded["footer_valid"] is True
        assert len(kp_decoded["blocks"]) == 1
        blk = kp_decoded["blocks"][0]
        assert blk["block_kind"] == "KEYPOINTS_3D"
        assert blk["tracker_id"] == "rtmpose_wholebody"
        assert blk["dims"] == 3
        assert blk["num_points"] == 5
        assert blk["valid_points"] == 5

        print(
            f"PASS: acks={summary['acks_sent']}, live={live['total_messages']} msgs "
            f"@ {live['effective_hz']} Hz, keypoints={streams['binary_keypoints']['effective_hz']} Hz, "
            f"p50={delta['p50']} ms."
        )


if __name__ == "__main__":
    asyncio.run(run_self_test())
