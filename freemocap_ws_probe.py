"""Standalone diagnostic probe for a live FreeMoCap WebSocket stream."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import statistics
import struct
import sys
import time
from typing import Any

try:
    import websockets
    from websockets.exceptions import ConnectionClosed
except ImportError:
    print(
        "ERROR: Missing required dependency 'websockets'.\n"
        "Install it with:\n"
        "    pip install websockets",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    import msgpack  # type: ignore[import-not-found]
except ImportError:
    msgpack = None


DEFAULT_URLS: tuple[str, ...] = (
    "ws://127.0.0.1:53117/websocket/connect",
    "ws://127.0.0.1:53117/freemocap/websocket/connect",
)
MAX_BINARY_SAMPLES = 3
HANDSHAKE_JSON_TYPES = frozenset(
    {
        "tracker_schemas",
        "app_state",
        "log_record",
        "framerate_update",
        "posthoc_progress",
        "sync_progress",
    }
)
LIVE_JSON_TYPES = frozenset({"frontend_payload"})

IMAGE_PAYLOAD_HEADER_SIZE = 24
IMAGE_FRAME_METADATA_SIZE = 56
IMAGE_PAYLOAD_FOOTER_SIZE = 24

KEYPOINTS_PAYLOAD_HEADER_SIZE = 24
KEYPOINTS_BLOCK_HEADER_SIZE = 60
KEYPOINTS_PAYLOAD_FOOTER_SIZE = 24

BINARY_MSG_IMAGE_HEADER = 0
BINARY_MSG_IMAGE_FRAME = 1
BINARY_MSG_IMAGE_FOOTER = 2
BINARY_MSG_KEYPOINTS_HEADER = 3
BINARY_MSG_KEYPOINTS_BLOCK = 4
BINARY_MSG_KEYPOINTS_FOOTER = 5

KEYPOINTS_BLOCK_KINDS = {
    0: "KEYPOINTS_3D",
    1: "SKELETON_3D",
    2: "SKELETON_OVERLAY_2D",
    3: "CHARUCO_OVERLAY_2D",
}
KEYPOINTS_DTYPES = {
    0: ("FLOAT32", "f", 4),
    1: ("FLOAT64", "d", 8),
}


@dataclass
class StreamSeries:
    """Timestamps and payload sizes for a single logical message category."""

    timestamps: list[float] = field(default_factory=list)
    payload_sizes: list[int] = field(default_factory=list)

    def record(self, ts: float, size: int) -> None:
        """Append a message timestamp and byte size."""
        self.timestamps.append(ts)
        self.payload_sizes.append(size)


@dataclass
class CaptureState:
    """Mutable state populated during WebSocket capture."""

    ack_enabled: bool = True
    connected_url: str | None = None
    start_time: float | None = None
    end_time: float | None = None
    all_series: StreamSeries = field(default_factory=StreamSeries)
    handshake_series: StreamSeries = field(default_factory=StreamSeries)
    live_series: StreamSeries = field(default_factory=StreamSeries)
    stream_series: dict[str, StreamSeries] = field(
        default_factory=lambda: {
            "binary_image": StreamSeries(),
            "binary_keypoints": StreamSeries(),
            "frontend_payload": StreamSeries(),
        }
    )
    text_count: int = 0
    binary_count: int = 0
    json_type_counts: dict[str, int] = field(default_factory=dict)
    binary_kind_counts: dict[str, int] = field(default_factory=dict)
    json_samples_by_type: dict[str, str] = field(default_factory=dict)
    non_json_text_sample: str | None = None
    binary_samples: list[bytes] = field(default_factory=list)
    first_keypoints_sample: bytes | None = None
    acks_sent: int = 0
    last_acked_frame: int = -1
    closed_early: bool = False
    close_reason: str | None = None
    interrupted: bool = False
    connection_errors: list[dict[str, str]] = field(default_factory=list)


def positive_float(value: str) -> float:
    """Parse a positive float CLI argument."""
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a finite number > 0")
    return parsed


def non_negative_int(value: str) -> int:
    """Parse a non-negative integer CLI argument."""
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be an integer >= 0")
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Connect to a live FreeMoCap WebSocket stream, send frame "
            "acknowledgments when enabled, measure throughput and jitter, "
            "and save sanitized schema samples."
        )
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help=(
            "Explicit WebSocket URI. If omitted, probes default FreeMoCap "
            "endpoints in order."
        ),
    )
    parser.add_argument(
        "--duration",
        type=positive_float,
        default=30.0,
        help="Capture duration in seconds (default: 30).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./freemocap_probe_out"),
        help="Directory to save outputs (default: ./freemocap_probe_out).",
    )
    parser.add_argument(
        "--max-sample-bytes",
        type=non_negative_int,
        default=1500,
        help="Truncation limit in bytes for console preview only (default: 1500).",
    )
    parser.add_argument(
        "--ack-frames",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Send frameAcknowledgment messages for incoming frames so "
            "FreeMoCap's relay continues streaming (default: enabled)."
        ),
    )
    return parser


def percentile_linear(sorted_values: list[float], pct: float) -> float:
    """Compute percentile (0..100) using linear interpolation on sorted data."""
    if not sorted_values:
        raise ValueError("sorted_values must not be empty")
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * weight


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _finite_numeric_range(values: list[Any]) -> list[float] | None:
    """Extract [min, max] for a 1D or 2D list of numbers, or None if not numeric."""
    nums: list[float] = []
    for item in values:
        if _is_number(item):
            if math.isfinite(item):
                nums.append(float(item))
        elif isinstance(item, list):
            for sub in item:
                if _is_number(sub):
                    if math.isfinite(sub):
                        nums.append(float(sub))
                else:
                    return None
        else:
            return None
    if not nums:
        return None
    return [round(min(nums), 6), round(max(nums), 6)]


def summarize_value(val: Any, depth: int = 0, max_depth: int = 8) -> dict[str, Any]:
    """Build a compact recursive structural summary without dumping large arrays."""
    if val is None:
        return {"type": "null"}
    if isinstance(val, bool):
        return {"type": "bool"}
    if isinstance(val, int):
        return {"type": "int", "value_range": [val, val]}
    if isinstance(val, float):
        if math.isfinite(val):
            return {"type": "float", "value_range": [round(val, 6), round(val, 6)]}
        return {"type": "float", "non_finite": str(val)}
    if isinstance(val, str):
        preview = val[:64] + ("..." if len(val) > 64 else "")
        return {"type": "str", "length": len(val), "preview": preview}
    if isinstance(val, bytes):
        return {"type": "bytes", "length": len(val), "hex_prefix": val[:16].hex()}

    if depth >= max_depth:
        return {"type": type(val).__name__, "truncated": True}

    if isinstance(val, dict):
        all_keys = [str(k) for k in val.keys()]
        shown_keys = all_keys[:50]
        fields = {
            str(k): summarize_value(v, depth + 1, max_depth)
            for k, v in list(val.items())[:50]
        }
        summary: dict[str, Any] = {
            "type": "dict",
            "key_count": len(val),
            "keys": shown_keys,
            "fields": fields,
        }
        if len(all_keys) > 50:
            summary["keys_truncated"] = True
        return summary

    if isinstance(val, list):
        elem_types = sorted(
            {"bool" if isinstance(x, bool) else type(x).__name__ for x in val[:200]}
        )
        list_summary: dict[str, Any] = {
            "type": "list",
            "length": len(val),
            "element_types": elem_types,
        }
        if val:
            numeric_range = _finite_numeric_range(val)
            if numeric_range is not None:
                list_summary["numeric_range"] = numeric_range
                if isinstance(val[0], list):
                    inner_lens = sorted({len(x) for x in val if isinstance(x, list)})
                    list_summary["nested_list_lengths"] = inner_lens[:10]
            else:
                list_summary["item_schema"] = summarize_value(
                    val[0], depth + 1, max_depth
                )
        return list_summary

    return {"type": type(val).__name__}


def inspect_json_sample(sample: str) -> dict[str, Any]:
    """Inspect the structural schema of a JSON text frame."""
    raw_bytes = sample.encode("utf-8", errors="replace")
    parsed = json.loads(sample)
    top_keys = [str(k) for k in parsed.keys()] if isinstance(parsed, dict) else []
    return {
        "format": "json",
        "byte_length": len(raw_bytes),
        "top_level_type": "bool" if isinstance(parsed, bool) else type(parsed).__name__,
        "top_level_keys": top_keys,
        "structure": summarize_value(parsed),
    }


def _decode_c_str(raw: bytes) -> str:
    """Decode a null-terminated ASCII/UTF-8 fixed-width byte field."""
    end = raw.find(b"\x00")
    if end != -1:
        raw = raw[:end]
    return raw.decode("utf-8", errors="replace")


def decode_binary_image_payload(raw: bytes) -> dict[str, Any]:
    """Decode FreeMoCap/skellycam binary image payload headers without JPEG data."""
    if len(raw) < IMAGE_PAYLOAD_HEADER_SIZE + IMAGE_PAYLOAD_FOOTER_SIZE:
        return {"format": "image_payload", "decode_error": "buffer too small"}

    msg_type = raw[0]
    if msg_type != BINARY_MSG_IMAGE_HEADER:
        return {"format": "image_payload", "decode_error": f"unexpected header={msg_type}"}

    frame_number = struct.unpack_from("<q", raw, 8)[0]
    num_cameras = struct.unpack_from("<i", raw, 16)[0]
    cameras: list[dict[str, Any]] = []
    cursor = IMAGE_PAYLOAD_HEADER_SIZE
    decode_warning: str | None = None

    for idx in range(max(num_cameras, 0)):
        if cursor + IMAGE_FRAME_METADATA_SIZE > len(raw):
            decode_warning = f"truncated frame header at camera {idx}"
            break
        block_type = raw[cursor]
        if block_type != BINARY_MSG_IMAGE_FRAME:
            decode_warning = f"unexpected frame header type={block_type}"
            break
        cam_frame = struct.unpack_from("<q", raw, cursor + 8)[0]
        cam_id = _decode_c_str(raw[cursor + 16 : cursor + 32])
        cam_idx, width, height, channels, jpeg_len = struct.unpack_from(
            "<5i", raw, cursor + 32
        )
        cursor += IMAGE_FRAME_METADATA_SIZE
        if jpeg_len < 0 or cursor + jpeg_len > len(raw):
            decode_warning = f"invalid jpeg length={jpeg_len} for camera {cam_id}"
            break
        cameras.append(
            {
                "camera_id": cam_id,
                "camera_index": cam_idx,
                "frame_number": cam_frame,
                "width": width,
                "height": height,
                "color_channels": channels,
                "jpeg_bytes": jpeg_len,
            }
        )
        cursor += jpeg_len

    footer_valid = False
    if cursor + IMAGE_PAYLOAD_FOOTER_SIZE <= len(raw) and raw[cursor] == BINARY_MSG_IMAGE_FOOTER:
        footer_frame = struct.unpack_from("<q", raw, cursor + 8)[0]
        footer_cams = struct.unpack_from("<i", raw, cursor + 16)[0]
        footer_valid = footer_frame == frame_number and footer_cams == num_cameras

    result: dict[str, Any] = {
        "format": "image_payload",
        "byte_length": len(raw),
        "frame_number": frame_number,
        "number_of_cameras": num_cameras,
        "cameras": cameras,
        "footer_valid": footer_valid,
    }
    if decode_warning:
        result["decode_warning"] = decode_warning
    return result


def decode_binary_keypoints_payload(raw: bytes) -> dict[str, Any]:
    """Decode FreeMoCap binary keypoints/skeleton payload (message_type=3..5)."""
    if len(raw) < KEYPOINTS_PAYLOAD_HEADER_SIZE + KEYPOINTS_PAYLOAD_FOOTER_SIZE:
        return {"format": "keypoints_payload", "decode_error": "buffer too small"}

    msg_type = raw[0]
    if msg_type != BINARY_MSG_KEYPOINTS_HEADER:
        return {"format": "keypoints_payload", "decode_error": f"unexpected header={msg_type}"}

    frame_number = struct.unpack_from("<q", raw, 8)[0]
    num_blocks = struct.unpack_from("<I", raw, 16)[0]
    blocks: list[dict[str, Any]] = []
    cursor = KEYPOINTS_PAYLOAD_HEADER_SIZE
    decode_warning: str | None = None

    for idx in range(num_blocks):
        if cursor + KEYPOINTS_BLOCK_HEADER_SIZE > len(raw):
            decode_warning = f"block {idx} header past end of buffer"
            break
        blk_type, block_kind_code, dtype_code, dims = struct.unpack_from(
            "<4B", raw, cursor
        )
        if blk_type != BINARY_MSG_KEYPOINTS_BLOCK:
            decode_warning = f"block {idx} unexpected header type={blk_type}"
            break
        if dtype_code not in KEYPOINTS_DTYPES:
            decode_warning = f"block {idx} unsupported dtype_code={dtype_code}"
            break
        if dims not in (2, 3):
            decode_warning = f"block {idx} unsupported dims={dims}"
            break

        dtype_name, fmt_char, elem_size = KEYPOINTS_DTYPES[dtype_code]
        camera_id = _decode_c_str(raw[cursor + 4 : cursor + 20])
        tracker_id = _decode_c_str(raw[cursor + 20 : cursor + 52])
        num_points, data_byte_length = struct.unpack_from("<2I", raw, cursor + 52)
        cursor += KEYPOINTS_BLOCK_HEADER_SIZE
        if cursor + data_byte_length > len(raw):
            decode_warning = f"block {idx} data past end of buffer"
            break

        expected_array_bytes = num_points * (dims + 1) * elem_size
        point_names: list[str] | None = None
        array_offset = cursor

        if data_byte_length > expected_array_bytes and data_byte_length >= expected_array_bytes + 4:
            names_len = struct.unpack_from("<I", raw, cursor)[0]
            if names_len > 0 and 4 + names_len + expected_array_bytes <= data_byte_length:
                names_blob = raw[cursor + 4 : cursor + 4 + names_len]
                parsed_names = [
                    part.decode("utf-8", errors="replace")
                    for part in names_blob.split(b"\x00")
                    if part
                ]
                if len(parsed_names) == num_points:
                    point_names = parsed_names
                    unaligned = cursor + 4 + names_len
                    array_offset = (unaligned + elem_size - 1) & ~(elem_size - 1)

        if array_offset + expected_array_bytes > len(raw):
            decode_warning = f"block {idx} float array past end of buffer"
            break

        stride = dims + 1
        values = struct.unpack_from(f"<{num_points * stride}{fmt_char}", raw, array_offset)
        valid_points = 0
        coord_vals: list[float] = []
        vis_vals: list[float] = []
        for p_idx in range(num_points):
            base = p_idx * stride
            coords = values[base : base + dims]
            vis = values[base + dims]
            if all(math.isfinite(c) for c in coords):
                valid_points += 1
                coord_vals.extend(coords)
            if math.isfinite(vis):
                vis_vals.append(vis)

        block_info: dict[str, Any] = {
            "block_kind": KEYPOINTS_BLOCK_KINDS.get(block_kind_code, f"UNKNOWN_{block_kind_code}"),
            "dtype": dtype_name,
            "dims": dims,
            "camera_id": camera_id,
            "tracker_id": tracker_id,
            "num_points": num_points,
            "valid_points": valid_points,
            "data_byte_length": data_byte_length,
            "has_embedded_point_names": point_names is not None,
        }
        if point_names is not None:
            block_info["point_names_preview"] = point_names[:5]
        if coord_vals:
            block_info["coord_range"] = [
                round(min(coord_vals), 6),
                round(max(coord_vals), 6),
            ]
        if vis_vals:
            block_info["visibility_range"] = [
                round(min(vis_vals), 6),
                round(max(vis_vals), 6),
            ]
        blocks.append(block_info)
        cursor = array_offset + expected_array_bytes

    footer_valid = False
    if cursor + KEYPOINTS_PAYLOAD_FOOTER_SIZE <= len(raw) and raw[cursor] == BINARY_MSG_KEYPOINTS_FOOTER:
        footer_frame = struct.unpack_from("<q", raw, cursor + 8)[0]
        footer_blocks = struct.unpack_from("<I", raw, cursor + 16)[0]
        footer_valid = footer_frame == frame_number and footer_blocks == num_blocks

    result: dict[str, Any] = {
        "format": "keypoints_payload",
        "byte_length": len(raw),
        "frame_number": frame_number,
        "num_blocks": num_blocks,
        "blocks": blocks,
        "footer_valid": footer_valid,
    }
    if decode_warning:
        result["decode_warning"] = decode_warning
    return result


def inspect_binary_frame(raw: bytes) -> dict[str, Any]:
    """Decode a FreeMoCap binary frame or summarize unknown binary data."""
    if not raw:
        return {"format": "binary_empty", "byte_length": 0}
    tag = raw[0]
    if tag == BINARY_MSG_IMAGE_HEADER:
        return decode_binary_image_payload(raw)
    if tag == BINARY_MSG_KEYPOINTS_HEADER:
        return decode_binary_keypoints_payload(raw)

    schema: dict[str, Any] = {
        "format": "binary_unknown",
        "byte_length": len(raw),
        "first_byte": tag,
        "first_64_bytes_hex": raw[:64].hex(),
    }
    if msgpack is not None:
        try:
            unpacked = msgpack.unpackb(raw, raw=False, strict_map_key=False)
            schema["msgpack_decoded"] = True
            schema["msgpack_structure"] = summarize_value(unpacked)
        except Exception as exc:  # noqa: BLE001
            schema["msgpack_decoded"] = False
            schema["msgpack_decode_error"] = str(exc)
    return schema


def _classify_binary_frame(raw: bytes) -> tuple[str, int | None]:
    """Classify a binary frame and extract its frame_number if present."""
    if not raw:
        return "binary_unknown", None
    tag = raw[0]
    if tag == BINARY_MSG_IMAGE_HEADER:
        frame_num = struct.unpack_from("<q", raw, 8)[0] if len(raw) >= 16 else None
        return "binary_image", frame_num
    if tag == BINARY_MSG_KEYPOINTS_HEADER:
        frame_num = struct.unpack_from("<q", raw, 8)[0] if len(raw) >= 16 else None
        return "binary_keypoints", frame_num
    return "binary_unknown", None


async def _maybe_send_ack(
    websocket: Any, state: CaptureState, frame_number: int | None
) -> None:
    """Send FreeMoCap's frameAcknowledgment message when a newer frame arrives."""
    if not state.ack_enabled or frame_number is None:
        return
    if frame_number <= state.last_acked_frame:
        return
    ack_payload = json.dumps({"type": "frameAcknowledgment", "frameNumber": frame_number})
    await websocket.send(ack_payload)
    state.last_acked_frame = frame_number
    state.acks_sent += 1


async def capture_stream(
    urls: list[str], duration: float, state: CaptureState
) -> None:
    """Connect to the first reachable WebSocket URL and capture frames."""
    websocket = None
    for url in urls:
        try:
            websocket = await websockets.connect(
                url, open_timeout=5.0, max_size=None
            )
            state.connected_url = url
            break
        except Exception as exc:  # noqa: BLE001
            state.connection_errors.append(
                {"url": url, "error": f"{type(exc).__name__}: {exc}"}
            )

    if websocket is None:
        return

    state.start_time = time.perf_counter()
    deadline = state.start_time + duration
    try:
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            try:
                message = await asyncio.wait_for(websocket.recv(), timeout=remaining)
            except TimeoutError:
                break
            except ConnectionClosed as exc:
                state.closed_early = True
                state.close_reason = str(exc)
                break

            now = time.perf_counter()
            if isinstance(message, str):
                state.text_count += 1
                size = len(message.encode("utf-8"))
                state.all_series.record(now, size)

                if message == "pong":
                    state.json_type_counts["pong"] = state.json_type_counts.get("pong", 0) + 1
                    state.handshake_series.record(now, size)
                    continue

                try:
                    parsed = json.loads(message)
                except json.JSONDecodeError:
                    state.json_type_counts["text_non_json"] = (
                        state.json_type_counts.get("text_non_json", 0) + 1
                    )
                    state.handshake_series.record(now, size)
                    if state.non_json_text_sample is None:
                        state.non_json_text_sample = message
                    continue

                msg_type = (
                    str(parsed.get("message_type"))
                    if isinstance(parsed, dict) and parsed.get("message_type") is not None
                    else "json_no_message_type"
                )
                state.json_type_counts[msg_type] = state.json_type_counts.get(msg_type, 0) + 1
                if msg_type not in state.json_samples_by_type:
                    state.json_samples_by_type[msg_type] = message

                if msg_type in LIVE_JSON_TYPES:
                    state.live_series.record(now, size)
                    state.stream_series["frontend_payload"].record(now, size)
                    frame_num = parsed.get("frame_number") if isinstance(parsed, dict) else None
                    if isinstance(frame_num, int) and not isinstance(frame_num, bool):
                        await _maybe_send_ack(websocket, state, frame_num)
                else:
                    state.handshake_series.record(now, size)
            else:
                state.binary_count += 1
                raw_bytes = bytes(message)
                size = len(raw_bytes)
                state.all_series.record(now, size)
                state.live_series.record(now, size)

                bin_kind, frame_num = _classify_binary_frame(raw_bytes)
                state.binary_kind_counts[bin_kind] = (
                    state.binary_kind_counts.get(bin_kind, 0) + 1
                )
                if bin_kind in state.stream_series:
                    state.stream_series[bin_kind].record(now, size)

                if len(state.binary_samples) < MAX_BINARY_SAMPLES:
                    state.binary_samples.append(raw_bytes)
                elif bin_kind == "binary_keypoints" and state.first_keypoints_sample is None:
                    state.first_keypoints_sample = raw_bytes

                await _maybe_send_ack(websocket, state, frame_num)
    finally:
        state.end_time = time.perf_counter()
        try:
            await websocket.close()
        except Exception:  # noqa: BLE001
            pass


def compute_series_metrics(
    series: StreamSeries, span_start: float | None, span_end: float | None
) -> dict[str, Any]:
    """Compute timing, jitter, and payload stats for a StreamSeries."""
    count = len(series.timestamps)
    if count > 0 and span_start is not None and span_end is not None:
        elapsed = max(span_end - span_start, 1e-9)
        effective_hz = count / elapsed
    else:
        elapsed = 0.0
        effective_hz = 0.0

    deltas_ms = [
        (series.timestamps[i] - series.timestamps[i - 1]) * 1000.0
        for i in range(1, count)
    ]
    sorted_deltas = sorted(deltas_ms)
    if sorted_deltas:
        delta_stats: dict[str, Any] = {
            "count": len(sorted_deltas),
            "min": round(sorted_deltas[0], 3),
            "p50": round(percentile_linear(sorted_deltas, 50.0), 3),
            "p95": round(percentile_linear(sorted_deltas, 95.0), 3),
            "p99": round(percentile_linear(sorted_deltas, 99.0), 3),
            "max": round(sorted_deltas[-1], 3),
            "stalls_gt_100ms": sum(1 for d in deltas_ms if d > 100.0),
        }
    else:
        delta_stats = {
            "count": 0,
            "min": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
            "stalls_gt_100ms": 0,
        }

    if series.payload_sizes:
        payload_stats: dict[str, Any] = {
            "min": min(series.payload_sizes),
            "median": round(float(statistics.median(series.payload_sizes)), 1),
            "max": max(series.payload_sizes),
        }
    else:
        payload_stats = {"min": None, "median": None, "max": None}

    return {
        "total_messages": count,
        "span_sec": round(elapsed, 4),
        "effective_hz": round(effective_hz, 3),
        "inter_frame_delta_ms": delta_stats,
        "payload_bytes": payload_stats,
    }


def compute_metrics(state: CaptureState) -> dict[str, Any]:
    """Compute separated metrics for handshake/metadata vs. live streams."""
    if state.start_time is not None and state.end_time is not None:
        elapsed_sec = max(state.end_time - state.start_time, 1e-9)
    else:
        elapsed_sec = 0.0

    if state.text_count > 0 and state.binary_count > 0:
        message_type = "mixed"
    elif state.text_count > 0:
        message_type = "text"
    elif state.binary_count > 0:
        message_type = "binary"
    else:
        message_type = "none"

    live_start = state.live_series.timestamps[0] if state.live_series.timestamps else None
    all_metrics = compute_series_metrics(state.all_series, state.start_time, state.end_time)
    handshake_metrics = compute_series_metrics(
        state.handshake_series, state.start_time, state.end_time
    )
    live_metrics = compute_series_metrics(state.live_series, live_start, state.end_time)
    live_by_stream = {
        name: compute_series_metrics(
            series,
            series.timestamps[0] if series.timestamps else None,
            state.end_time,
        )
        for name, series in state.stream_series.items()
    }

    return {
        "connected_url": state.connected_url,
        "ack_enabled": state.ack_enabled,
        "acks_sent": state.acks_sent,
        "interrupted": state.interrupted,
        "closed_early": state.closed_early,
        "close_reason": state.close_reason,
        "elapsed_sec": round(elapsed_sec, 4),
        "message_type": message_type,
        "text_messages": state.text_count,
        "binary_messages": state.binary_count,
        "json_message_type_counts": state.json_type_counts,
        "binary_kind_counts": state.binary_kind_counts,
        "all_messages": all_metrics,
        "handshake_metadata": handshake_metrics,
        "live_frames": live_metrics,
        "live_by_stream": live_by_stream,
    }


def _sanitize_filename_part(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return cleaned or "unknown"


def save_outputs(
    out_dir: Path,
    state: CaptureState,
    summary: dict[str, Any],
) -> list[str]:
    """Write per-message_type JSON samples, binary samples, and summary.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_files: list[str] = []

    for msg_type, raw_json in state.json_samples_by_type.items():
        filename = f"sample_msg_{_sanitize_filename_part(msg_type)}.json"
        (out_dir / filename).write_text(raw_json, encoding="utf-8")
        saved_files.append(filename)

    if state.non_json_text_sample is not None:
        filename = "sample_text_non_json.txt"
        (out_dir / filename).write_text(state.non_json_text_sample, encoding="utf-8")
        saved_files.append(filename)

    binary_sample_summaries: list[dict[str, Any]] = []
    for idx, raw_bin in enumerate(state.binary_samples[:MAX_BINARY_SAMPLES]):
        filename = f"sample_bin_{idx}.bin"
        (out_dir / filename).write_bytes(raw_bin)
        saved_files.append(filename)
        binary_sample_summaries.append(
            {
                "filename": filename,
                "decoded": inspect_binary_frame(raw_bin),
            }
        )

    if state.first_keypoints_sample is not None:
        filename = "sample_bin_keypoints_0.bin"
        (out_dir / filename).write_bytes(state.first_keypoints_sample)
        saved_files.append(filename)
        binary_sample_summaries.append(
            {
                "filename": filename,
                "decoded": inspect_binary_frame(state.first_keypoints_sample),
            }
        )

    summary["binary_samples"] = binary_sample_summaries
    summary["saved_files"] = saved_files
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return saved_files


def format_sample_preview(sample: str | bytes | None, max_bytes: int) -> str:
    """Create a truncated preview string of a sample for console output."""
    if sample is None:
        return "<no text frames captured>"
    if max_bytes == 0:
        return "<preview suppressed (--max-sample-bytes 0)>"
    if isinstance(sample, str):
        raw = sample.encode("utf-8", errors="replace")
        if len(raw) <= max_bytes:
            return sample
        truncated = raw[:max_bytes].decode("utf-8", errors="ignore")
        return f"{truncated}\n... [truncated {len(raw) - max_bytes} bytes]"
    if len(sample) <= max_bytes:
        return f"<binary {len(sample)} bytes hex={sample.hex()}>"
    return (
        f"<binary {len(sample)} bytes hex={sample[:max_bytes].hex()} "
        f"... [truncated {len(sample) - max_bytes} bytes]>"
    )


def print_summary(
    summary: dict[str, Any],
    preview_sample: str | bytes | None,
    max_sample_bytes: int,
    out_dir: Path,
) -> None:
    """Print a clean copy-paste-friendly diagnostic summary table."""
    live = summary["live_frames"]
    live_delta = live["inter_frame_delta_ms"]
    live_payload = live["payload_bytes"]
    handshake = summary["handshake_metadata"]
    all_msg = summary["all_messages"]
    streams = summary["live_by_stream"]

    def fmt(val: Any) -> str:
        return "N/A" if val is None else str(val)

    status = (
        "interrupted"
        if summary["interrupted"]
        else ("closed_early" if summary["closed_early"] else "completed")
    )
    print("\n=== FreeMoCap WebSocket Probe Summary ===")
    print(f"Connected URL     : {summary['connected_url']}")
    print(f"Status            : {status}")
    if summary.get("close_reason"):
        print(f"Close reason      : {summary['close_reason']}")
    print(
        f"Frame ACK         : {'enabled' if summary['ack_enabled'] else 'disabled'} "
        f"(acks_sent={summary['acks_sent']})"
    )
    print(f"Elapsed (s)       : {summary['elapsed_sec']}")
    print(
        f"All messages      : {all_msg['total_messages']} "
        f"(text={summary['text_messages']}, binary={summary['binary_messages']})"
    )
    print(
        f"Handshake/meta    : {handshake['total_messages']} msgs "
        f"({summary['json_message_type_counts']})"
    )
    print(
        f"Live frames       : {live['total_messages']} msgs @ {live['effective_hz']} Hz "
        f"({summary['binary_kind_counts']})"
    )
    print(
        "Live per-stream   : "
        f"binary_image={streams['binary_image']['total_messages']} ({streams['binary_image']['effective_hz']} Hz), "
        f"binary_keypoints={streams['binary_keypoints']['total_messages']} ({streams['binary_keypoints']['effective_hz']} Hz), "
        f"frontend_payload={streams['frontend_payload']['total_messages']} ({streams['frontend_payload']['effective_hz']} Hz)"
    )
    print("+------------------------+-----------+")
    print("| Live Frame Metric      | Value     |")
    print("+------------------------+-----------+")
    print(f"| Live delta min (ms)    | {fmt(live_delta['min']):<9} |")
    print(f"| Live delta p50 (ms)    | {fmt(live_delta['p50']):<9} |")
    print(f"| Live delta p95 (ms)    | {fmt(live_delta['p95']):<9} |")
    print(f"| Live delta p99 (ms)    | {fmt(live_delta['p99']):<9} |")
    print(f"| Live delta max (ms)    | {fmt(live_delta['max']):<9} |")
    print(f"| Live stalls > 100 ms   | {fmt(live_delta['stalls_gt_100ms']):<9} |")
    print(f"| Live payload min (B)   | {fmt(live_payload['min']):<9} |")
    print(f"| Live payload med (B)   | {fmt(live_payload['median']):<9} |")
    print(f"| Live payload max (B)   | {fmt(live_payload['max']):<9} |")
    print("+------------------------+-----------+")

    json_schemas = summary.get("json_schemas_by_type") or {}
    print(f"JSON types seen   : {', '.join(json_schemas.keys()) if json_schemas else '<none>'}")
    for msg_type, schema in json_schemas.items():
        top_keys = schema.get("top_level_keys") or []
        print(f"  - {msg_type}: keys={', '.join(top_keys)}")

    for bin_entry in summary.get("binary_samples", []):
        dec = bin_entry["decoded"]
        fmt_name = dec.get("format")
        if fmt_name == "keypoints_payload":
            blk_desc = [
                f"{b['block_kind']}:{b['tracker_id']}(dims={b['dims']},pts={b['valid_points']}/{b['num_points']})"
                for b in dec.get("blocks", [])
            ]
            print(
                f"  - {bin_entry['filename']}: keypoints frame={dec.get('frame_number')} "
                f"blocks=[{', '.join(blk_desc)}]"
            )
        elif fmt_name == "image_payload":
            cams_desc = [
                f"{c['camera_id']}({c['width']}x{c['height']})"
                for c in dec.get("cameras", [])
            ]
            print(
                f"  - {bin_entry['filename']}: image frame={dec.get('frame_number')} "
                f"cameras=[{', '.join(cams_desc)}]"
            )
        else:
            print(
                f"  - {bin_entry['filename']}: {fmt_name} ({dec.get('byte_length')} B)"
            )

    print(f"Output directory  : {out_dir.resolve()}")
    print(
        f"Saved files       : {', '.join(['summary.json'] + summary.get('saved_files', []))}"
    )
    print("\n--- Sample Console Preview ---")
    print(format_sample_preview(preview_sample, max_sample_bytes))


def main(argv: list[str] | None = None) -> int:
    """Entry point for the FreeMoCap WebSocket diagnostic probe."""
    args = build_arg_parser().parse_args(argv)
    urls = [args.url] if args.url else list(DEFAULT_URLS)
    state = CaptureState(ack_enabled=args.ack_frames)

    try:
        asyncio.run(capture_stream(urls, args.duration, state))
    except KeyboardInterrupt:
        state.interrupted = True
        if state.start_time is not None and state.end_time is None:
            state.end_time = time.perf_counter()

    if state.connected_url is None:
        print("ERROR: Failed to connect to any WebSocket endpoint:", file=sys.stderr)
        for err in state.connection_errors:
            print(f"  - {err['url']} -> {err['error']}", file=sys.stderr)
        return 1

    metrics = compute_metrics(state)
    json_schemas_by_type = {
        msg_type: inspect_json_sample(raw_json)
        for msg_type, raw_json in state.json_samples_by_type.items()
    }
    summary: dict[str, Any] = {
        **metrics,
        "json_schemas_by_type": json_schemas_by_type,
        "connection_errors": state.connection_errors,
    }

    save_outputs(args.out_dir, state, summary)
    preview_sample: str | bytes | None = (
        state.json_samples_by_type.get("frontend_payload")
        or next(iter(state.json_samples_by_type.values()), None)
        or (state.binary_samples[0] if state.binary_samples else None)
    )
    print_summary(summary, preview_sample, args.max_sample_bytes, args.out_dir)

    if state.closed_early and metrics["all_messages"]["total_messages"] == 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
