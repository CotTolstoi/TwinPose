"""Zero-dependency OSC 1.0 UDP #bundle encoder/decoder and safe /input/* pulser."""

from __future__ import annotations

import math
import socket
import struct
import time
from typing import Iterable

from .rig import TrackerPose

OSC_BUNDLE_HEADER = b"#bundle\x00"
OSC_IMMEDIATE_TIMETAG = 1


def _pad4(data: bytes) -> bytes:
    rem = len(data) % 4
    if rem == 0:
        return data
    return data + (b"\x00" * (4 - rem))


def encode_osc_string(text: str) -> bytes:
    """Encode an ASCII/UTF-8 string null-terminated and padded to 4-byte boundary."""
    raw = text.encode("utf-8") + b"\x00"
    return _pad4(raw)


def encode_osc_message_fff(address: str, x: float, y: float, z: float) -> bytes:
    """Encode a 3-float32 OSC 1.0 message."""
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError(f"Non-finite OSC float payload for {address}: ({x}, {y}, {z})")
    return (
        encode_osc_string(address)
        + encode_osc_string(",fff")
        + struct.pack(">fff", float(x), float(y), float(z))
    )


def encode_osc_message_f(address: str, value: float) -> bytes:
    """Encode a 1-float32 OSC 1.0 message."""
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite OSC float payload for {address}: {value!r}")
    return encode_osc_string(address) + encode_osc_string(",f") + struct.pack(">f", val)


def encode_osc_message_i(address: str, value: int) -> bytes:
    """Encode a 1-int32 OSC 1.0 message."""
    return encode_osc_string(address) + encode_osc_string(",i") + struct.pack(">i", int(value))


def encode_osc_message_bool(address: str, value: bool) -> bytes:
    """Encode a 1-bool OSC 1.0 message using T/F type tag (zero argument bytes)."""
    tag = ",T" if bool(value) else ",F"
    return encode_osc_string(address) + encode_osc_string(tag)


def encode_osc_chatbox(text: str, send_immediately: bool = True, notify: bool = False) -> bytes:
    """Encode VRChat /chatbox/input OSC 1.0 message (,sTT / ,sTF / ,sFT / ,sFF)."""
    t_imm = "T" if send_immediately else "F"
    t_not = "T" if notify else "F"
    return (
        encode_osc_string("/chatbox/input")
        + encode_osc_string(f",s{t_imm}{t_not}")
        + encode_osc_string(str(text))
    )


def encode_osc_bundle(messages: Iterable[bytes], timetag: int = OSC_IMMEDIATE_TIMETAG) -> bytes:
    """Wrap one or more encoded OSC messages inside an atomic #bundle packet."""
    parts = [OSC_BUNDLE_HEADER, struct.pack(">Q", int(timetag))]
    for msg in messages:
        parts.append(struct.pack(">i", len(msg)))
        parts.append(msg)
    return b"".join(parts)


def _read_osc_string(buf: bytes, offset: int) -> tuple[str, int]:
    nul = buf.find(b"\x00", offset)
    if nul < 0:
        raise ValueError("Malformed OSC string: missing null terminator")
    s = buf[offset:nul].decode("utf-8")
    end = nul + 1
    rem = end % 4
    if rem != 0:
        end += 4 - rem
    return s, end


def decode_osc_message(buf: bytes) -> tuple[str, str, tuple[float | int | bool | str, ...]]:
    """Decode a single OSC 1.0 message (supports float32, int32, string, and T/F bools)."""
    addr, idx = _read_osc_string(buf, 0)
    tags, idx = _read_osc_string(buf, idx)
    if not tags.startswith(","):
        raise ValueError(f"Invalid OSC type tag string: {tags!r}")
    vals: list[float | int | bool | str] = []
    for ch in tags[1:]:
        if ch == "f":
            (v,) = struct.unpack(">f", buf[idx : idx + 4])
            idx += 4
            vals.append(v)
        elif ch == "i":
            (iv,) = struct.unpack(">i", buf[idx : idx + 4])
            idx += 4
            vals.append(iv)
        elif ch == "s":
            sv, idx = _read_osc_string(buf, idx)
            vals.append(sv)
        elif ch == "T":
            vals.append(True)
        elif ch == "F":
            vals.append(False)
        else:
            raise ValueError(f"Unsupported OSC type tag {ch!r}")
    return addr, tags, tuple(vals)


def decode_osc_packet(packet: bytes) -> list[tuple[str, str, tuple[float | int | bool | str, ...]]]:
    """Decode an OSC 1.0 #bundle or single message into [(address, tags, values), ...]."""
    if packet.startswith(OSC_BUNDLE_HEADER):
        idx = len(OSC_BUNDLE_HEADER) + 8  # header + 64-bit timetag
        out: list[tuple[str, str, tuple[float | int | bool | str, ...]]] = []
        while idx < len(packet):
            (elem_len,) = struct.unpack(">i", packet[idx : idx + 4])
            idx += 4
            elem = packet[idx : idx + elem_len]
            idx += elem_len
            if elem.startswith(OSC_BUNDLE_HEADER):
                out.extend(decode_osc_packet(elem))
            else:
                out.append(decode_osc_message(elem))
        return out
    return [decode_osc_message(packet)]


class OscInputPulser:
    """Safe non-blocking 1 -> duration_ms -> 0 scheduler for VRChat /input/* toggles."""

    def __init__(self, sender: VRChatOSCSender) -> None:
        self.sender = sender
        self._active_releases: dict[str, float] = {}

    def trigger_input_pulse(
        self,
        address: str,
        duration_ms: float = 80.0,
        now_s: float | None = None,
    ) -> bool:
        """Send int32 1 immediately and schedule automatic 0 release after duration_ms."""
        if not address.startswith("/"):
            raise ValueError(f"OSC input address must start with '/': {address!r}")
        t_now = time.perf_counter() if now_s is None else float(now_s)
        ok = self.sender.send_input_int(address, 1)
        if ok:
            self._active_releases[address] = t_now + max(1.0, float(duration_ms)) * 0.001
        return ok

    def poll(self, now_s: float | None = None) -> list[str]:
        """Release any /input/* addresses whose hold duration has elapsed."""
        if not self._active_releases:
            return []
        t_now = time.perf_counter() if now_s is None else float(now_s)
        due = [addr for addr, due_ts in self._active_releases.items() if t_now >= due_ts]
        released: list[str] = []
        for addr in due:
            self.sender.send_input_int(addr, 0)
            self._active_releases.pop(addr, None)
            released.append(addr)
        return released

    def flush_releases(self) -> list[str]:
        """Immediately send 0 for every active un-released /input/* address."""
        if not self._active_releases:
            return []
        released: list[str] = []
        for addr in list(self._active_releases):
            self.sender.send_input_int(addr, 0)
            self._active_releases.pop(addr, None)
            released.append(addr)
        return released

    def close(self) -> None:
        self.flush_releases()


class VRChatOSCSender:
    """Non-blocking UDP OSC 1.0 sender for VRChat /input/*, /avatar/parameters/*, /chatbox/input, and optional /tracking/trackers/*."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9000,
        dry_run: bool = False,
        enable_trackers: bool = True,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.dry_run = bool(dry_run)
        self.enable_trackers = bool(enable_trackers)
        self._sock: socket.socket | None = None
        if not self.dry_run:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        self.packets_sent = 0
        self.messages_sent = 0
        self.packets_dropped = 0
        self.last_packet_bytes: bytes = b""
        self.input_pulser = OscInputPulser(self)

    def close(self) -> None:
        # Flush active /input/* pulses before closing the socket so inputs never stick.
        self.input_pulser.flush_releases()
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def _transmit(self, payload: bytes, msg_count: int) -> bool:
        self.last_packet_bytes = payload
        if self.dry_run or self._sock is None:
            self.packets_sent += 1
            self.messages_sent += msg_count
            return True
        try:
            self._sock.sendto(payload, (self.host, self.port))
            self.packets_sent += 1
            self.messages_sent += msg_count
            return True
        except OSError:
            self.packets_dropped += 1
            return False

    def send_input_int(self, address: str, value: int) -> bool:
        """Transmit a single OSC int32 message (e.g., /input/Voice 1 or 0)."""
        msg = encode_osc_message_i(address, int(value))
        return self._transmit(msg, 1)

    def send_avatar_param(self, address_or_name: str, value: bool | int | float) -> bool:
        """Transmit a VRChat /avatar/parameters/* bool, int32, or float32 message."""
        addr = str(address_or_name)
        if not addr.startswith("/"):
            addr = f"/avatar/parameters/{addr}"
        if isinstance(value, bool):
            msg = encode_osc_message_bool(addr, value)
        elif isinstance(value, int):
            msg = encode_osc_message_i(addr, value)
        elif isinstance(value, float):
            msg = encode_osc_message_f(addr, value)
        else:
            raise TypeError(f"Unsupported OSC avatar parameter type: {type(value).__name__}")
        return self._transmit(msg, 1)

    def send_chatbox_input(
        self,
        text: str,
        send_immediately: bool = True,
        notify: bool = False,
    ) -> bool:
        """Transmit a VRChat /chatbox/input message."""
        msg = encode_osc_chatbox(text, send_immediately=send_immediately, notify=notify)
        return self._transmit(msg, 1)

    def trigger_input_pulse(
        self,
        address: str,
        duration_ms: float = 80.0,
        now_s: float | None = None,
    ) -> bool:
        """Schedule a safe 1 -> duration_ms -> 0 pulse on a VRChat /input/* address."""
        return self.input_pulser.trigger_input_pulse(address, duration_ms=duration_ms, now_s=now_s)

    def poll_input_pulses(self, now_s: float | None = None) -> list[str]:
        """Poll scheduled /input/* releases and emit 0 when due."""
        return self.input_pulser.poll(now_s=now_s)

    def flush_input_releases(self) -> list[str]:
        """Immediately emit 0 for all active /input/* addresses."""
        return self.input_pulser.flush_releases()

    def send_trackers(
        self,
        poses: dict[str, TrackerPose],
        tracker_ids: Iterable[str],
        include_head: bool = False,
    ) -> bool:
        """Build and transmit one atomic #bundle for all active finite tracker poses."""
        if not self.enable_trackers:
            return False
        msgs: list[bytes] = []
        ids_to_send = list(tracker_ids)
        if include_head and "head" in poses and "head" not in ids_to_send:
            ids_to_send.append("head")

        for tid in ids_to_send:
            tp = poses.get(tid)
            if tp is None or not tp.valid:
                continue
            pos = tp.position_m
            rot = tp.rotation_deg
            if not (
                math.isfinite(pos[0])
                and math.isfinite(pos[1])
                and math.isfinite(pos[2])
                and math.isfinite(rot[0])
                and math.isfinite(rot[1])
                and math.isfinite(rot[2])
            ):
                self.packets_dropped += 1
                continue
            msgs.append(encode_osc_message_fff(f"/tracking/trackers/{tid}/position", pos[0], pos[1], pos[2]))
            msgs.append(encode_osc_message_fff(f"/tracking/trackers/{tid}/rotation", rot[0], rot[1], rot[2]))

        if not msgs:
            return False

        bundle = encode_osc_bundle(msgs)
        return self._transmit(bundle, len(msgs))

    def send_head_pulse(self, head_pose: TrackerPose | None) -> bool:
        """Transmit a single VRChat /tracking/trackers/head alignment pulse."""
        if not self.enable_trackers:
            return False
        if head_pose is None or not head_pose.valid:
            return False
        pos = head_pose.position_m
        rot = head_pose.rotation_deg
        if not (
            math.isfinite(pos[0])
            and math.isfinite(pos[1])
            and math.isfinite(pos[2])
            and math.isfinite(rot[0])
            and math.isfinite(rot[1])
            and math.isfinite(rot[2])
        ):
            return False
        msgs = [
            encode_osc_message_fff("/tracking/trackers/head/position", pos[0], pos[1], pos[2]),
            encode_osc_message_fff("/tracking/trackers/head/rotation", rot[0], rot[1], rot[2]),
        ]
        bundle = encode_osc_bundle(msgs)
        return self._transmit(bundle, len(msgs))
