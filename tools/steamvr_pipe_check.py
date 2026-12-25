"""Move three trackers in SteamVR on a slow, known path, without cameras.

Start SteamVR first and close other TwinPose or SlimeVR windows, then compare what SteamVR
shows (Menu > Display VR View) with the text printed here:

    py tools/steamvr_pipe_check.py

Test the command itself without SteamVR, on a separate pipe with an imitation of the driver:

    py tools/steamvr_pipe_check.py --fake-driver

Exit code: 0 the driver answered and stayed connected, 1 it did not, 2 the check could not start.
"""

from __future__ import annotations

import argparse
import math
import msvcrt
import os
import struct
import subprocess
import sys
import threading
import time
from collections import Counter
from ctypes import byref, wintypes
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tracker_stage2.math_unity import euler_zxy_to_rotmat
from tracker_stage2.rig import TRACKER_PROFILES, TrackerPose
from tracker_stage2.steamvr_sender import (
    DEFAULT_STEAMVR_PIPE,
    SLIMEVR_PROTOCOL_VERSION,
    STATUS_DISCONNECTED,
    STATUS_OK,
    TRACKER_SPECS,
    VRBRIDGE_MAX_MESSAGE_SIZE,
    SteamVRSlimeSender,
    _kernel32,
    decode_protobuf_message,
    encode_position,
    encode_tracker_added,
    encode_tracker_status,
    encode_version,
    frame_bridge_message,
    is_named_pipe_available,
)

TRACKER_IDS = TRACKER_PROFILES["3pt"]
SEND_HZ = 30.0
ROLE_HMD = 19

# Unity metres: +X right, +Y up, +Z forward.
REST_POSITIONS = {"1": (0.0, 1.0, 0.0), "2": (-0.15, 0.10, 0.0), "3": (0.15, 0.10, 0.0)}
STEPS = (
    "All still: hips 1 m high, feet 10 cm high, in the centre of the play space, facing forward",
    "HIPS go up 30 cm and back",
    "LEFT foot goes up 40 cm and forward 40 cm, and back",
    "RIGHT foot goes 50 cm to the right and back",
    "All move forward 50 cm and turn 90 degrees to the right, and back",
)


def path_poses(step: int, phase: float) -> dict[str, TrackerPose]:
    """Poses for STEPS[step]; phase runs 0..1, each move is complete at 0.5 and undone at 1."""
    s = 0.5 - 0.5 * math.cos(2.0 * math.pi * phase)
    pos = {tid: np.array(p, dtype=np.float64) for tid, p in REST_POSITIONS.items()}
    euler = np.zeros(3)
    if step == 1:
        pos["1"][1] += 0.3 * s
    elif step == 2:
        pos["2"] += (0.0, 0.4 * s, 0.4 * s)
    elif step == 3:
        pos["3"][0] += 0.5 * s
    elif step == 4:
        euler[1] = 90.0 * s
    R = euler_zxy_to_rotmat(*euler)
    if step == 4:
        pos = {tid: R @ p + (0.0, 0.0, 0.5 * s) for tid, p in pos.items()}
    return {tid: TrackerPose(tid, p, euler.copy(), R, True) for tid, p in pos.items()}


@dataclass(slots=True)
class FakeDevice:
    """What SteamVR would show for one tracker."""

    serial: str
    role: int
    connected: bool = True
    position: tuple[float, float, float] | None = None
    quat: tuple[float, float, float, float] | None = None


class FakeSlimeVRDriver:
    """Imitation of SlimeVR-OpenVR-Driver: the client end of the pipe, with the same limits and answers."""

    RECV_BUFFER_SIZE = 8192

    def __init__(self, pipe_name: str, reconnect_s: float = 1.0, other_devices: int = 1) -> None:
        if pipe_name.lower() == DEFAULT_STEAMVR_PIPE.lower():
            raise ValueError("The fake driver must not use the real SteamVR pipe")
        self.pipe_name = pipe_name
        self.reconnect_s = reconnect_s
        self.other_devices = other_devices  # headset, controllers...: each reported 500 times a second
        self.devices: dict[int, FakeDevice] = {}
        self.messages: list[tuple[str, dict[str, object]]] = []
        self.connections = 0
        self.errors: list[str] = []
        self.slowest_write_ms = 0.0
        self.connected = threading.Event()
        self.paused = threading.Event()  # set: stop reading, like a frozen SteamVR
        self._leave = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="FakeSlimeVRDriver", daemon=True)
        self._thread.start()

    def drop_connection(self) -> None:
        """Close the pipe once, as when SteamVR restarts; a new connection follows after reconnect_s."""
        self._leave.set()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                with open(self.pipe_name, "r+b", buffering=0) as pipe:
                    self.connections += 1
                    self._serve(pipe.fileno())
            except OSError:
                pass  # no server yet, or it closed the pipe
            self.connected.clear()
            self._leave.clear()
            self._stop.wait(self.reconnect_s)

    def _write(self, fd: int, *messages: bytes) -> None:
        t0 = time.perf_counter()
        os.write(fd, b"".join(frame_bridge_message(m) for m in messages))
        self.slowest_write_ms = max(self.slowest_write_ms, (time.perf_counter() - t0) * 1000.0)

    def _serve(self, fd: int) -> None:
        self._write(
            fd,
            encode_version(SLIMEVR_PROTOCOL_VERSION),
            encode_tracker_added(0, "FAKE_HMD", "Fake headset", ROLE_HMD, "Fake"),
            encode_tracker_status(0, STATUS_OK),
        )
        report = [encode_position(i, 0.0, 1.7, 0.0, 0.0, 0.0, 0.0, 1.0) for i in range(self.other_devices)]
        self.connected.set()
        rx = bytearray()
        handle = msvcrt.get_osfhandle(fd)
        while not (self._stop.is_set() or self._leave.is_set()):
            avail = wintypes.DWORD(0)
            if not self.paused.is_set():
                # Only read what is there: a blocked read would also block the writes on this handle.
                if not _kernel32.PeekNamedPipe(handle, None, 0, None, byref(avail), None):
                    return
                if avail.value:
                    rx += os.read(fd, 65536)
                    if not self._take_messages(rx):
                        return
            if report:
                self._write(fd, *report)
            time.sleep(0.002)

    def _take_messages(self, rx: bytearray) -> bool:
        """Handle complete messages. False where the driver would reset the connection."""
        if len(rx) > self.RECV_BUFFER_SIZE:
            self.errors.append(f"receive buffer overflow: {len(rx)} bytes")
            return False
        while len(rx) >= 4:
            (size,) = struct.unpack_from("<I", rx)
            if not 4 <= size <= VRBRIDGE_MAX_MESSAGE_SIZE:
                self.errors.append(f"bad message size {size}")
                return False
            if len(rx) < size:
                return True
            try:
                variant, fields = decode_protobuf_message(bytes(rx[4:size]))
            except ValueError as exc:
                self.errors.append(f"unreadable message: {exc}")
                return False
            del rx[:size]
            self.messages.append((variant, fields))
            self._apply(variant, fields)
        return True

    def _apply(self, variant: str, f: dict[str, object]) -> None:
        tid = int(f.get("tracker_id", 0))
        if variant == "tracker_added":
            self.devices.setdefault(tid, FakeDevice(str(f["tracker_serial"]), int(f["tracker_role"])))
        elif tid in self.devices:
            dev = self.devices[tid]
            if variant == "tracker_status":
                dev.connected = f["status"] == STATUS_OK
            elif variant == "position":
                dev.connected = True  # the driver does this for any position
                dev.position = (f["x"], f["y"], f["z"])
                dev.quat = (f["qx"], f["qy"], f["qz"], f["qw"])

    def problems(self, positions_sent: int) -> list[str]:
        """Compare everything received with what a complete run must leave behind."""
        found = list(self.errors)
        for tid in TRACKER_IDS:
            spec = TRACKER_SPECS[tid]
            dev = self.devices.get(spec.tracker_id)
            if dev is None or (dev.serial, dev.role) != (spec.serial, spec.tracker_role):
                found.append(f"{spec.name} was not registered correctly: {dev}")
            elif dev.connected:
                found.append(f"{spec.name} was left connected")
        got = sum(1 for variant, _ in self.messages if variant == "position")
        if got != positions_sent:
            found.append(f"{got} poses arrived, {positions_sent} were sent")
        return found


class DriverAnswers:
    """Collects what the driver sends back (called on the sender's worker thread)."""

    def __init__(self) -> None:
        self.version: int | None = None
        self.devices: dict[int, str] = {}
        self.counts: Counter[str] = Counter()

    def __call__(self, variant: str, fields: dict[str, object]) -> None:
        self.counts[variant] += 1
        if variant == "version":
            self.version = int(fields["protocol_version"])
        elif variant == "tracker_added":
            self.devices[int(fields["tracker_id"])] = f"{fields['tracker_name']} ({fields['tracker_serial']})"


def run_check(pipe_name: str, step_s: float, wait_s: float) -> tuple[bool, dict[str, object]]:
    """Send the whole path once and print what the driver did. Returns (success, sender counters)."""
    answers = DriverAnswers()
    sender = SteamVRSlimeSender(pipe_name=pipe_name, on_driver_message=answers)
    try:
        print(f"Waiting up to {wait_s:.0f} s for the SteamVR driver...")
        deadline = time.perf_counter() + wait_s
        while not sender.connected and time.perf_counter() < deadline:
            time.sleep(0.05)
        if not sender.connected:
            print("NO CONNECTION: the SlimeVR driver did not come to the pipe. Is SteamVR open and its SlimeVR add-on on?")
            return False, sender.get_telemetry()

        for step, text in enumerate(STEPS):
            print(f"[{step + 1}/{len(STEPS)}] {text}")
            t0 = time.perf_counter()
            phase = 0.0
            while phase < 1.0:
                phase = min(1.0, (time.perf_counter() - t0) / step_s)
                sender.send_poses(path_poses(step, phase), TRACKER_IDS)
                time.sleep(1.0 / SEND_HZ)
            stats = sender.get_telemetry()
            print(
                f"      connected={stats['connected']} messages_sent={stats['packets_sent']} "
                f"dropped={stats['packets_dropped']} reconnects={stats['reconnect_count']} "
                f"driver_messages={answers.counts.total()}"
            )
        still_connected = sender.connected
    except KeyboardInterrupt:
        print("Stopped by the user.")
        return False, sender.get_telemetry()
    finally:
        sender.close()

    stats = sender.get_telemetry()
    if answers.version is None:
        print("NO ANSWER: the driver took the connection but sent nothing back. SteamVR has no headset yet?")
    else:
        note = "" if answers.version == SLIMEVR_PROTOCOL_VERSION else f" (TwinPose expects {SLIMEVR_PROTOCOL_VERSION})"
        print(f"The driver answered: protocol {answers.version}{note}")
        print(f"Other devices it reported: {', '.join(answers.devices.values()) or 'none'}")
    ok = (
        still_connected
        and answers.version == SLIMEVR_PROTOCOL_VERSION
        and stats["reconnect_count"] == 0
    )
    print("Trackers were switched off." if still_connected else "The connection was lost before the end.")
    return ok, stats


def _steamvr_running() -> bool:
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq vrserver.exe", "/NH"], capture_output=True, check=False)
    return b"vrserver.exe" in out.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Move three trackers in SteamVR on a known path, without cameras.")
    parser.add_argument("--fake-driver", action="store_true", help="Test this command without SteamVR, on a separate pipe")
    parser.add_argument("--step-s", type=float, default=5.0, help="Seconds per movement (default: 5)")
    parser.add_argument("--wait-s", type=float, default=15.0, help="Seconds to wait for the driver (default: 15)")
    args = parser.parse_args(argv)

    if args.fake_driver:
        pipe_name = rf"\\.\pipe\TwinPoseFakeDriver_{os.getpid()}_{time.time_ns()}"
        fake = FakeSlimeVRDriver(pipe_name)
        try:
            ok, stats = run_check(pipe_name, args.step_s, args.wait_s)
            time.sleep(0.1)  # let the fake driver read the end
        finally:
            fake.stop()
        positions_sent = int(stats["packets_sent"]) - sum(1 for v, _ in fake.messages if v != "position")
        problems = fake.problems(positions_sent)
        for problem in problems:
            print(f"PROBLEM: {problem}")
        ok = ok and not problems
    else:
        if is_named_pipe_available(DEFAULT_STEAMVR_PIPE):
            print("Another program already serves the tracker pipe. Close TwinPose tracking and the SlimeVR app, then retry.")
            return 2
        if not _steamvr_running():
            print("SteamVR is not running. Start it, wait until it is ready, then retry.")
            return 2
        ok, _ = run_check(DEFAULT_STEAMVR_PIPE, args.step_s, args.wait_s)

    print("RESULT: OK" if ok else "RESULT: FAILED")
    if ok and not args.fake_driver:
        print("Now confirm by eye: did each tracker move as described, on the correct side?")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
