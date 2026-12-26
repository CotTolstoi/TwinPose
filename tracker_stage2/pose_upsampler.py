"""Optional output stage that sends tracker poses above the camera rate by short extrapolation.

SteamVR keeps showing the last pose it received, so 30 Hz results look stepped in a 72-120 Hz headset. A pose is
sent at once for every result, with the new measurement blended in over about 15 ms, and a thread fills the time until
the next result with poses moved along the measured velocity.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from .math_unity import normalize, quat_to_rotmat, rotmat_to_euler_zxy, rotmat_to_quat
from .rig import TrackerPose

MAX_LEAD_S = 0.035  # just covers one 30 FPS frame; longer leads overshoot more when a foot stops
MAX_RESULT_GAP_S = 0.25
VELOCITY_TAU_S = 0.015
BLEND_TAU_S = 0.015  # time constant that spreads the prediction error of the previous result
IDLE_AFTER_S = MAX_LEAD_S + 4.0 * BLEND_TAU_S
FLOOR_M = 0.02  # same as the rig floor clamp

# (metres, quaternion chord): the chord is about half the angle in radians.
MAX_SPEED = np.array([6.0, 7.5])
MAX_STEP = np.array([0.3, 0.5])


def _norms(state: np.ndarray) -> np.ndarray:
    return np.array([np.linalg.norm(state[:3]), np.linalg.norm(state[3:])])


@dataclass(slots=True)
class _Track:
    """State of one tracker; vectors are [x, y, z, qx, qy, qz, qw]."""

    value: np.ndarray
    ts: float
    velocity: np.ndarray
    offset: np.ndarray

    def at(self, age_s: float) -> np.ndarray:
        out = self.value + self.velocity * min(age_s, MAX_LEAD_S) + self.offset * math.exp(-age_s / BLEND_TAU_S)
        out[1] = max(out[1], min(self.value[1], FLOOR_M))
        return out


class PoseUpsampler:
    """Sends a pose for every result at once and further extrapolated ones rate_hz times per second."""

    def __init__(
        self,
        send: Callable[[dict[str, TrackerPose], tuple[str, ...]], bool],
        rate_hz: float,
        clock: Callable[[], float] = time.perf_counter,
        auto_start: bool = True,
    ) -> None:
        if not rate_hz > 0.0:
            raise ValueError(f"rate_hz must be > 0, got {rate_hz}")
        self._send = send
        self._period_s = 1.0 / float(rate_hz)
        self._clock = clock
        self._lock = threading.Lock()  # also held while sending, so an old pose never follows a newer one
        self._fresh = threading.Event()
        self._stop = False
        self._tracks: dict[str, _Track] = {}
        self._tracker_ids: tuple[str, ...] = ()
        self._arrival = 0.0
        self._thread: threading.Thread | None = None
        if auto_start:
            self._thread = threading.Thread(target=self._run, name="PoseUpsampler", daemon=True)
            self._thread.start()

    def submit(self, poses: Mapping[str, TrackerPose], tracker_ids: tuple[str, ...], ts: float) -> bool:
        """Take the result captured at ts and send it; trackers absent from poses are no longer sent."""
        with self._lock:
            now = self._clock()
            age = now - self._arrival
            self._tracks = {
                tid: self._next_track(self._tracks.get(tid), tp, float(ts), age)
                for tid, tp in poses.items()
                if tp.valid
            }
            self._tracker_ids = tuple(tracker_ids)
            self._arrival = now
            self._fresh.set()
            return self._send(self._sample(now), self._tracker_ids)

    def reset(self) -> None:
        """Forget motion history, e.g. after a new alignment; the next result is sent unchanged."""
        with self._lock:
            self._tracks = {}

    def close(self) -> None:
        """Stop the thread; nothing is sent after this returns."""
        self._stop = True
        self._fresh.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    @staticmethod
    def _next_track(prev: _Track | None, pose: TrackerPose, ts: float, age_s: float) -> _Track:
        value = np.concatenate([pose.position_m, rotmat_to_quat(pose.rotation_matrix)])
        zero = np.zeros(7)
        restart = _Track(value, ts, zero, zero)
        if prev is None or not 0.0 < ts - prev.ts <= MAX_RESULT_GAP_S:
            return restart
        if float(np.dot(value[3:], prev.value[3:])) < 0.0:
            value[3:] *= -1.0
        step = value - prev.value
        if np.any(_norms(step) > MAX_STEP):  # a jump, not motion
            return restart

        dt = ts - prev.ts
        alpha = dt / (dt + VELOCITY_TAU_S)
        velocity = (1.0 - alpha) * prev.velocity + alpha * step / dt
        limit = np.minimum(1.0, MAX_SPEED / np.maximum(_norms(velocity), 1e-9))
        return _Track(value, ts, velocity * np.repeat(limit, (3, 4)), prev.at(age_s) - value)

    def _sample(self, now: float) -> dict[str, TrackerPose]:
        poses: dict[str, TrackerPose] = {}
        for tid, track in self._tracks.items():
            state = track.at(now - self._arrival)
            rotation = quat_to_rotmat(normalize(state[3:]))
            poses[tid] = TrackerPose(tid, state[:3], rotmat_to_euler_zxy(rotation), rotation, True)
        return poses

    def _tick(self) -> None:
        with self._lock:
            now = self._clock()
            if now - self._arrival > IDLE_AFTER_S:
                self._fresh.clear()
            elif self._tracks and not self._stop:
                self._send(self._sample(now), self._tracker_ids)

    def _run(self) -> None:
        next_tick = time.perf_counter()
        while not self._stop:
            self._fresh.wait()
            next_tick = max(next_tick + self._period_s, time.perf_counter())
            # Event.wait(timeout) has ~15 ms resolution on Windows, time.sleep does not.
            time.sleep(max(0.0, next_tick - time.perf_counter()))
            self._tick()


__all__ = ["PoseUpsampler"]
