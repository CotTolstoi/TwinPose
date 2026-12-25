"""Tests for the optional higher-rate output stage."""

from __future__ import annotations

import math
import threading
import time

import numpy as np
import pytest

import run_stage2_fbt
from tracker_stage2.math_unity import euler_zxy_to_rotmat
from tracker_stage2.pose_upsampler import IDLE_AFTER_S, MAX_LEAD_S, PoseUpsampler
from tracker_stage2.rig import TrackerPose

FRAME_S = 1.0 / 30.0


def _pose(tid: str, pos: tuple[float, float, float], yaw_deg: float = 0.0) -> TrackerPose:
    euler = (0.0, yaw_deg, 0.0)
    return TrackerPose(tid, np.array(pos, dtype=np.float64), np.array(euler), euler_zxy_to_rotmat(*euler), True)


class _Harness:
    """PoseUpsampler without its thread, driven by a fake clock."""

    def __init__(self) -> None:
        self.now = 100.0
        self.sent: list[dict[str, TrackerPose]] = []
        self.up = PoseUpsampler(self._send, 120.0, clock=lambda: self.now, auto_start=False)

    def _send(self, poses: dict[str, TrackerPose], tracker_ids: tuple[str, ...]) -> bool:
        self.sent.append(poses)
        return True

    def submit(self, *poses: TrackerPose) -> dict[str, TrackerPose]:
        assert self.up.submit({p.tracker_id: p for p in poses}, ("1", "2", "3"), self.now) is True
        return self.sent[-1]

    def tick(self, dt: float) -> dict[str, TrackerPose] | None:
        self.now += dt
        count = len(self.sent)
        self.up._tick()
        return self.sent[-1] if len(self.sent) > count else None

    def run_steady(self, speed_mps: float = 2.0, yaw_dps: float = 0.0, frames: int = 20) -> float:
        """Feed constant motion along x; leaves the clock on the last result and returns its x."""
        for i in range(frames):
            if i:
                self.now += FRAME_S
            x = speed_mps * i * FRAME_S
            self.submit(_pose("2", (x, 0.5, 0.0), yaw_dps * i * FRAME_S))
        return x


def test_first_result_is_sent_unchanged_and_rest_stays_put() -> None:
    h = _Harness()
    first = h.submit(_pose("1", (0.1, 1.0, 0.2), 30.0))
    np.testing.assert_allclose(first["1"].position_m, (0.1, 1.0, 0.2))
    np.testing.assert_allclose(first["1"].rotation_deg, (0.0, 30.0, 0.0), atol=1e-6)
    for _ in range(5):
        h.now += FRAME_S
        h.submit(_pose("1", (0.1, 1.0, 0.2), 30.0))
        np.testing.assert_allclose(h.tick(0.01)["1"].position_m, (0.1, 1.0, 0.2), atol=1e-9)


def test_steady_motion_continues_between_results() -> None:
    h = _Harness()
    x = h.run_steady(speed_mps=2.0, yaw_dps=180.0)
    yaw = h.sent[-1]["2"].rotation_deg[1]
    out = h.tick(0.02)["2"]
    assert out.position_m[0] == pytest.approx(x + 2.0 * 0.02, abs=1e-3)
    assert math.remainder(out.rotation_deg[1] - yaw, 360.0) == pytest.approx(180.0 * 0.02, abs=0.1)
    np.testing.assert_allclose(out.rotation_matrix @ out.rotation_matrix.T, np.eye(3), atol=1e-9)


def test_sudden_stop_is_blended_instead_of_snapping_back() -> None:
    h = _Harness()
    x = h.run_steady(speed_mps=2.0)
    h.now += FRAME_S
    at_stop = h.submit(_pose("2", (x, 0.5, 0.0)))["2"].position_m[0]
    assert at_stop == pytest.approx(x + 2.0 * FRAME_S, abs=2e-3)
    for _ in range(3):
        h.now += FRAME_S
        h.submit(_pose("2", (x, 0.5, 0.0)))
    assert h.tick(0.01)["2"].position_m[0] == pytest.approx(x, abs=5e-3)


def test_stalled_camera_freezes_the_tracker_then_sending_stops() -> None:
    h = _Harness()
    x = h.run_steady(speed_mps=2.0)
    out = h.tick(IDLE_AFTER_S - 0.001)
    assert out["2"].position_m[0] == pytest.approx(x + 2.0 * MAX_LEAD_S, abs=1e-3)
    assert h.tick(0.002) is None


def test_lost_tracker_is_not_sent_and_returns_without_history() -> None:
    h = _Harness()
    h.run_steady(speed_mps=2.0)
    h.now += FRAME_S
    h.submit(_pose("1", (0.0, 1.0, 0.0)))
    assert set(h.tick(0.008)) == {"1"}
    h.now += FRAME_S
    h.submit(_pose("1", (0.0, 1.0, 0.0)), _pose("2", (0.3, 0.5, 0.0)))
    np.testing.assert_allclose(h.tick(0.02)["2"].position_m, (0.3, 0.5, 0.0))


@pytest.mark.parametrize("target", [_pose("2", (5.0, 0.5, 0.0)), _pose("2", (1.3, 0.5, 0.0), 180.0)])
def test_teleport_is_taken_as_is(target: TrackerPose) -> None:
    h = _Harness()
    h.run_steady(speed_mps=2.0)
    h.now += FRAME_S
    for out in (h.submit(target), h.tick(0.02)):
        np.testing.assert_allclose(out["2"].position_m, target.position_m)
        np.testing.assert_allclose(out["2"].rotation_matrix, target.rotation_matrix, atol=1e-9)


def test_reset_drops_motion_history() -> None:
    h = _Harness()
    x = h.run_steady(speed_mps=2.0)
    h.up.reset()
    assert not h.tick(0.008)
    h.now += FRAME_S
    h.submit(_pose("2", (x, 0.5, 0.1)))
    np.testing.assert_allclose(h.tick(0.02)["2"].position_m, (x, 0.5, 0.1))


def test_foot_is_not_pushed_through_the_floor() -> None:
    h = _Harness()
    for i in range(10):
        h.now += FRAME_S
        h.submit(_pose("2", (0.0, 0.60 - 0.06 * i, 0.0)))
    assert h.tick(0.03)["2"].position_m[1] == pytest.approx(0.02)


def test_thread_repeats_results_and_close_ends_output() -> None:
    sent: list[dict[str, TrackerPose]] = []
    up = PoseUpsampler(lambda poses, ids: sent.append(poses) is None, 200.0)
    try:
        for i in range(10):
            up.submit({"2": _pose("2", (0.02 * i, 0.5, 0.0))}, ("2",), i * FRAME_S)
            time.sleep(FRAME_S)
    finally:
        up.close()
    count = len(sent)
    assert count > 20
    assert not any(t.name == "PoseUpsampler" for t in threading.enumerate())
    time.sleep(0.03)
    assert len(sent) == count


def test_cli_flag_is_off_by_default_and_validated() -> None:
    assert run_stage2_fbt.parse_args([]).output_hz == 0.0
    assert run_stage2_fbt.parse_args(["--output-hz", "120"]).output_hz == 120.0
    for bad in ("-1", "nan", "30", "5000"):
        with pytest.raises(SystemExit):
            run_stage2_fbt.parse_args(["--output-hz", bad])
    with pytest.raises(ValueError):
        PoseUpsampler(lambda poses, ids: True, 0.0, auto_start=False)
