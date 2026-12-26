"""Fresh-A synchronized stereo frame pairing eliminating duplicate Cam A cache hits."""

from __future__ import annotations

import threading
import time
from collections import deque
from itertools import islice, pairwise

import numpy as np

from tracker_stage1.capture import SyncBuffer, SyncedPair, TimestampedFrame


class _CamBSinkAdapter:
    """Adapter allowing CameraStream(on_frame_buffer=...) to feed push_b."""

    def __init__(self, parent: FreshASyncBuffer) -> None:
        self._parent = parent

    def push_a(self, frame: TimestampedFrame) -> None:
        self._parent.push_b(frame)


class FreshASyncBuffer:
    """Bounded dual ring buffer pairing each fresh Cam A frame once with nearest Cam B.

    With exact_timestamps (true capture times on both cameras) a pair leaves as soon as no later Cam B frame can be
    nearer, and Cam A frames that queued up while the consumer was busy are skipped in favour of the newest one.
    """

    def __init__(
        self,
        maxlen_a: int = 60,
        maxlen_b: int = 120,
        max_backlog_age_s: float | None = None,
        exact_timestamps: bool = False,
    ) -> None:
        self._buf_a: deque[TimestampedFrame] = deque(maxlen=max(4, maxlen_a))
        self._buf_b: deque[TimestampedFrame] = deque(maxlen=max(8, maxlen_b))
        self._cond = threading.Condition()
        self._last_emitted_a_id: int = -1
        self._max_backlog_age_s = max_backlog_age_s
        self._exact_timestamps = bool(exact_timestamps)
        self.dropped_stale_a: int = 0
        self.sync_misses: int = 0

    def make_b_sink(self) -> _CamBSinkAdapter:
        """Return an adapter compatible with CameraStream.on_frame_buffer for Cam B."""
        return _CamBSinkAdapter(self)

    def push_a(self, frame: TimestampedFrame) -> None:
        """Append a Camera A frame and wake any waiting consumer."""
        with self._cond:
            self._buf_a.append(frame)
            self._cond.notify_all()

    def push_b(self, frame: TimestampedFrame) -> None:
        """Append a Camera B frame and wake any waiting consumer."""
        with self._cond:
            self._buf_b.append(frame)
            self._cond.notify_all()

    def _half_b_period_locked(self) -> float:
        """Half of Cam B's frame interval; the shortest recent interval is not affected by lost frames."""
        recent = [frame.ts for frame in islice(reversed(self._buf_b), 9)]
        return 0.5 * max(0.0, min((new - old for new, old in pairwise(recent)), default=0.0))

    def _find_ready_pair_locked(
        self,
        delay_ms: float,
        max_sync_err_ms: float,
    ) -> tuple[SyncedPair | None, bool]:
        """Try to form a fresh-A pair; returns (pair, has_unemitted_a_waiting)."""
        if not self._buf_a or not self._buf_b:
            return None, False

        t0 = time.perf_counter()
        delay_s = delay_ms * 0.001
        latest_a_ts = self._buf_a[-1].ts
        latest_b_ts = self._buf_b[-1].ts

        if self._max_backlog_age_s is not None and self._max_backlog_age_s > 0.0:
            cutoff_ts = latest_a_ts - self._max_backlog_age_s
            while self._buf_a and self._buf_a[0].ts < cutoff_ts:
                stale = self._buf_a.popleft()
                if stale.frame_id > self._last_emitted_a_id:
                    self._last_emitted_a_id = stale.frame_id
                    self.dropped_stale_a += 1

        # The next Cam B frame is one interval away, so up to half an interval the latest one stays the nearest.
        ready_until_ts = latest_b_ts + (self._half_b_period_locked() if self._exact_timestamps else 0.0)
        candidate_a: TimestampedFrame | None = None
        has_future_a = False
        for cand in self._buf_a:
            if cand.frame_id <= self._last_emitted_a_id:
                continue
            if (cand.ts + delay_s) <= ready_until_ts:
                if candidate_a is not None:
                    self.dropped_stale_a += 1
                candidate_a = cand
                if self._exact_timestamps:
                    continue
                break
            has_future_a = True

        if candidate_a is None:
            return None, has_future_a

        target_b_ts = candidate_a.ts + delay_s
        best_b: TimestampedFrame | None = None
        best_abs_diff = float("inf")
        best_signed_diff = 0.0

        for fb in reversed(self._buf_b):
            signed_diff = target_b_ts - fb.ts
            abs_diff = abs(signed_diff)
            if abs_diff < best_abs_diff:
                best_abs_diff = abs_diff
                best_signed_diff = candidate_a.ts - (fb.ts - delay_s)
                best_b = fb
            elif fb.ts < target_b_ts and abs_diff > best_abs_diff:
                break

        # Consume this Cam A frame_id so it is never emitted twice.
        self._last_emitted_a_id = candidate_a.frame_id
        lookup_ms = (time.perf_counter() - t0) * 1000.0

        if best_b is None or (best_abs_diff * 1000.0) > max_sync_err_ms:
            self.sync_misses += 1
            return None, len(self._buf_a) > 0

        return (
            SyncedPair(
                frame_a=candidate_a,
                frame_b=best_b,
                sync_err_ms=best_signed_diff * 1000.0,
                sync_lookup_ms=lookup_ms,
            ),
            True,
        )

    def try_pop_pair(
        self,
        delay_ms: float = 79.0,
        max_sync_err_ms: float = 40.0,
    ) -> SyncedPair | None:
        """Non-blocking attempt to pair the next fresh Cam A frame."""
        with self._cond:
            pair, _ = self._find_ready_pair_locked(delay_ms=delay_ms, max_sync_err_ms=max_sync_err_ms)
            return pair

    def pop_pair(
        self,
        delay_ms: float = 79.0,
        max_sync_err_ms: float = 40.0,
        timeout_s: float = 0.05,
    ) -> SyncedPair | None:
        """Wait briefly until a fresh Cam A frame has a matching Cam B frame."""
        deadline = time.perf_counter() + max(0.001, timeout_s)
        with self._cond:
            while True:
                pair, _ = self._find_ready_pair_locked(
                    delay_ms=delay_ms,
                    max_sync_err_ms=max_sync_err_ms,
                )
                if pair is not None:
                    return pair
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    return None
                self._cond.wait(timeout=rem)


class KeypointTimeAligner:
    """Moves one camera's 2D joints to the other camera's exposure time using their own 2D velocity.

    Only meaningful when both timestamps are true capture times: with arrival times the "error" is mostly network jitter.
    """

    def __init__(self, min_score: float = 0.35, max_shift_s: float = 0.025, max_gap_s: float = 0.080) -> None:
        self.min_score = float(min_score)
        self.max_shift_s = float(max_shift_s)
        self.max_gap_s = float(max_gap_s)
        self._prev: tuple[float, np.ndarray, np.ndarray] | None = None
        self._velocity: np.ndarray | None = None

    def align(self, keypoints: np.ndarray, scores: np.ndarray, frame_ts: float, target_ts: float) -> np.ndarray:
        kpts = np.asarray(keypoints, dtype=np.float64)
        sc = np.asarray(scores, dtype=np.float64)
        if self._prev is None or frame_ts > self._prev[0]:  # the same frame may be paired twice
            self._velocity = None
            if self._prev is not None and frame_ts - self._prev[0] <= self.max_gap_s:
                prev_ts, prev_kpts, prev_sc = self._prev
                usable = (sc >= self.min_score) & (prev_sc >= self.min_score)
                self._velocity = np.where(usable[:, None], (kpts - prev_kpts) / (frame_ts - prev_ts), 0.0)
            self._prev = (float(frame_ts), kpts.copy(), sc.copy())
        if self._velocity is None:
            return kpts
        shift_s = min(self.max_shift_s, max(-self.max_shift_s, target_ts - frame_ts))
        return kpts + self._velocity * shift_s


__all__ = ["KeypointTimeAligner", "FreshASyncBuffer", "SyncBuffer", "SyncedPair", "TimestampedFrame"]
