"""Quality report for a recorded two-camera session, or a fair comparison of two sessions.

    py tools/session_report.py recordings/take_30
    py tools/session_report.py recordings/take_30 recordings/take_120

The video goes through the same 2D pose network, triangulation and filter as live tracking. There is no ground truth in
a recording, so every number is marked "solid" (counted or measured directly) or "rough" (estimated from the tracker's
own output). Two sessions are compared inside equal ranges of joint speed, in millimetres and milliseconds instead of
frames, with 95% intervals from resampling 2-second pieces of each recording.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from run_stage2_fbt import parse_args as parse_stage2_args
from tracker_stage1.calibration import (
    CameraCalibration,
    calibration_for_source,
    load_calibration,
    rotate_image,
    triangulate_keypoints,
    unrotate_points,
)
from tracker_stage1.twincam import is_twincam_url, parse_twincam_url
from tracker_stage2.alignment import WorldAlignment
from tracker_stage2.filtering import SkeletonFilter, extract_single_view_rays
from tracker_stage2.sync_engine import KeypointTimeAligner
from tracker_stage2.video_session import DualVideoReader

# Same as twinpose_launcher.LauncherConfig; everything else uses the defaults of run_stage2_fbt.py.
TRACKING_ARGS: tuple[str, ...] = ("--max-jump-m", "0.45")

BODY_PARTS: dict[str, tuple[int, ...]] = {
    "head": (0, 17),
    "arms": (7, 8, 9, 10),
    "torso": (5, 6, 11, 12, 19),
    "knees": (13, 14),
    "ankles": (15, 16),
    "toes_heels": (20, 21, 22, 23, 24, 25),
}
FEET: tuple[int, ...] = (15, 16, 20, 21, 24, 25)
TRACKED: tuple[int, ...] = (19, *FEET)  # what the 3pt trackers are built from
LEG_BONES: tuple[tuple[int, int], ...] = ((11, 13), (12, 14), (13, 15), (14, 16))

SPEED_EDGES: tuple[float, ...] = (0.0, 0.3, 1.0, 2.0, 3.5, math.inf)  # m/s
FAST_MPS = 1.0
REST_MPS = 0.15
SMEAR_SPEED_PX: tuple[float, float] = (400.0, 1500.0)  # px/s at 1280 px width
CONFIDENT = 0.5
SHOWN_MAX_AGE_S = 0.1
GRID_S = 0.01
BLOCK_S = 2.0
N_BOOT = 400
MIN_BLOCKS = 4


@dataclass(slots=True)
class Recording:
    """Everything the metrics need from one replayed session; images are already reduced to numbers."""

    name: str
    ts: np.ndarray  # (N,) cam_a time, s
    ts_b: np.ndarray
    ids: np.ndarray  # (N, 2) camera frame numbers
    sync_err_ms: np.ndarray
    kpts: np.ndarray  # (N, 2, 26, 2), cam_b already moved to the time of cam_a when timestamps are exact
    scores: np.ndarray  # (N, 2, 26)
    raw_m: np.ndarray  # (N, 26, 3) triangulated
    raw_ok: np.ndarray
    reproj_px: np.ndarray  # (N, 26), also for points that were then rejected
    out_m: np.ndarray  # (N, 26, 3) after the filter
    out_ok: np.ndarray
    brightness: np.ndarray  # (N, 2), 0-255, around the person
    sharpness: np.ndarray  # (N, 2)
    smear: np.ndarray  # (N, 2, 2) detail along / across the movement at each ankle
    ankle_px_s: np.ndarray  # (N, 2, 2)
    thumbs: np.ndarray  # (N, 2, 45, 80)
    cams: tuple[CameraCalibration, CameraCalibration]
    alignment: WorldAlignment
    meta: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def exact_time(self) -> bool:
        return bool(self.meta.get("exact_timestamps", False))


# ---------------------------------------------------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------------------------------------------------


def _first_seconds(pairs: Iterator[Any], seconds: float) -> Iterator[Any]:
    """Ends the reading itself, so that nothing is still being decoded when the video is closed."""
    start = None
    for pair in pairs:
        start = pair.frame_a.ts if start is None else start
        if seconds > 0.0 and pair.frame_a.ts - start > seconds:
            return
        yield pair


def _prefetch(items: Iterator[Any], depth: int = 12) -> Iterator[Any]:
    """Decode video in another thread while the network is busy."""
    buffer: queue.Queue[Any] = queue.Queue(depth)
    done = object()

    def work() -> None:
        try:
            for item in items:
                buffer.put(item)
            buffer.put(done)
        except Exception as exc:  # handed to the consumer
            buffer.put(exc)

    threading.Thread(target=work, name="session-report-decode", daemon=True).start()
    while (item := buffer.get()) is not done:
        if isinstance(item, Exception):
            raise item
        yield item


def picture_sharpness(gray: np.ndarray) -> float:
    """Strength of 1-2 px detail relative to 2-4 px detail: falls with blur, nearly independent of contrast."""
    img = gray.astype(np.float32)
    fine, mid, coarse = (cv2.GaussianBlur(img, (0, 0), s) for s in (1.0, 2.0, 4.0))
    return float((fine - mid).std() / ((mid - coarse).std() + 1e-6))


def motion_smear(patch: np.ndarray, velocity: np.ndarray) -> float:
    """Edge strength along the movement divided by edge strength across it; motion blur removes only the first."""
    img = cv2.GaussianBlur(patch.astype(np.float32), (0, 0), 1.0)
    gx, gy = cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1)
    dx, dy = velocity / max(float(np.linalg.norm(velocity)), 1e-9)
    along, across = gx * dx + gy * dy, gy * dx - gx * dy
    return float(np.sqrt(np.mean(along * along) / (np.mean(across * across) + 1e-6)))


def measure_picture(
    image: np.ndarray, kpts: np.ndarray, scores: np.ndarray, prev_kpts: np.ndarray | None, dt: float
) -> tuple[float, float, list[float], list[float], np.ndarray]:
    """Return brightness and sharpness around the person, smear and speed (px/s) of both ankles, and a thumbnail."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thumb = cv2.resize(gray, (80, 45), interpolation=cv2.INTER_AREA)
    good = scores >= CONFIDENT
    smear, speed = [math.nan, math.nan], [math.nan, math.nan]
    if good.sum() < 6:
        return math.nan, math.nan, smear, speed, thumb
    h, w = gray.shape
    x1, y1 = np.clip(kpts[good].min(axis=0), 0, (w - 9, h - 9)).astype(int)
    x2, y2 = np.clip(kpts[good].max(axis=0), (x1 + 8, y1 + 8), (w, h)).astype(int)
    person = gray[y1:y2, x1:x2]
    if prev_kpts is not None and dt > 0.0:
        side = max(16, round(48 * w / 1280))
        for i, j in enumerate((15, 16)):
            velocity = (kpts[j] - prev_kpts[j]) / dt
            if scores[j] < CONFIDENT:
                continue
            speed[i] = float(np.linalg.norm(velocity)) * 1280 / w
            if speed[i] >= SMEAR_SPEED_PX[0]:
                x, y = kpts[j]
                smear[i] = motion_smear(cv2.getRectSubPix(gray, (side, side), (float(x), float(y))), velocity)
    return float(person.mean()), picture_sharpness(person), smear, speed, thumb


def session_cameras(reader: DualVideoReader) -> tuple[CameraCalibration, CameraCalibration, float]:
    """Calibration converted to the recorded picture, and the scale between both (as run_live does it)."""
    if reader.calibration_path is None:
        raise FileNotFoundError(f"{reader.session_dir} has no calibration.toml, so nothing can be measured in 3D.")
    made = load_calibration(reader.calibration_path)[:2]
    cams = []
    for cam, side in zip(made, "ab"):
        cam = calibration_for_source(cam, reader.meta.get(f"cam_{side}_source", cam.effective_source))
        size = (reader.meta.get(f"width_{side}"), reader.meta.get(f"height_{side}"))
        if all(size) and size != (cam.width, cam.height):
            raise ValueError(
                f"Camera '{cam.name}': the video is {size[0]}x{size[1]}, but the calibration in the session is for "
                f"{cam.width}x{cam.height}."
            )
        cams.append(cam)
    return cams[0], cams[1], min(c.K[0, 0] / m.K[0, 0] for c, m in zip(cams, made))


def load_tracker(cfg: argparse.Namespace) -> Any:
    from tracker_stage2.roi_pose_tracker import RoiPoseTracker

    return RoiPoseTracker(
        mode=cfg.mode,
        roi_pad=cfg.roi_pad,
        roi_min_joints=cfg.roi_min_joints,
        redetect_interval=cfg.redetect_interval,
        allow_cpu=cfg.allow_cpu,
        pose_tta=cfg.pose_tta,
    )


def replay_session(
    session_dir: str | Path,
    cfg: argparse.Namespace,
    tracker: Any,
    seconds: float = 0.0,
) -> Recording:
    """Run a recorded session through the live tracking steps and keep what the metrics need."""
    for key in ("cam_a", "cam_b"):
        tracker.reset_camera(key)

    with DualVideoReader(session_dir) as reader:
        if len(reader) < 2:
            raise ValueError(f"{session_dir} contains {len(reader)} frame pairs; nothing to report.")
        cam_a, cam_b, scale = session_cameras(reader)
        meta = reader.meta
        rotate = (str(meta.get("cam_a_rotate", "none")), str(meta.get("cam_b_rotate", "none")))
        warnings: list[str] = []
        if reader.alignment_path is not None:
            separation = float(np.linalg.norm(cam_a.world_position - cam_b.world_position))
            alignment, warning = WorldAlignment.load(reader.alignment_path, {"separation_mm": separation})
            if warning:
                warnings.append("The T-pose was taken with another camera calibration, so bone lengths may be wrong.")
        else:
            alignment = WorldAlignment(np.eye(3), np.zeros(3))
            warnings.append("No T-pose in this session: the filter ran without bone lengths, unlike live tracking.")
        skeleton_filter = SkeletonFilter(
            preset=cfg.smooth_preset,
            max_jump_m=cfg.max_jump_m,
            max_hold_ms=cfg.max_hold_ms,
            bone_lengths_m=alignment.bone_lengths_m,
            bone_length_tol=cfg.bone_length_tol,
        )
        aligner = KeypointTimeAligner(min_score=cfg.min_score) if meta.get("exact_timestamps", False) else None

        rows: list[tuple[Any, ...]] = []
        measured: list[tuple[Any, Any]] = []
        previous: list[tuple[np.ndarray, float] | None] = [None, None]
        started = reported = time.perf_counter()
        with ThreadPoolExecutor(2) as pool:
            for pair in _prefetch(_first_seconds(reader.iter_pairs(), seconds)):
                frames = (pair.frame_a, pair.frame_b)
                images = {key: rotate_image(f.image, r) for key, f, r in zip(("cam_a", "cam_b"), frames, rotate)}
                poses = tracker.infer_batch(images)
                kpts, scores = [], []
                for cam, rot, pose in zip((cam_a, cam_b), rotate, (poses["cam_a"], poses["cam_b"])):
                    kpts.append(unrotate_points(pose.keypoints, cam.width, cam.height, rot))
                    scores.append(np.asarray(pose.scores, dtype=np.float64))
                jobs = []
                for side, frame in enumerate(frames):
                    before = previous[side]
                    dt = frame.ts - before[1] if before is not None else 0.0
                    jobs.append(
                        pool.submit(
                            measure_picture, frame.image, kpts[side], scores[side], before[0] if before else None, dt
                        )
                    )
                    previous[side] = (kpts[side], frame.ts)
                measured.append((jobs[0], jobs[1]))
                if len(measured) > 32:  # do not let finished frames pile up in memory
                    measured[-32][0].result(), measured[-32][1].result()

                if aligner is not None:
                    kpts[1] = aligner.align(kpts[1], scores[1], frames[1].ts, frames[0].ts)
                tri = triangulate_keypoints(
                    kpts[0], scores[0], kpts[1], scores[1], cam_a, cam_b,
                    min_score=cfg.min_score, max_reproj_px=cfg.max_reproj_px * scale,
                )  # fmt: skip
                raw_m = alignment.cv_to_unity(tri.points_3d)
                rays = extract_single_view_rays(
                    kpts[0], scores[0], kpts[1], scores[1], tri.valid, cam_a, cam_b, alignment,
                    min_score=max(0.55, float(cfg.min_score)),
                )  # fmt: skip
                filt = skeleton_filter.update(raw_m, tri.valid, frames[0].ts, single_view_rays=rays)
                rows.append(
                    (
                        frames[0].ts, frames[1].ts, (frames[0].frame_id, frames[1].frame_id), pair.sync_err_ms,
                        kpts, scores, raw_m, tri.valid, tri.reproj_err_px, filt.points_3d_m, filt.valid,
                    )
                )  # fmt: skip
                if time.perf_counter() - reported > 10.0:
                    reported = time.perf_counter()
                    print(f"[report] {Path(session_dir).name}: {len(rows)}/{len(reader)} pairs", file=sys.stderr)
            pictures = [[job.result() for job in jobs] for jobs in measured]

    columns = [np.array(col) for col in zip(*rows)]
    brightness, sharpness, smear, speed, thumbs = (
        np.array([[cam[i] for cam in frame] for frame in pictures]) for i in range(5)
    )
    print(f"[report] {Path(session_dir).name}: replayed in {time.perf_counter() - started:.0f} s", file=sys.stderr)
    return Recording(
        Path(session_dir).name, *columns, brightness, sharpness, smear, speed, thumbs, (cam_a, cam_b), alignment, dict(meta),
        warnings,
    )  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# Helpers that work in real time, whatever the frame rate
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(slots=True)
class LocalFit:
    """Zero-lag local parabola through samples around each query time."""

    pos: np.ndarray
    vel: np.ndarray
    residual: np.ndarray  # RMS distance from the parabola, corrected for the samples it used up
    ok: np.ndarray

    @property
    def speed(self) -> np.ndarray:
        return np.where(self.ok, np.linalg.norm(self.vel, axis=-1), np.nan)


def local_fit(
    ts: np.ndarray, points: np.ndarray, ok: np.ndarray, at: np.ndarray, half_s: float, min_samples: int = 4,
    robust_m: float | None = 0.03,
) -> LocalFit:  # fmt: skip
    """Fit a parabola to the valid samples within half_s of every query time; needs samples on both sides."""
    first = np.searchsorted(ts, at - half_s)
    count = np.searchsorted(ts, at + half_s, side="right") - first
    offsets = np.arange(max(1, int(count.max(initial=1))))
    idx = np.minimum(first[:, None] + offsets, len(ts) - 1)
    used = (offsets < count[:, None]) & ok[idx]
    tau = np.where(used, (ts[idx] - at[:, None]) / half_s, 0.0)
    samples = np.where(used[..., None], points[idx], 0.0)
    n = used.sum(axis=1)
    enough = (n >= min_samples) & (np.where(used, tau, 1).min(axis=1) <= 0) & (np.where(used, tau, -1).max(axis=1) >= 0)
    basis = np.stack([np.ones_like(tau), tau, tau * tau], axis=-1)
    weight = used.astype(np.float64)
    for _ in range(1 if robust_m is None else 3):
        weighted = basis * weight[..., None]
        normal = np.einsum("qki,qkj->qij", weighted, basis) + 1e-6 * np.eye(3)
        coef = np.linalg.solve(normal, np.einsum("qki,qkd->qid", weighted, samples))
        dist = np.linalg.norm(np.einsum("qki,qid->qkd", basis, coef) - samples, axis=-1)
        if robust_m is not None:
            weight = used / (1.0 + (dist / robust_m) ** 2)
    residual = np.sqrt((np.where(used, dist, 0.0) ** 2).sum(axis=1) / np.maximum(n - 3, 1))
    return LocalFit(coef[:, 0], coef[:, 1] / half_s, residual, enough)


def true_motion(rec: Recording, joint: int, at: np.ndarray) -> LocalFit:
    """Best offline guess of the real path; short gaps are bridged with a wider window so lost joints get a speed."""
    fit = local_fit(rec.ts, rec.raw_m[:, joint], rec.raw_ok[:, joint], at, 0.08)
    if not fit.ok.all():
        wide = local_fit(rec.ts, rec.raw_m[:, joint], rec.raw_ok[:, joint], at, 0.20, min_samples=5)
        for name in ("pos", "vel", "residual"):
            fill = fit.ok if getattr(fit, name).ndim == 1 else fit.ok[:, None]
            setattr(fit, name, np.where(fill, getattr(fit, name), getattr(wide, name)))
        fit.ok = fit.ok | wide.ok
    return fit


@dataclass(slots=True)
class Samples:
    """Single measurements with their time and, where it matters, the joint speed at that moment."""

    t: np.ndarray
    value: np.ndarray
    speed: np.ndarray | None = None
    quantile: float | None = 0.5  # None: average, used for shares

    def __post_init__(self) -> None:
        keep = np.isfinite(self.value) if self.speed is None else np.isfinite(self.value) & np.isfinite(self.speed)
        self.t, self.value = self.t[keep], self.value[keep].astype(np.float64)
        self.speed = None if self.speed is None else self.speed[keep]

    def _statistic(self, value: np.ndarray, weight: np.ndarray) -> float:
        if self.quantile is None:
            return float(np.average(value, weights=weight))
        cumulative = np.cumsum(weight)
        return float(value[np.searchsorted(cumulative, self.quantile * cumulative[-1])])

    def estimate(self, low: float = 0.0, high: float = math.inf, seed: int = 0) -> Estimate | None:
        """Statistic for one speed range with bootstrap copies made by resampling whole blocks of time."""
        value, t = self.value, self.t
        if self.speed is not None:
            inside = (self.speed >= low) & (self.speed < high)
            value, t = value[inside], t[inside]
        if value.size == 0:
            return None
        order = np.argsort(value, kind="stable")
        value = value[order]
        blocks, block_of = np.unique(np.floor(t[order] / BLOCK_S), return_inverse=True)
        point = self._statistic(value, np.ones(len(value)))
        n = len(blocks)
        if n < 2:
            return Estimate(point, np.full(N_BOOT, np.nan), n, len(value))
        rng = np.random.default_rng(seed)
        copies = np.array(
            [
                self._statistic(value, rng.multinomial(n, np.full(n, 1.0 / n))[block_of].astype(np.float64) + 1e-12)
                for _ in range(N_BOOT)
            ]
        )
        # Resampling few blocks understates the spread, so widen it.
        return Estimate(point, point + (copies - point) * math.sqrt(n / (n - 1)), n, len(value))


@dataclass(slots=True)
class Estimate:
    value: float
    copies: np.ndarray
    blocks: int
    count: int

    def interval(self) -> tuple[float, float] | None:
        if self.blocks < MIN_BLOCKS:
            return None
        low, high = np.percentile(self.copies, (2.5, 97.5))
        return float(low), float(high)


# ---------------------------------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(slots=True)
class Metric:
    """One line of the report.

    min_change is the smallest difference between two sessions worth mentioning. For the tracking numbers it is about the
    largest change seen between 40-second pieces of one recording, where only the movements differed.
    """

    label: str
    unit: str
    value: float
    trust: str  # "solid" or "rough"
    better: str = ""  # "lower", "higher" or "" when neither is better as such
    samples: Samples | None = None
    min_change: float = 0.0
    note: str = ""
    min_speed: float = 0.0  # compare only above this joint speed


def _median(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else math.nan


def _percent(mask: np.ndarray) -> float:
    return 100.0 * float(np.mean(mask)) if mask.size else math.nan


def person_window(rec: Recording) -> slice:
    """Frames between the first and the last moment both cameras see most of a person."""
    seen = np.flatnonzero(((rec.scores >= CONFIDENT).sum(axis=2) >= 10).all(axis=1))
    return slice(int(seen[0]), int(seen[-1]) + 1) if seen.size else slice(0, 0)


def trimmed(rec: Recording, window: slice) -> Recording:
    n = len(rec.ts)
    values = {
        name: value[window] if isinstance(value, np.ndarray) and len(value) == n else value
        for name in Recording.__slots__
        for value in (getattr(rec, name),)
    }
    return Recording(**values)


def shown_on_grid(ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evenly spaced moments and the index of the result a game would be showing at each of them."""
    grid = np.arange(ts[0], ts[-1], GRID_S)
    return grid, np.searchsorted(ts, grid, side="right") - 1


def timing_metrics(rec: Recording) -> dict[str, Metric]:
    ts, ids = rec.ts, rec.ids
    gaps = np.diff(ts)
    length = float(ts[-1] - ts[0])
    grid, latest = shown_on_grid(ts)
    old = 100.0 * (grid - ts[latest] > SHOWN_MAX_AGE_S)
    out = {
        "rate_hz": Metric("Tracking rate", "Hz", (len(ts) - 1) / length, "solid", "higher", min_change=2.0),
        "interval_ms": Metric("Typical time between results", "ms", 1000 * _median(gaps), "solid", "lower", min_change=2.0),
        "frozen_time_pct": Metric(
            "Time without a new result for over 100 ms", "%", float(old.mean()), "solid", "lower",
            Samples(grid, old, quantile=None), 1.0, note=f"{int(np.sum(gaps > 0.1))} pauses, longest {1000 * gaps.max():.0f} ms",
        ),
    }  # fmt: skip
    for side, name in enumerate("ab"):
        clock = ts if side == 0 else rec.ts_b
        steps, seconds = np.diff(ids[:, side]), np.diff(clock)
        span = int(ids[-1, side] - ids[0, side])
        if span <= 0 or clock[-1] <= clock[0]:
            continue
        out[f"cam_{name}_fps"] = Metric(
            f"Frames received from cam_{name}", "FPS", span / float(clock[-1] - clock[0]), "solid"
        )
        out[f"cam_{name}_unused_pct"] = Metric(
            f"cam_{name} frames received but not used", "%", 100 * (1 - len(np.unique(ids[:, side])) / (span + 1)), "solid",
            note="normal above 30 FPS: the PC takes the newest frame",
        )  # fmt: skip
        new = steps > 0
        period = _median(seconds[new] / steps[new])
        if rec.exact_time and period > 0:  # arrival times jitter too much to tell a lost frame from a late one
            missing = np.maximum(0, np.rint(seconds[new] / period) - steps[new]).sum()
            out[f"cam_{name}_lost_pct"] = Metric(
                f"cam_{name} frames lost on the way to the PC", "%", 100 * float(missing) / (span + missing), "solid",
                "lower", min_change=1.0,
            )  # fmt: skip
        change = np.abs(np.diff(rec.thumbs[:, side].astype(np.float32), axis=0)).mean(axis=(1, 2))
        frozen = change < 0.15 * max(_median(change), 1e-3)
        out[f"cam_{name}_repeated_pct"] = Metric(
            f"cam_{name} pictures that repeat the one before", "%", _percent(frozen), "rough", "lower",
            Samples(ts[1:], 100.0 * frozen, quantile=None), 2.0,
        )  # fmt: skip
    error = np.abs(rec.sync_err_ms)
    out["pair_error_ms"] = Metric(
        "Time difference inside a pair", "ms", _median(error), "solid" if rec.exact_time else "rough", "lower",
        Samples(ts, error), 1.0,
        note=f"95% under {np.percentile(error, 95):.0f} ms"
        + (", corrected afterwards" if rec.exact_time else "; from arrival times, so network delay is mixed in"),
    )  # fmt: skip
    return out


def picture_metrics(rec: Recording) -> dict[str, Metric]:
    out: dict[str, Metric] = {}
    for side, name in enumerate("ab"):
        cam = rec.cams[side]
        out[f"cam_{name}_brightness"] = Metric(
            f"cam_{name} brightness around the person (0-255)", "", _median(rec.brightness[:, side]), "solid", "",
            Samples(rec.ts, rec.brightness[:, side]), 10.0,
        )  # fmt: skip
        out[f"cam_{name}_sharpness"] = Metric(
            f"cam_{name} fine detail (about 0.5-0.7 in good video)", "", _median(rec.sharpness[:, side]), "rough", "higher",
            Samples(rec.ts, rec.sharpness[:, side]), 0.05,
        )  # fmt: skip
        speed = rec.ankle_px_s[:, side].ravel()
        inside = (speed >= SMEAR_SPEED_PX[0]) & (speed < SMEAR_SPEED_PX[1])
        smear = np.where(inside, rec.smear[:, side].ravel(), np.nan)
        out[f"cam_{name}_motion_detail"] = Metric(
            f"cam_{name} detail along a fast foot's path (weak hint of blur)", "", _median(smear), "rough", "higher",
            Samples(np.repeat(rec.ts, 2), smear), 0.05, note=f"{int(np.isfinite(smear).sum())} fast feet",
        )  # fmt: skip

        # Toes end 5-10 px outside their joint at 720p, so a joint this close to the edge means the foot is cut.
        margin = 0.01 * cam.height
        x, y = rec.kpts[:, side, :, 0], rec.kpts[:, side, :, 1]
        near = np.stack([x < margin, y < margin, x > cam.width - 1 - margin, y > cam.height - 1 - margin], axis=-1)
        near &= (rec.scores[:, side] >= 0.3)[..., None]
        cut = near.any(axis=(1, 2))
        feet = near[:, [*BODY_PARTS["ankles"], *BODY_PARTS["toes_heels"]]].any(axis=(1, 2))
        edges = {edge: _percent(near[:, :, i].any(axis=1)) for i, edge in enumerate(("left", "top", "right", "bottom"))}
        worst = max(edges, key=edges.__getitem__)
        out[f"cam_{name}_cut_pct"] = Metric(
            f"cam_{name}: person cut off by the picture edge", "%", _percent(cut), "solid", "lower",
            Samples(rec.ts, 100.0 * cut, quantile=None), 3.0, note=f"mostly {worst}" if edges[worst] > 0 else "",
        )  # fmt: skip
        out[f"cam_{name}_feet_cut_pct"] = Metric(
            f"cam_{name}: feet cut off", "%", _percent(feet), "solid", "lower", Samples(rec.ts, 100.0 * feet, quantile=None), 3.0
        )  # fmt: skip
    return out


def tracking_metrics(rec: Recording) -> dict[str, Metric]:
    out: dict[str, Metric] = {}
    ts = rec.ts
    speed = np.stack([true_motion(rec, j, ts).speed for j in range(26)], axis=1)

    def per_joint(joints: tuple[int, ...], values: np.ndarray, **kwargs: Any) -> Samples:
        cols = list(joints)
        return Samples(np.repeat(ts, len(cols)), values[:, cols].ravel(), speed[:, cols].ravel(), **kwargs)

    lost = 100.0 * ~rec.raw_ok
    for part, joints in BODY_PARTS.items():
        shown = _percent(rec.out_ok[:, list(joints)])
        out[f"valid_{part}_pct"] = Metric(
            f"{part.replace('_', ' and ').capitalize()} measured by both cameras", "%", 100 - float(lost[:, list(joints)].mean()),
            "solid", "higher", per_joint(joints, 100.0 - lost, quantile=None), 2.5, note=f"{shown:.1f}% after the filter",
        )  # fmt: skip

    foot_speed = speed[:, list(FEET)]
    fast = foot_speed >= FAST_MPS
    unknown = _percent(np.isnan(foot_speed))
    out["fast_feet_lost_pct"] = Metric(
        f"Feet not measured during fast motion (over {FAST_MPS:g} m/s)", "%",
        _percent(~rec.raw_ok[:, list(FEET)][fast]) if unknown < 30.0 else math.nan, "rough", "lower",
        per_joint(FEET, lost, quantile=None), 8.0, min_speed=FAST_MPS,
        note=f"{int(fast.sum())} fast foot points; speed unknown {unknown:.1f}% of the time",
    )  # fmt: skip
    centres = rec.alignment.cv_to_unity(np.stack([cam.world_position for cam in rec.cams]))
    depth = 1000.0 * np.linalg.norm(rec.raw_m[:, :, None] - centres, axis=-1)
    focal = np.array([cam.K[0, 0] for cam in rec.cams])
    accepted = np.where(rec.raw_ok, rec.reproj_px, np.nan)
    accepted_1280 = accepted * 1280 / rec.cams[0].width
    both = (rec.scores >= CONFIDENT).all(axis=1)
    every = tuple(range(26))
    out["reproj_px"] = Metric(
        "Disagreement of the cameras (reprojection)", "px", _median(accepted_1280), "solid",
        note=f"95% under {np.nanpercentile(accepted_1280, 95):.1f} px" if np.isfinite(accepted).any() else "",
    )  # fmt: skip
    out["reproj_mm"] = Metric(
        "Disagreement of the cameras at the person's distance", "mm", _median(accepted * (depth / focal).mean(axis=2)), "solid", "lower",
        per_joint(every, accepted * (depth / focal).mean(axis=2)), 1.0,
    )  # fmt: skip
    disagree = np.where(both, 100.0 * ~rec.raw_ok, np.nan)
    out["rejected_pct"] = Metric(
        "Points both cameras saw but placed differently", "%", float(np.nanmean(disagree)) if both.any() else math.nan, "solid",
        "lower", per_joint(every, disagree, quantile=None), 1.0,
    )  # fmt: skip

    bone_t, bone_error, bone_speed = [], [], []
    for near_joint, far_joint in LEG_BONES:
        length = 1000.0 * np.linalg.norm(rec.raw_m[:, near_joint] - rec.raw_m[:, far_joint], axis=1)
        bone_t.append(ts)
        bone_error.append(np.abs(length - _median(length)))
        bone_speed.append(speed[:, far_joint])
    wobble = np.concatenate(bone_error)
    out["bone_error_mm"] = Metric(
        "Leg bones look longer or shorter than they are by", "mm", _median(wobble), "solid", "lower",
        Samples(np.concatenate(bone_t), wobble, np.concatenate(bone_speed)), 5.0,
    )  # fmt: skip
    out.update(output_metrics(rec))
    return out


def output_metrics(rec: Recording) -> dict[str, Metric]:
    """Compare what the game shows at every moment (the latest result) with the zero-lag path of the raw points."""
    ts = rec.ts
    out: dict[str, Metric] = {}
    grid, latest = shown_on_grid(ts)
    fresh = grid - ts[latest] <= SHOWN_MAX_AGE_S
    columns: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for joint in FEET:
        real = true_motion(rec, joint, grid)
        usable = real.ok & fresh & rec.out_ok[latest, joint]
        behind = np.where(usable[:, None], real.pos - rec.out_m[latest, joint], np.nan)
        speed = real.speed
        lag_ms = 1000.0 * np.sum(behind * real.vel, axis=1) / np.maximum(speed, 1e-6) ** 2
        columns.append((speed, 1000.0 * np.linalg.norm(behind, axis=1), np.where(speed >= FAST_MPS, lag_ms, np.nan)))
    speed, error, lag = (np.concatenate(c) for c in zip(*columns))
    times = np.tile(grid, len(FEET))

    gone = 100.0 * ~(rec.out_ok[latest][:, BODY_PARTS["ankles"]] & fresh[:, None])
    gaps = [np.diff(ts[rec.out_ok[:, ankle]]) for ankle in BODY_PARTS["ankles"]]
    gaps = np.concatenate(gaps)
    out["feet_missing_pct"] = Metric(
        "Time a foot tracker has no fresh position", "%", float(gone.mean()), "solid", "lower",
        Samples(np.repeat(grid, 2), gone.ravel(), quantile=None), 2.0,
        note=f"{int(np.sum(gaps > 0.2))} times over 0.2 s, longest {gaps.max(initial=0.0):.1f} s",
    )  # fmt: skip
    if _percent(np.isnan(speed)) > 30.0:  # most of the path is unknown, so what is left says little
        error, lag = np.full_like(error, np.nan), np.full_like(lag, np.nan)
    out["fast_feet_error_mm"] = Metric(
        f"Shown foot is away from the real one (over {FAST_MPS:g} m/s)", "mm", _median(error[speed >= FAST_MPS]), "rough", "lower",
        Samples(times, error, speed), 10.0, note="without phone, network and computing delay", min_speed=FAST_MPS,
    )  # fmt: skip
    out["fast_feet_delay_ms"] = Metric(
        "Delay from frame rate and filter on fast feet", "ms", _median(lag), "rough", "lower", Samples(times, lag, speed), 3.0,
        min_speed=FAST_MPS,
    )  # fmt: skip

    moments = np.arange(ts[0] + 0.25, ts[-1] - 0.25, 0.25)
    rest = []
    for joint in TRACKED:
        fit = local_fit(ts, rec.out_m[:, joint], rec.out_ok[:, joint], moments, 0.25, min_samples=5, robust_m=None)
        rest.append(np.where(fit.speed < REST_MPS, 1000.0 * fit.residual, np.nan))
    jitter = np.concatenate(rest) if len(moments) else np.empty(0)
    out["rest_jitter_mm"] = Metric(
        "Jitter of hips and feet at rest", "mm", _median(jitter), "rough", "lower", Samples(np.tile(moments, len(TRACKED)), jitter),
        2.0, note="natural swaying is mostly removed",
    )  # fmt: skip
    return out


def movement_summary(rec: Recording) -> dict[str, float | None]:
    """What the feet did, to see whether two sessions contain similar movements."""
    grid, _ = shown_on_grid(rec.ts)
    paths = [true_motion(rec, ankle, grid) for ankle in BODY_PARTS["ankles"]]
    speed = np.concatenate([path.speed for path in paths])
    height = np.concatenate([path.pos[:, 1] for path in paths])
    fast = speed >= FAST_MPS
    return {
        "fast_feet_time_pct": _rounded(_percent(fast)),
        "very_fast_feet_time_pct": _rounded(_percent(speed >= 2 * FAST_MPS)),
        "fast_feet_high_pct": _rounded(_percent(height[fast] > 0.4)),  # kicks and high knees rather than steps
    }


class EpipolarFit:
    """How well tracked joints of both cameras obey the calibration, and what small correction would fit them better.

    A joint seen by one camera must lie on a known line in the other one. The distance to it needs no 3D point and no
    limit, so it still works when the calibration is so wrong that every point gets rejected. The correction has six
    numbers: rotation, direction to the second camera, and the time by which cam_b is later than assumed.
    """

    def __init__(self, rec: Recording) -> None:
        cam_a, cam_b = rec.cams
        self.focal = 0.5 * float(cam_a.K[0, 0] * 1280 / cam_a.width + cam_b.K[0, 0] * 1280 / cam_b.width)
        self.R = cam_b.R @ cam_a.R.T
        shift = (cam_b.tvec - self.R @ cam_a.tvec).reshape(3)
        self.t = shift / np.linalg.norm(shift)
        rays = [
            cv2.undistortPoints(rec.kpts[:, i].reshape(-1, 1, 2), cam.K, cam.dist).reshape(-1, 26, 2)
            for i, cam in enumerate(rec.cams)
        ]
        clocks = (rec.ts, rec.ts if rec.exact_time else rec.ts_b)
        velocity = [self._velocity(clock, ray) for clock, ray in zip(clocks, rays)]
        speed_px = [self.focal * np.linalg.norm(v, axis=2) for v in velocity]
        use = (rec.scores >= CONFIDENT).all(axis=1) & np.isfinite(speed_px[0]) & np.isfinite(speed_px[1])
        frame, _joint = np.nonzero(use)
        self.block = np.floor((rec.ts[frame] - rec.ts[0]) / BLOCK_S).astype(int)
        self.slow = np.maximum(speed_px[0], speed_px[1])[use] < 60.0
        self.a, self.b, self.b_velocity = (
            np.column_stack([v[use], np.full(len(frame), last)]) for v, last in ((rays[0], 1), (rays[1], 1), (velocity[1], 0))
        )

    @staticmethod
    def _velocity(clock: np.ndarray, rays: np.ndarray) -> np.ndarray:
        out = np.full_like(rays, np.nan)
        span = clock[2:] - clock[:-2]
        good = (span > 0.0) & (span < 0.2)
        out[1:-1][good] = (rays[2:] - rays[:-2])[good] / span[good][:, None, None]
        return out

    def distance_px(self, params: np.ndarray, pick: np.ndarray) -> np.ndarray:
        """Signed distance from the epipolar line, averaged over both pictures."""
        a, b = self.a[pick], self.b[pick] - params[5] * self.b_velocity[pick]
        rotation = cv2.Rodrigues(params[:3])[0] @ self.R
        side = np.linalg.svd(self.t[None])[2][1:]
        t = self.t + params[3:5] @ side
        skew = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
        lines_b = a @ (skew @ rotation).T
        lines_a = b @ (skew @ rotation)
        norm = np.sqrt(0.5 * (np.sum(lines_b[:, :2] ** 2, axis=1) + np.sum(lines_a[:, :2] ** 2, axis=1)))
        return self.focal * np.sum(b * lines_b, axis=1) / np.maximum(norm, 1e-9)

    def solve(self, pick: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Robust Gauss-Newton; also returns the weighted normal equations' inputs at the solution."""
        params = np.zeros(6)
        step = np.array([1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-3])
        for _ in range(12):
            error = self.distance_px(params, pick)
            scale = max(2.0, 1.5 * float(np.median(np.abs(error))))
            root_weight = 1.0 / np.sqrt(1.0 + (error / scale) ** 2)
            jac = np.stack([(self.distance_px(params + d, pick) - error) / s for d, s in zip(np.diag(step), step)], axis=1)
            jw, ew = jac * root_weight[:, None], error * root_weight
            params = params - np.linalg.solve(jw.T @ jw + np.eye(6), jw.T @ ew)
        return params, jw, ew

    def metrics(self) -> dict[str, Metric]:
        nan = math.nan
        out = {
            "epipolar_px": Metric("Joints off their epipolar line, slow motion", "px", nan, "solid", "lower", min_change=0.5),
            "epipolar_refit_px": Metric("The same if the camera positions were corrected", "px", nan, "rough"),
            "camera_time_offset_ms": Metric("cam_b later than assumed, seen in the movement", "ms", nan, "rough"),
        }
        index = np.arange(len(self.a))
        if self.slow.sum() < 300:
            return out
        rng = np.random.default_rng(0)
        chosen = np.sort(rng.choice(index, min(len(index), 20000), replace=False))
        nothing = np.zeros(6)
        slow = index[self.slow]
        error = np.abs(self.distance_px(nothing, slow))
        out["epipolar_px"].value = _median(error)
        out["epipolar_px"].samples = Samples(self.block[slow] * BLOCK_S, error)

        # Fitted on one part and checked on the other, so that a better value is not just fitted noise.
        corrected = []
        for half in (0, 1):
            of_half = (self.block // 2) % 2 == half
            train = chosen[~of_half[chosen]]
            if len(train) > 300 and of_half[slow].any():
                params = self.solve(train)[0]
                corrected.append(np.abs(self.distance_px(params * [1, 1, 1, 1, 1, 0], slow[of_half[slow]])))
        if len(corrected) == 2:
            out["epipolar_refit_px"].value = _median(np.concatenate(corrected))

        params, jw, ew = self.solve(chosen)
        blocks = np.unique(self.block[chosen])
        offsets = 1000.0 * np.array([params[5]])
        out["camera_time_offset_ms"].value = float(offsets[0])
        if len(blocks) >= MIN_BLOCKS:
            of_block = [self.block[chosen] == b for b in blocks]
            left = np.array([jw[m].T @ jw[m] for m in of_block])
            right = np.array([jw[m].T @ ew[m] for m in of_block])
            copies = []
            for _ in range(N_BOOT):
                times = rng.multinomial(len(blocks), np.full(len(blocks), 1.0 / len(blocks)))
                delta = np.linalg.solve(np.tensordot(times, left, 1) + np.eye(6), np.tensordot(times, right, 1))
                copies.append(1000.0 * (params[5] - delta[5]))
            low, high = np.percentile(copies, (2.5, 97.5))
            out["camera_time_offset_ms"].note = f"95% range {low:+.0f} to {high:+.0f} ms"
        return out



def all_metrics(rec: Recording) -> dict[str, Metric]:
    return {**timing_metrics(rec), **picture_metrics(rec), **tracking_metrics(rec), **EpipolarFit(rec).metrics()}


# ---------------------------------------------------------------------------------------------------------------------
# Verdict for one session
# ---------------------------------------------------------------------------------------------------------------------

GOOD, USABLE, BAD = "GOOD", "USABLE, WITH PROBLEMS", "BAD"
MIN_COMPARE_S = 40.0  # shorter takes gave false winners between pieces of one recording

# (metric, "above" / "below", worth fixing, spoils the recording, what it means). Set from the recordings of 2026-12-25:
# normal ones stay clear of the first limit, the one with a broken calibration is far beyond the second.
LIMITS: tuple[tuple[str, str, float, float, str], ...] = (
    ("rejected_pct", "above", 5.0, 20.0, "The cameras often place a joint differently: check calibration and time offset"),
    ("valid_ankles_pct", "below", 95.0, 85.0, "Ankles are often not measured by both cameras"),
    ("feet_missing_pct", "above", 1.0, 5.0, "Foot trackers disappear"),
    ("fast_feet_lost_pct", "above", 15.0, 40.0, "Feet are lost during fast motion"),
    ("frozen_time_pct", "above", 2.0, 10.0, "The picture stream stalls"),
    ("cam_a_lost_pct", "above", 2.0, 15.0, "cam_a frames get lost on the way: use USB or better Wi-Fi"),
    ("cam_b_lost_pct", "above", 2.0, 15.0, "cam_b frames get lost on the way: use USB or better Wi-Fi"),
    ("cam_a_feet_cut_pct", "above", 3.0, 15.0, "cam_a does not see the whole feet: tilt it or step back"),
    ("cam_b_feet_cut_pct", "above", 3.0, 15.0, "cam_b does not see the whole feet: tilt it or step back"),
    ("cam_a_cut_pct", "above", 10.0, 50.0, "The person does not fit into the picture of cam_a"),
    ("cam_b_cut_pct", "above", 10.0, 50.0, "The person does not fit into the picture of cam_b"),
    ("cam_a_brightness", "below", 35.0, 12.0, "cam_a is dark"),
    ("cam_b_brightness", "below", 35.0, 12.0, "cam_b is dark"),
    ("cam_a_sharpness", "below", 0.50, 0.35, "cam_a is out of focus or blurred"),
    ("cam_b_sharpness", "below", 0.50, 0.35, "cam_b is out of focus or blurred"),
    ("cam_a_repeated_pct", "above", 5.0, 40.0, "cam_a sends the same picture twice, so its real rate is lower"),
    ("cam_b_repeated_pct", "above", 5.0, 40.0, "cam_b sends the same picture twice, so its real rate is lower"),
    ("rest_jitter_mm", "above", 5.0, 15.0, "Trackers shake while standing still"),
)  # fmt: skip


def _format(value: float, unit: str) -> str:
    if not math.isfinite(value):
        return "no data"
    digits = 0 if abs(value) >= 100 else 2 if not unit and abs(value) < 10 else 1
    return f"{value:.{digits}f}{'' if unit in ('', '%') else ' '}{unit}"


def findings(rec: Recording, metrics: dict[str, Metric]) -> tuple[str, list[tuple[int, str]]]:
    """Overall grade and the problems, worst first. Level 2 spoils the recording, 1 is worth fixing, 0 is a remark."""
    found: list[tuple[int, str]] = []
    off, refit = metrics["epipolar_px"].value, metrics["epipolar_refit_px"].value
    if off > 8.0:
        text = f"Calibration does not match the cameras: joints are {off:.1f} px off their line (normal: 2-5 px)."
        if refit < 0.5 * off:
            text += f" Corrected camera positions would give {refit:.1f} px, so a camera was moved, swapped or badly calibrated."
        found.append((2, text + " Calibrate stereo again."))
    elif off > 5.5:
        found.append((1, f"Calibration has drifted: joints are {off:.1f} px off their line (normal: 2-5 px)."))
    elif refit < 0.6 * off and off > 3.0:
        found.append(
            (0, f"Corrected camera positions would bring joints from {off:.1f} to {refit:.1f} px off their line. A new stereo "
                "calibration may help a little; part of it can be the network placing joints differently from two sides.")
        )  # fmt: skip
    elif not math.isfinite(off):
        found.append((1, "Calibration could not be checked: too few calm moments with the person in both pictures."))

    for key, side, fix, spoiled, meaning in LIMITS:
        metric = metrics.get(key)
        if metric is None or not math.isfinite(metric.value):
            continue
        value, sign = metric.value, 1.0 if side == "above" else -1.0
        level = 2 if sign * value > sign * spoiled else 1 if sign * value > sign * fix else 0
        if level:
            found.append((level, f"{meaning} ({metric.label}: {_format(value, metric.unit)})."))

    unused = metrics.get("cam_a_unused_pct")
    if unused is not None and unused.value > 20.0 and metrics["cam_a_fps"].value < 35.0:
        found.append((1, f"The PC skipped or lost {unused.value:.0f}% of the cam_a frames, although the camera is slow enough."))
    dropped, written = (int(rec.meta.get(key, 0)) for key in ("frames_dropped", "frames_written"))
    if dropped > 0.01 * written:
        found.append((1, f"The recorder skipped {dropped} of {dropped + written} pairs, so live tracking was better than this."))

    offset = metrics["camera_time_offset_ms"]
    if abs(offset.value) > 8.0 and off <= 8.0:
        advice = "" if rec.exact_time else f" Try --cam-a-delay-ms {float(rec.meta.get('cam_a_delay_ms', 0.0)) - offset.value:.0f}."
        found.append((1, f"cam_b runs {offset.value:+.0f} ms against cam_a, seen in the movement ({offset.note}).{advice}"))
    fast = metrics["fast_feet_error_mm"].samples
    if fast is None or (estimate := fast.estimate(FAST_MPS)) is None or estimate.blocks < MIN_BLOCKS:
        found.append((0, "Too little fast foot motion here to judge kicks and steps."))
    found.extend((0, text) for text in rec.warnings)
    found.sort(key=lambda item: -item[0])
    worst = max((level for level, _ in found), default=0)
    return (GOOD, USABLE, BAD)[worst], found


def camera_settings(rec: Recording) -> dict[str, dict[str, Any]]:
    """Requested TwinCam settings; the phone address stays out of the report."""
    out: dict[str, dict[str, Any]] = {}
    for side in "ab":
        source = rec.meta.get(f"cam_{side}_source")
        out[f"cam_{side}"] = {"size": f"{rec.meta.get(f'width_{side}')}x{rec.meta.get(f'height_{side}')}"}
        if is_twincam_url(source):
            config = parse_twincam_url(str(source))[2]
            out[f"cam_{side}"] |= {k: config[k] for k in ("fps", "iso", "zoom")} | {"exposure_ms": config["exposure_ns"] / 1e6}
    return out


def _rounded(value: float) -> float | None:
    return round(float(value), 4) if math.isfinite(value) else None


def session_report(rec: Recording) -> tuple[dict[str, Any], dict[str, Metric]]:
    """JSON-ready report and the metrics it came from (needed to compare two sessions)."""
    window = person_window(rec)
    whole_s = float(rec.ts[-1] - rec.ts[0])
    part = trimmed(rec, window)
    seconds = float(part.ts[-1] - part.ts[0]) if len(part.ts) else 0.0
    report: dict[str, Any] = {
        "session": rec.name,
        "seconds": round(whole_s, 1),
        "seconds_with_person": round(seconds, 1),
        "frame_pairs": len(part.ts),
        "exact_timestamps": rec.exact_time,
        "cameras": camera_settings(rec),
    }
    if seconds < 5.0:
        text = f"A person is in both pictures for only {seconds:.1f} s of {whole_s:.1f} s; nothing can be measured."
        return report | {"verdict": BAD, "findings": [{"level": 2, "text": text}], "metrics": {}}, {}
    metrics = all_metrics(part)
    verdict, found = findings(part, metrics)
    report |= {
        "verdict": verdict, "findings": [{"level": level, "text": text} for level, text in found],
        "movement": movement_summary(part), "metrics": {},
    }  # fmt: skip
    for key, metric in metrics.items():
        entry: dict[str, Any] = {
            "label": metric.label, "value": _rounded(metric.value), "unit": metric.unit, "trust": metric.trust,
        }  # fmt: skip
        if metric.note:
            entry["note"] = metric.note
        if metric.samples is not None:
            overall = metric.samples.estimate()
            if overall is not None and (interval := overall.interval()) is not None and metric.samples.speed is None:
                entry["range95"] = [_rounded(v) for v in interval]
            if metric.samples.speed is not None:
                entry["by_speed_mps"] = [
                    {
                        "from": low, "to": high if math.isfinite(high) else None, "value": _rounded(est.value), "samples": est.count,
                        "range95": [_rounded(v) for v in est.interval()] if est.interval() else None,
                    }
                    for low, high in zip(SPEED_EDGES, SPEED_EDGES[1:])
                    if (est := metric.samples.estimate(low, high)) is not None
                ]  # fmt: skip
        report["metrics"][key] = entry
    return report, metrics


# ---------------------------------------------------------------------------------------------------------------------
# Comparison of two sessions
# ---------------------------------------------------------------------------------------------------------------------

TRACKING_KEYS: tuple[str, ...] = (
    "fast_feet_error_mm", "fast_feet_delay_ms", "fast_feet_lost_pct", "valid_ankles_pct", "valid_toes_heels_pct", "valid_knees_pct",
    "feet_missing_pct", "rest_jitter_mm", "bone_error_mm",
)  # fmt: skip
CAUSE_KEYS: tuple[str, ...] = (
    "rate_hz", "frozen_time_pct", "pair_error_ms", "cam_a_brightness", "cam_b_brightness", "cam_a_sharpness", "cam_b_sharpness",
    "cam_a_motion_detail", "cam_b_motion_detail", "cam_a_feet_cut_pct", "cam_b_feet_cut_pct", "reproj_mm", "rejected_pct",
    "epipolar_px",
)  # fmt: skip


def compare_metric(first: Metric, second: Metric) -> dict[str, Any]:
    """Second minus first, averaged over the speed ranges both sessions contain with the same weights for both."""
    result: dict[str, Any] = {"label": first.label, "unit": first.unit, "trust": first.trust, "result": "not enough data"}
    if first.samples is None or second.samples is None:
        if math.isfinite(first.value) and math.isfinite(second.value):
            change = second.value - first.value
            result |= {"first": _rounded(first.value), "second": _rounded(second.value), "change": _rounded(change)}
            result["result"] = _judge(first, change, change, change)
        return result

    matched = first.samples.speed is not None
    ranges = [r for r in zip(SPEED_EDGES, SPEED_EDGES[1:]) if r[0] >= first.min_speed] if matched else [(0.0, math.inf)]
    pairs, used = [], []
    for low, high in ranges:
        one, two = first.samples.estimate(low, high, seed=1), second.samples.estimate(low, high, seed=2)
        if one is not None and two is not None and min(one.blocks, two.blocks) >= MIN_BLOCKS:
            pairs.append((one, two))
            used.append(
                {
                    "from": low, "to": high if math.isfinite(high) else None,
                    "first": _rounded(one.value), "second": _rounded(two.value),
                }
            )  # fmt: skip
    if not pairs:
        return result
    totals = [sum(pair[i].count for pair in pairs) for i in (0, 1)]
    weights = np.array([min(one.count / totals[0], two.count / totals[1]) for one, two in pairs])
    weights /= weights.sum()
    values = [float(sum(w * pair[i].value for w, pair in zip(weights, pairs))) for i in (0, 1)]
    copies = sum(w * (two.copies - one.copies) for w, (one, two) in zip(weights, pairs))
    low, high = (float(v) for v in np.percentile(copies, (2.5, 97.5)))
    result |= {
        "first": _rounded(values[0]), "second": _rounded(values[1]), "change": _rounded(values[1] - values[0]),
        "range95": [_rounded(low), _rounded(high)], "result": _judge(first, values[1] - values[0], low, high),
    }  # fmt: skip
    if matched:
        result["by_speed_mps"] = used
    return result


def _judge(metric: Metric, change: float, low: float, high: float) -> str:
    small = metric.min_change
    if -small < low and high < small:
        return "same"
    if low <= 0.0 <= high or abs(change) < small:
        return "unclear"
    if not metric.better:
        return "different"
    return "second" if (change > 0) == (metric.better == "higher") else "first"


def compare_sessions(
    first: tuple[dict[str, Any], dict[str, Metric]], second: tuple[dict[str, Any], dict[str, Metric]],
    recordings: tuple[Recording, Recording],
) -> dict[str, Any]:  # fmt: skip
    (report_a, metrics_a), (report_b, metrics_b) = first, second
    rows = {
        key: compare_metric(metrics_a[key], metrics_b[key])
        for key in (*TRACKING_KEYS, *CAUSE_KEYS)
        if key in metrics_a and key in metrics_b
    }
    cautions = []
    for report in (report_a, report_b):
        if report["verdict"] == BAD:
            cautions.append(f"{report['session']} is spoiled by the problems marked [!!] above.")
    same_calibration = all(
        a.R.shape == b.R.shape and np.allclose(a.R, b.R) and np.allclose(a.tvec, b.tvec) and np.allclose(a.K, b.K)
        for a, b in zip(recordings[0].cams, recordings[1].cams)
    )
    if not same_calibration:
        cautions.append(
            "The sessions use different calibrations. Camera disagreement, bone length error and epipolar error also depend "
            "on that, not only on the frame rate."
        )
    if report_a["cameras"] != report_b["cameras"]:
        cautions.append(f"Camera settings differ: {report_a['cameras']} against {report_b['cameras']}.")
    moves_differ = False
    moves_a, moves_b = report_a.get("movement"), report_b.get("movement")
    if moves_a and moves_b:
        shares = sorted((moves_a["fast_feet_time_pct"] or 0.0, moves_b["fast_feet_time_pct"] or 0.0))
        high_a, high_b = moves_a["fast_feet_high_pct"], moves_b["fast_feet_high_pct"]
        if shares[1] > 1.7 * shares[0] or high_a is None or high_b is None or abs(high_a - high_b) > 20.0:
            moves_differ = True
            cautions.append(
                "The movements were not alike: feet were fast "
                f"{moves_a['fast_feet_time_pct']:.0f}% and {moves_b['fast_feet_time_pct']:.0f}% of the time, and "
                f"{high_a or 0:.0f}% and {high_b or 0:.0f}% of that above 0.4 m. Kicks are harder than steps at the same speed, so "
                "record the same exercises before deciding."
            )
    short = [r["session"] for r in (report_a, report_b) if r["seconds_with_person"] < MIN_COMPARE_S]
    if short:
        cautions.append(f"Less than {MIN_COMPARE_S:g} s with a person in {' and '.join(short)}: chance alone can name a winner.")
    wins = {side: [rows[k]["label"] for k in TRACKING_KEYS if k in rows and rows[k]["result"] == side] for side in ("first", "second")}
    names = {"first": report_a["session"], "second": report_b["session"]}
    if any(report["verdict"] == BAD for report in (report_a, report_b)):
        conclusion = "Cannot decide: one of the sessions is spoiled."
    elif (moves_differ or short) and (wins["first"] or wins["second"]):
        reason = "the movements were not alike" if moves_differ else "the recordings are too short"
        better = " and ".join(f"{names[side]} in {len(wins[side])}" for side in wins if wins[side])
        conclusion = (
            f"Not decided: of {len(TRACKING_KEYS)} tracking numbers {better} came out better, but {reason}. "
            "Record the same exercises for longer before deciding."
        )
    elif wins["first"] and wins["second"]:
        conclusion = "Trade-off: each session is better in something, see below."
    elif wins["first"] or wins["second"]:
        side = "first" if wins["first"] else "second"
        conclusion = f"{names[side]} tracks better: {len(wins[side])} of {len(TRACKING_KEYS)} tracking numbers, none worse."
    else:
        conclusion = "No proven difference in tracking. Record longer or repeat the movements more often to see a smaller one."
    return {"first": names["first"], "second": names["second"], "conclusion": conclusion, "cautions": cautions, "metrics": rows}


# ---------------------------------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------------------------------

PRINTED_KEYS: tuple[str, ...] = (
    "rate_hz", "frozen_time_pct", "pair_error_ms", "cam_a_lost_pct", "cam_b_lost_pct",
    "valid_torso_pct", "valid_knees_pct", "valid_ankles_pct", "valid_toes_heels_pct", "feet_missing_pct",
    "fast_feet_lost_pct", "fast_feet_error_mm", "fast_feet_delay_ms", "rest_jitter_mm", "bone_error_mm", "reproj_px",
    "epipolar_px", "epipolar_refit_px", "camera_time_offset_ms",
    "cam_a_feet_cut_pct", "cam_b_feet_cut_pct", "cam_a_brightness", "cam_b_brightness", "cam_a_motion_detail",
    "cam_b_motion_detail",
)  # fmt: skip

TRUST_TEXT = """solid = counted or measured directly in the recording.
rough = estimated from the tracker's own points; good for comparing sessions, not as an absolute accuracy.
Not measurable from a recording: delay of the phone, network and computing, and a wrong overall scale.
A camera turned sideways by under about 1 degree hardly shows in the epipolar error."""


def print_report(report: dict[str, Any], metrics: dict[str, Metric]) -> None:
    print(f"\n=== {report['session']}: {report['verdict']} ===")
    print(f"{report['seconds_with_person']:g} s with a person in both pictures, {report['frame_pairs']} frame pairs.")
    marks = {2: "[!!]", 1: "[!] ", 0: "[i] "}
    for item in report["findings"]:
        print(f"  {marks[item['level']]} {item['text']}")
    if not report["findings"]:
        print("  No problems found.")
    if metrics:
        print()
    for key in PRINTED_KEYS:
        if key in metrics:
            m = metrics[key]
            print(f"  {m.trust:5s}  {m.label:58s} {_format(m.value, m.unit):>10s}{'   (' + m.note + ')' if m.note else ''}")


def print_comparison(result: dict[str, Any]) -> None:
    print(f"\n=== {result['first']} (first) against {result['second']} (second) ===")
    print(result["conclusion"])
    for text in result["cautions"]:
        print(f"  [!]  {text}")
    words = {"first": "first is better", "second": "second is better", "same": "about the same", "unclear": "no clear difference"}
    for title, keys in (("Tracking, at equal joint speeds:", TRACKING_KEYS), ("Possible causes:", CAUSE_KEYS)):
        print(f"\n  {title}")
        for key in keys:
            row = result["metrics"].get(key)
            if row is None:
                continue
            if "first" not in row:
                print(f"  {row['trust']:5s}  {row['label']:58s} not enough data")
                continue
            span = f" ({row['range95'][0]:+.2g} to {row['range95'][1]:+.2g})" if "range95" in row else ""
            unit = row["unit"]
            print(
                f"  {row['trust']:5s}  {row['label']:58s} {_format(row['first'], unit):>10s} -> {_format(row['second'], unit):>10s}"
                f"  {words.get(row['result'], row['result'])}{span}"
            )
            if key == "fast_feet_error_mm":
                for part in row["by_speed_mps"]:
                    reach = f"{part['from']:g} to {part['to']:g} m/s" if part["to"] else f"over {part['from']:g} m/s"
                    print(f"{'':12s}{reach:55s} {_format(part['first'], unit):>10s} -> {_format(part['second'], unit):>10s}")
    print("\n  In brackets: 95% range of the change. It covers chance within these recordings.")
    print("  Record the same exercises both times: other exercises alone changed the shown foot error by up to 14 mm and the")
    print("  share of lost fast feet by up to 14 points between pieces of one recording.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Report the quality of a recorded session, or compare two sessions.")
    parser.add_argument("sessions", type=Path, nargs="+", metavar="SESSION", help="One or two session folders (--record-video-dir)")
    parser.add_argument("--out", type=Path, default=None, help="JSON file (default: stage2_out/report_<session names>.json)")
    parser.add_argument("--seconds", type=float, default=0.0, help="Use only the first part of each session; 0 = all (default: 0)")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow running without a GPU (slow)")
    args = parser.parse_args(argv)
    if len(args.sessions) > 2:
        parser.error("give one or two sessions")
    if args.out is None:
        args.out = Path("stage2_out") / f"report_{'_vs_'.join(s.resolve().name for s in args.sessions)}.json"
    return args


def main(argv: list[str] | None = None, make_tracker: Callable[[argparse.Namespace], Any] = load_tracker) -> int:
    args = parse_args(argv)
    cfg = parse_stage2_args([*TRACKING_ARGS, *(["--allow-cpu"] if args.allow_cpu else [])])
    recordings, results = [], []
    try:
        tracker = make_tracker(cfg)
        for session in args.sessions:
            rec = replay_session(session, cfg, tracker, args.seconds)
            recordings.append(rec)
            results.append(session_report(rec))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[report] ERROR: {exc}", file=sys.stderr)
        return 1
    payload: dict[str, Any] = {"trust": TRUST_TEXT, "sessions": [report for report, _ in results]}
    for result in results:
        print_report(*result)
    if len(results) == 2:
        payload["comparison"] = compare_sessions(results[0], results[1], (recordings[0], recordings[1]))
        print_comparison(payload["comparison"])
    print(f"\n{TRUST_TEXT}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nAll numbers: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
