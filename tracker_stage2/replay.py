"""Lightweight compressed record/replay for raw triangulated 3D keypoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass(slots=True)
class RecordedFrame:
    """Single recorded triangulated skeleton frame in OpenCV world mm."""

    ts: float
    points_3d_cv_mm: np.ndarray
    valid: np.ndarray
    reproj_err_px: np.ndarray
    sync_err_ms: float


class RawStreamRecorder:
    """Records triangulated OpenCV-space 3D keypoints to compressed .npz."""

    def __init__(self) -> None:
        self._timestamps: list[float] = []
        self._points: list[np.ndarray] = []
        self._valid: list[np.ndarray] = []
        self._reproj: list[np.ndarray] = []
        self._sync_errs: list[float] = []

    def append(
        self,
        ts: float,
        points_3d_cv_mm: np.ndarray,
        valid: np.ndarray,
        reproj_err_px: np.ndarray,
        sync_err_ms: float = 0.0,
    ) -> None:
        self._timestamps.append(float(ts))
        self._points.append(np.asarray(points_3d_cv_mm, dtype=np.float32).reshape(26, 3).copy())
        self._valid.append(np.asarray(valid, dtype=bool).reshape(26).copy())
        self._reproj.append(np.asarray(reproj_err_px, dtype=np.float32).reshape(26).copy())
        self._sync_errs.append(float(sync_err_ms))

    def __len__(self) -> int:
        return len(self._timestamps)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if self._timestamps:
            ts_arr = np.asarray(self._timestamps, dtype=np.float64)
            pts_arr = np.stack(self._points, axis=0)
            val_arr = np.stack(self._valid, axis=0)
            rep_arr = np.stack(self._reproj, axis=0)
            sync_arr = np.asarray(self._sync_errs, dtype=np.float32)
        else:
            ts_arr = np.zeros((0,), dtype=np.float64)
            pts_arr = np.zeros((0, 26, 3), dtype=np.float32)
            val_arr = np.zeros((0, 26), dtype=bool)
            rep_arr = np.zeros((0, 26), dtype=np.float32)
            sync_arr = np.zeros((0,), dtype=np.float32)

        np.savez_compressed(
            target,
            timestamps=ts_arr,
            points_3d_cv_mm=pts_arr,
            valid=val_arr,
            reproj_err_px=rep_arr,
            sync_err_ms=sync_arr,
        )
        return target


class RawStreamReplayer:
    """Loads a recorded .npz stream for deterministic offline Stage 2 replay."""

    def __init__(self, path: str | Path) -> None:
        src = Path(path)
        if not src.is_file():
            raise FileNotFoundError(f"Replay file not found: {src}")
        with np.load(src, allow_pickle=False) as data:
            self.timestamps = np.asarray(data["timestamps"], dtype=np.float64)
            self.points_3d_cv_mm = np.asarray(data["points_3d_cv_mm"], dtype=np.float64)
            self.valid = np.asarray(data["valid"], dtype=bool)
            self.reproj_err_px = np.asarray(data["reproj_err_px"], dtype=np.float64)
            self.sync_err_ms = np.asarray(data["sync_err_ms"], dtype=np.float64)

    def __len__(self) -> int:
        return int(self.timestamps.shape[0])

    def __iter__(self) -> Iterator[RecordedFrame]:
        for i in range(len(self)):
            yield RecordedFrame(
                ts=float(self.timestamps[i]),
                points_3d_cv_mm=self.points_3d_cv_mm[i],
                valid=self.valid[i],
                reproj_err_px=self.reproj_err_px[i],
                sync_err_ms=float(self.sync_err_ms[i]),
            )
