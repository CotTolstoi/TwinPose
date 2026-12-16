"""Real-time telemetry accumulation and stage1_summary.json reporting."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import BONE_PAIRS, FBT_JOINT_INDICES, TriangulationResult


def _summarize_ms(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0, "min": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
    }


class Stage1Telemetry:
    """Collects Stage 1 throughput, latency, reprojection, and bone stability metrics."""

    def __init__(self, active_providers: dict[str, list[str]], config: dict[str, Any]) -> None:
        self.active_providers = active_providers
        self.config = dict(config)
        self.start_wall_ts = time.perf_counter()
        self.frame_timestamps: list[float] = []
        self.sync_ms: list[float] = []
        self.sync_err_ms: list[float] = []
        self.infer_a_ms: list[float] = []
        self.infer_b_ms: list[float] = []
        self.dlt_ms: list[float] = []
        self.reproj_errors_px: list[float] = []

        self.sync_misses = 0
        self.cam_a_cache_hits = 0
        self.total_frames_processed = 0

        self.fbt_valid_counts: dict[str, int] = {name: 0 for name in FBT_JOINT_INDICES}
        self.bone_lengths_mm: dict[str, list[float]] = {name: [] for name in BONE_PAIRS}

        self.latest_hz = 0.0
        self.latest_reproj_median_px = float("nan")
        self.latest_bones_mm: dict[str, float] = {name: float("nan") for name in BONE_PAIRS}

    def record_sync_miss(self) -> None:
        self.sync_misses += 1

    def record_frame(
        self,
        ts: float,
        sync_ms: float,
        sync_err_ms: float,
        infer_a_ms: float,
        infer_b_ms: float,
        dlt_ms: float,
        cam_a_cached: bool,
        tri: TriangulationResult,
    ) -> None:
        self.total_frames_processed += 1
        if cam_a_cached:
            self.cam_a_cache_hits += 1

        self.frame_timestamps.append(ts)
        self.sync_ms.append(sync_ms)
        self.sync_err_ms.append(sync_err_ms)
        self.infer_a_ms.append(infer_a_ms)
        self.infer_b_ms.append(infer_b_ms)
        self.dlt_ms.append(dlt_ms)

        if len(self.frame_timestamps) >= 2:
            window_start = max(0, len(self.frame_timestamps) - 31)
            span = self.frame_timestamps[-1] - self.frame_timestamps[window_start]
            count = (len(self.frame_timestamps) - 1) - window_start
            if span > 0.0:
                self.latest_hz = count / span

        valid_errs = tri.reproj_err_px[tri.valid]
        if valid_errs.size > 0:
            self.reproj_errors_px.extend(float(v) for v in valid_errs)
            self.latest_reproj_median_px = float(np.median(valid_errs))
        else:
            self.latest_reproj_median_px = float("nan")

        for name, idx in FBT_JOINT_INDICES.items():
            if idx < tri.valid.shape[0] and bool(tri.valid[idx]):
                self.fbt_valid_counts[name] += 1

        for bone_name, (idx_a, idx_b) in BONE_PAIRS.items():
            if (
                idx_a < tri.valid.shape[0]
                and idx_b < tri.valid.shape[0]
                and bool(tri.valid[idx_a])
                and bool(tri.valid[idx_b])
            ):
                length_mm = float(np.linalg.norm(tri.points_3d[idx_a] - tri.points_3d[idx_b]))
                self.bone_lengths_mm[bone_name].append(length_mm)
                self.latest_bones_mm[bone_name] = length_mm
            else:
                self.latest_bones_mm[bone_name] = float("nan")

    def build_summary(self) -> dict[str, Any]:
        end_wall_ts = time.perf_counter()
        elapsed_s = max(0.0, end_wall_ts - self.start_wall_ts)

        deltas_ms: list[float] = []
        effective_hz = 0.0
        if len(self.frame_timestamps) >= 2:
            deltas_ms = [
                (self.frame_timestamps[i] - self.frame_timestamps[i - 1]) * 1000.0
                for i in range(1, len(self.frame_timestamps))
            ]
            span = self.frame_timestamps[-1] - self.frame_timestamps[0]
            if span > 0.0:
                effective_hz = (len(self.frame_timestamps) - 1) / span

        delta_summary = _summarize_ms(deltas_ms)
        delta_summary["stalls_gt_100ms"] = sum(1 for d in deltas_ms if d > 100.0)

        if self.reproj_errors_px:
            rep_arr = np.asarray(self.reproj_errors_px, dtype=np.float64)
            reproj_summary = {
                "sample_count": int(rep_arr.size),
                "median_px": round(float(np.median(rep_arr)), 3),
                "p95_px": round(float(np.percentile(rep_arr, 95)), 3),
                "mean_px": round(float(np.mean(rep_arr)), 3),
            }
        else:
            reproj_summary = {
                "sample_count": 0,
                "median_px": None,
                "p95_px": None,
                "mean_px": None,
            }

        n_frames = max(1, self.total_frames_processed)
        fbt_valid_rates = {
            name: round(count / n_frames, 4) if self.total_frames_processed > 0 else 0.0
            for name, count in self.fbt_valid_counts.items()
        }

        bone_stats: dict[str, dict[str, float | int | None]] = {}
        for bone_name, vals in self.bone_lengths_mm.items():
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                bone_stats[bone_name] = {
                    "count": int(arr.size),
                    "mean_mm": round(float(np.mean(arr)), 2),
                    "std_mm": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 2),
                }
            else:
                bone_stats[bone_name] = {"count": 0, "mean_mm": None, "std_mm": None}

        return {
            "active_providers": self.active_providers,
            "config": self.config,
            "elapsed_s": round(elapsed_s, 3),
            "frames_processed": self.total_frames_processed,
            "sync_misses": self.sync_misses,
            "cam_a_cache_hits": self.cam_a_cache_hits,
            "effective_3d_hz": round(effective_hz, 2),
            "inter_frame_delta_ms": delta_summary,
            "stage_medians_ms": {
                "sync_ms": round(float(np.median(self.sync_ms)), 3) if self.sync_ms else 0.0,
                "infer_a_ms": round(float(np.median(self.infer_a_ms)), 3) if self.infer_a_ms else 0.0,
                "infer_b_ms": round(float(np.median(self.infer_b_ms)), 3) if self.infer_b_ms else 0.0,
                "dlt_ms": round(float(np.median(self.dlt_ms)), 3) if self.dlt_ms else 0.0,
                "abs_sync_err_ms": (
                    round(float(np.median(np.abs(self.sync_err_ms))), 3) if self.sync_err_ms else 0.0
                ),
            },
            "reprojection_error_px": reproj_summary,
            "fbt_joint_valid_rates": fbt_valid_rates,
            "bone_length_stability_mm": bone_stats,
        }

    def save_json(self, out_dir: str | Path) -> Path:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        summary_file = out_path / "stage1_summary.json"
        summary_file.write_text(json.dumps(self.build_summary(), indent=2), encoding="utf-8")
        return summary_file
