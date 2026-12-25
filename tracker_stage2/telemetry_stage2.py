"""Real-time Stage 2 telemetry accumulation and stage2_summary.json reporting."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from tracker_stage1.calibration import BONE_PAIRS
from .rig import TrackerPose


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


def _summarize_bones(bone_dict: dict[str, list[float]]) -> dict[str, dict[str, float | int | None]]:
    out: dict[str, dict[str, float | int | None]] = {}
    for bname, vals in bone_dict.items():
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            out[bname] = {
                "count": int(arr.size),
                "mean_mm": round(float(np.mean(arr)), 2),
                "std_mm": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 2),
            }
        else:
            out[bname] = {"count": 0, "mean_mm": None, "std_mm": None}
    return out


class Stage2Telemetry:
    """Collects Stage 2 sync, ROI, latency, bone stability, and OSC metrics."""

    ALL_TRACKER_IDS = ("1", "2", "3", "4", "5", "6", "7", "8", "head")

    def __init__(
        self,
        active_providers: dict[str, list[str]],
        config: dict[str, Any],
        sync_mode: str = "fresh_a",
    ) -> None:
        self.active_providers = active_providers
        self.config = dict(config)
        self.sync_mode = str(sync_mode)
        self.start_wall_ts = time.perf_counter()

        self.frame_timestamps: list[float] = []
        self.osc_timestamps: list[float] = []
        self.sync_ms: list[float] = []
        self.sync_err_ms: list[float] = []
        self.infer_a_ms: list[float] = []
        self.infer_b_ms: list[float] = []
        self.dlt_ms: list[float] = []
        self.filter_rig_osc_ms: list[float] = []
        self.reproj_errors_px: list[float] = []
        self.frame_age_ms: list[float] = []  # live only: cam_a frame timestamp -> poses sent
        self.frame_age_from = "arrival"  # what that timestamp is: "capture" (TwinCam) or "arrival" on the PC
        self.cam_a_frames_skipped: int | None = None

        self.sync_misses = 0
        self.cam_a_cache_hits = 0
        self.total_frames_processed = 0
        self.rejected_outliers_total = 0
        self.held_joints_total = 0
        self.gestures_triggered: dict[str, int] = {}

        self.raw_bones_mm: dict[str, list[float]] = {name: [] for name in BONE_PAIRS}
        self.filt_bones_mm: dict[str, list[float]] = {name: [] for name in BONE_PAIRS}
        self.tracker_valid_counts: dict[str, int] = {tid: 0 for tid in self.ALL_TRACKER_IDS}

        self.roi_stats: dict[str, dict[str, float | int]] = {}
        self.osc_packets_sent = 0
        self.osc_messages_sent = 0
        self.osc_packets_dropped = 0
        self.steamvr_totals: dict[str, Any] | None = None
        self.video_recording: dict[str, Any] | None = None
        self.video_replay: dict[str, Any] | None = None

        self.latest_hz = 0.0
        self.latest_reproj_median_px = float("nan")
        self.latest_filt_bones_mm: dict[str, float] = {name: float("nan") for name in BONE_PAIRS}

    def record_sync_miss(self) -> None:
        self.sync_misses += 1

    def record_gesture(self, name: str) -> None:
        self.gestures_triggered[name] = self.gestures_triggered.get(name, 0) + 1

    def record_frame(
        self,
        ts: float,
        sync_ms: float,
        sync_err_ms: float,
        infer_a_ms: float,
        infer_b_ms: float,
        dlt_ms: float,
        filter_rig_osc_ms: float,
        cam_a_cached: bool,
        reproj_err_px: np.ndarray,
        tri_valid: np.ndarray,
        raw_pts_cv_mm: np.ndarray,
        raw_valid: np.ndarray,
        filt_pts_unity_m: np.ndarray | None,
        filt_valid: np.ndarray | None,
        poses: dict[str, TrackerPose] | None,
        osc_sent: bool,
        rejected_outliers: int = 0,
        held_joints: int = 0,
        frame_age_ms: float | None = None,
    ) -> None:
        self.total_frames_processed += 1
        if cam_a_cached:
            self.cam_a_cache_hits += 1
        self.rejected_outliers_total += int(rejected_outliers)
        self.held_joints_total += int(held_joints)

        self.frame_timestamps.append(float(ts))
        if osc_sent:
            self.osc_timestamps.append(float(ts))
        self.sync_ms.append(float(sync_ms))
        self.sync_err_ms.append(float(sync_err_ms))
        self.infer_a_ms.append(float(infer_a_ms))
        self.infer_b_ms.append(float(infer_b_ms))
        self.dlt_ms.append(float(dlt_ms))
        self.filter_rig_osc_ms.append(float(filter_rig_osc_ms))
        if frame_age_ms is not None:
            self.frame_age_ms.append(float(frame_age_ms))

        if len(self.frame_timestamps) >= 2:
            w0 = max(0, len(self.frame_timestamps) - 31)
            span = self.frame_timestamps[-1] - self.frame_timestamps[w0]
            if span > 0.0:
                self.latest_hz = ((len(self.frame_timestamps) - 1) - w0) / span

        valid_errs = np.asarray(reproj_err_px, dtype=np.float64)[np.asarray(tri_valid, dtype=bool)]
        valid_errs = valid_errs[np.isfinite(valid_errs)]
        if valid_errs.size > 0:
            self.reproj_errors_px.extend(float(v) for v in valid_errs)
            self.latest_reproj_median_px = float(np.median(valid_errs))
        else:
            self.latest_reproj_median_px = float("nan")

        for bname, (ia, ib) in BONE_PAIRS.items():
            if bool(raw_valid[ia]) and bool(raw_valid[ib]):
                d_mm = float(np.linalg.norm(raw_pts_cv_mm[ia] - raw_pts_cv_mm[ib]))
                if np.isfinite(d_mm):
                    self.raw_bones_mm[bname].append(d_mm)
            if filt_pts_unity_m is not None and filt_valid is not None:
                if bool(filt_valid[ia]) and bool(filt_valid[ib]):
                    d_mm = float(np.linalg.norm(filt_pts_unity_m[ia] - filt_pts_unity_m[ib])) * 1000.0
                    if np.isfinite(d_mm):
                        self.filt_bones_mm[bname].append(d_mm)
                        self.latest_filt_bones_mm[bname] = d_mm
                        continue
            self.latest_filt_bones_mm[bname] = float("nan")

        if poses is not None:
            for tid in self.ALL_TRACKER_IDS:
                tp = poses.get(tid)
                if tp is not None and tp.valid:
                    self.tracker_valid_counts[tid] += 1

    def set_runtime_totals(
        self,
        roi_stats: dict[str, dict[str, float | int]],
        osc_packets_sent: int,
        osc_messages_sent: int,
        osc_packets_dropped: int,
        steamvr_totals: dict[str, Any] | None = None,
    ) -> None:
        self.roi_stats = roi_stats
        self.osc_packets_sent = int(osc_packets_sent)
        self.osc_messages_sent = int(osc_messages_sent)
        self.osc_packets_dropped = int(osc_packets_dropped)
        self.steamvr_totals = dict(steamvr_totals) if steamvr_totals is not None else None

    def build_summary(self) -> dict[str, Any]:
        elapsed_s = max(0.0, time.perf_counter() - self.start_wall_ts)

        deltas_ms: list[float] = []
        effective_3d_hz = 0.0
        if len(self.frame_timestamps) >= 2:
            deltas_ms = [
                (self.frame_timestamps[i] - self.frame_timestamps[i - 1]) * 1000.0
                for i in range(1, len(self.frame_timestamps))
            ]
            span = self.frame_timestamps[-1] - self.frame_timestamps[0]
            if span > 0.0:
                effective_3d_hz = (len(self.frame_timestamps) - 1) / span

        osc_hz = 0.0
        if len(self.osc_timestamps) >= 2:
            ospan = self.osc_timestamps[-1] - self.osc_timestamps[0]
            if ospan > 0.0:
                osc_hz = (len(self.osc_timestamps) - 1) / ospan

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
            reproj_summary = {"sample_count": 0, "median_px": None, "p95_px": None, "mean_px": None}

        total_hits = sum(int(v.get("roi_hits", 0)) for v in self.roi_stats.values())
        total_yols = sum(int(v.get("yolox_calls", 0)) for v in self.roi_stats.values())
        overall_roi_rate = round(total_hits / max(1, total_hits + total_yols), 4) if (total_hits + total_yols) > 0 else 0.0

        n_frames = max(1, self.total_frames_processed)
        tracker_rates = {
            tid: round(cnt / n_frames, 4) if self.total_frames_processed > 0 else 0.0
            for tid, cnt in self.tracker_valid_counts.items()
        }

        summary = {
            "active_providers": self.active_providers,
            "config": self.config,
            "sync_mode": self.sync_mode,
            "elapsed_s": round(elapsed_s, 3),
            "frames_processed": self.total_frames_processed,
            "sync_misses": self.sync_misses,
            "cam_a_cache_hits": self.cam_a_cache_hits,
            "effective_3d_hz": round(effective_3d_hz, 2),
            "osc_hz": round(osc_hz, 2),
            "roi_tracking": {
                "overall_roi_hit_rate": overall_roi_rate,
                "total_roi_hits": total_hits,
                "total_yolox_calls": total_yols,
                "per_camera": self.roi_stats,
            },
            "inter_frame_delta_ms": delta_summary,
            "stage_medians_ms": {
                "sync_ms": round(float(np.median(self.sync_ms)), 3) if self.sync_ms else 0.0,
                "infer_a_ms": round(float(np.median(self.infer_a_ms)), 3) if self.infer_a_ms else 0.0,
                "infer_b_ms": round(float(np.median(self.infer_b_ms)), 3) if self.infer_b_ms else 0.0,
                "dlt_ms": round(float(np.median(self.dlt_ms)), 3) if self.dlt_ms else 0.0,
                "filter_rig_osc_ms": round(float(np.median(self.filter_rig_osc_ms)), 3) if self.filter_rig_osc_ms else 0.0,
                "abs_sync_err_ms": round(float(np.median(np.abs(self.sync_err_ms))), 3) if self.sync_err_ms else 0.0,
            },
            "reprojection_error_px": reproj_summary,
            "raw_bone_length_stability_mm": _summarize_bones(self.raw_bones_mm),
            "filtered_bone_length_stability_mm": _summarize_bones(self.filt_bones_mm),
            "rejected_outliers_total": self.rejected_outliers_total,
            "held_joints_total": self.held_joints_total,
            "gestures_triggered": dict(self.gestures_triggered),
            "tracker_valid_rates": tracker_rates,
            "osc": {
                "packets_sent": self.osc_packets_sent,
                "messages_sent": self.osc_messages_sent,
                "packets_dropped": self.osc_packets_dropped,
            },
        }
        if self.frame_age_ms:
            summary["frame_age_ms"] = {"measured_from": self.frame_age_from, **_summarize_ms(self.frame_age_ms)}
        if self.cam_a_frames_skipped is not None:
            summary["cam_a_frames_skipped"] = self.cam_a_frames_skipped
        if self.steamvr_totals is not None:
            summary["steamvr"] = dict(self.steamvr_totals)
        if self.video_recording is not None:
            summary["video_recording"] = dict(self.video_recording)
        if self.video_replay is not None:
            summary["video_replay"] = dict(self.video_replay)
        return summary

    def save_json(self, out_dir: str | Path) -> Path:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        summary_file = out_path / "stage2_summary.json"
        summary_file.write_text(json.dumps(self.build_summary(), indent=2, ensure_ascii=False), encoding="utf-8")
        return summary_file
