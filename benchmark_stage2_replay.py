"""Offline preset & A/B benchmark for Stage 2 filtering and 3pt/8pt rig on recorded 3D data."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tracker_stage1.calibration import BONE_PAIRS, load_calibration
from tracker_stage2.alignment import WorldAlignment
from tracker_stage2.filtering import SMOOTH_PRESET_CYCLE, SkeletonFilter, extract_single_view_rays
from tracker_stage2.replay import RawStreamReplayer
from tracker_stage2.rig import VRChatRigSynthesizer

LEG_BONES: tuple[str, ...] = ("left_femur", "right_femur", "left_tibia", "right_tibia")
TRACKER_KEYS_3PT: tuple[str, ...] = ("1", "2", "3", "head")
TRACKER_KEYS_8PT: tuple[str, ...] = ("1", "2", "3", "4", "5", "6", "7", "8", "head")


def _bone_stats(lengths_mm: list[float]) -> dict[str, float | int | None]:
    if not lengths_mm:
        return {"count": 0, "mean_mm": None, "p50_mm": None, "p95_mm": None, "std_mm": None, "max_mm": None}
    arr = np.asarray(lengths_mm, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean_mm": round(float(np.mean(arr)), 2),
        "p50_mm": round(float(np.median(arr)), 2),
        "p95_mm": round(float(np.percentile(arr, 95)), 2),
        "std_mm": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 2),
        "max_mm": round(float(np.max(arr)), 2),
    }


def _evaluate_stream(
    raw_unity: np.ndarray,
    raw_valid: np.ndarray,
    timestamps: np.ndarray,
    bone_lengths_m: dict[str, float],
    preset: str,
    profile: str = "3pt",
    enable_torso_gate: bool = True,
    enable_single_view_ray_sphere: bool = True,
    per_frame_rays: list[dict[int, tuple[np.ndarray, np.ndarray]] | None] | None = None,
) -> dict[str, Any]:
    n_frames = raw_unity.shape[0]
    flt = SkeletonFilter(
        preset=preset,
        bone_lengths_m=bone_lengths_m,
        enable_torso_gate=enable_torso_gate,
        enable_single_view_ray_sphere=enable_single_view_ray_sphere,
    )
    rig = VRChatRigSynthesizer(preset=preset)

    filt_bones_mm: dict[str, list[float]] = {b: [] for b in LEG_BONES}
    hip_widths_mm: list[float] = []
    sh_widths_mm: list[float] = []
    tracker_keys = TRACKER_KEYS_8PT if profile == "8pt" else TRACKER_KEYS_3PT
    tracker_valid_counts: dict[str, int] = {tid: 0 for tid in tracker_keys}
    proc_ms: list[float] = []
    prev_tracker_pos: dict[str, np.ndarray] = {}

    dlt_total = 0
    ray_sphere_total = 0
    held_total = 0
    rejected_total = 0
    torso_swaps_total = 0
    torso_width_rejects_total = 0
    jump_events = 0
    nan_count = 0

    for i in range(n_frames):
        ts = float(timestamps[i])
        rays_i = per_frame_rays[i] if per_frame_rays is not None else None
        t0 = time.perf_counter()
        filt = flt.update(raw_unity[i], raw_valid[i], ts, single_view_rays=rays_i)
        poses = rig.synthesize(filt.points_3d_m, filt.valid, ts, profile=profile, include_head=True)
        proc_ms.append((time.perf_counter() - t0) * 1000.0)

        dlt_total += filt.dlt_joints
        ray_sphere_total += filt.ray_sphere_joints
        held_total += filt.held_joints
        rejected_total += filt.rejected_outliers
        torso_swaps_total += filt.torso_swaps_recovered
        torso_width_rejects_total += filt.torso_width_rejects

        if np.any(filt.valid) and not np.all(np.isfinite(filt.points_3d_m[filt.valid])):
            nan_count += 1

        for bname in LEG_BONES:
            ia, ib = BONE_PAIRS[bname]
            if bool(filt.valid[ia]) and bool(filt.valid[ib]):
                d = float(np.linalg.norm(filt.points_3d_m[ia] - filt.points_3d_m[ib])) * 1000.0
                if np.isfinite(d):
                    filt_bones_mm[bname].append(d)

        if bool(filt.valid[11]) and bool(filt.valid[12]):
            hip_widths_mm.append(float(np.linalg.norm(filt.points_3d_m[11] - filt.points_3d_m[12])) * 1000.0)
        if bool(filt.valid[5]) and bool(filt.valid[6]):
            sh_widths_mm.append(float(np.linalg.norm(filt.points_3d_m[5] - filt.points_3d_m[6])) * 1000.0)

        for tid in tracker_keys:
            tp = poses.get(tid)
            if tp is not None and tp.valid:
                if not (np.all(np.isfinite(tp.position_m)) and np.all(np.isfinite(tp.rotation_deg))):
                    nan_count += 1
                tracker_valid_counts[tid] += 1
                if tid in prev_tracker_pos and float(np.linalg.norm(tp.position_m - prev_tracker_pos[tid])) > 0.25:
                    jump_events += 1
                prev_tracker_pos[tid] = tp.position_m.copy()

    return {
        "filtered_bones_mm": {b: _bone_stats(filt_bones_mm[b]) for b in LEG_BONES},
        "torso_widths_mm": {
            "hip_width": _bone_stats(hip_widths_mm),
            "shoulder_width": _bone_stats(sh_widths_mm),
        },
        "dlt_joints_total": dlt_total,
        "ray_sphere_joints_total": ray_sphere_total,
        "held_joints_total": held_total,
        "rejected_outliers_total": rejected_total,
        "torso_swaps_recovered_total": torso_swaps_total,
        "torso_width_rejects_total": torso_width_rejects_total,
        "tracker_jump_events_gt_25cm": jump_events,
        f"tracker_valid_rates_{profile}": {
            tid: round(cnt / n_frames, 4) for tid, cnt in tracker_valid_counts.items()
        },
        "median_proc_ms": round(float(np.median(proc_ms)), 3),
        "p95_proc_ms": round(float(np.percentile(proc_ms, 95)), 3),
        "nan_count": nan_count,
    }


def _run_calibrated_occlusion_ab(
    replayer: RawStreamReplayer,
    raw_unity: np.ndarray,
    alignment: WorldAlignment,
    calibration_path: Path,
) -> dict[str, Any] | None:
    if not calibration_path.is_file():
        return None
    cams = load_calibration(calibration_path)
    cam_a, cam_b = cams[0], cams[1]
    n_frames = len(replayer)
    raw_valid = replayer.valid

    occl_joints = (15, 16, 13, 14, 9, 10)
    occl_mask = np.zeros((n_frames, 26), dtype=bool)
    for idx, j in enumerate(occl_joints):
        start = 60 + idx * 120
        if start < n_frames:
            occl_mask[start : min(n_frames, start + 16), j] = True

    rng = np.random.default_rng(42)
    kpts_a_all = np.zeros((n_frames, 26, 2), dtype=np.float64)
    kpts_b_all = np.zeros((n_frames, 26, 2), dtype=np.float64)
    scores_a_all = np.where(raw_valid, 0.90, 0.0)
    scores_b_all = np.where(raw_valid & (~occl_mask), 0.90, 0.0)

    for i in range(n_frames):
        pts_cv = replayer.points_3d_cv_mm[i].reshape(-1, 1, 3)
        ok_j = np.flatnonzero(raw_valid[i])
        if ok_j.size > 0:
            pa, _ = cv2.projectPoints(pts_cv[ok_j], cam_a.rvec, cam_a.tvec, cam_a.K, cam_a.dist)
            kpts_a_all[i, ok_j] = pa.reshape(-1, 2) + rng.normal(0.0, 2.0, size=(ok_j.size, 2))

    val_occl = raw_valid & (~occl_mask)
    pts_occl = raw_unity.copy()
    pts_occl[occl_mask] = np.nan

    rays_seq: list[dict[int, tuple[np.ndarray, np.ndarray]] | None] = []
    for i in range(n_frames):
        rays_seq.append(
            extract_single_view_rays(
                kpts_a_all[i],
                scores_a_all[i],
                kpts_b_all[i],
                scores_b_all[i],
                val_occl[i],
                cam_a,
                cam_b,
                alignment,
                min_score=0.55,
            )
        )

    out: dict[str, Any] = {"occluded_joint_frames": int(np.sum(occl_mask & raw_valid)), "noise_px_std": 2.0}
    for label, enable_ray in (("parent_hold_only", False), ("ray_sphere_plus_hold", True)):
        flt = SkeletonFilter(
            preset="balanced",
            bone_lengths_m=alignment.bone_lengths_m,
            enable_torso_gate=True,
            enable_single_view_ray_sphere=enable_ray,
        )
        rig = VRChatRigSynthesizer(preset="balanced")
        bones: dict[str, list[float]] = {b: [] for b in LEG_BONES}
        errs_mm: list[float] = []
        proc_ms: list[float] = []
        occl_hit = 0
        dlt_tot = ray_tot = held_tot = 0
        for i in range(n_frames):
            ts = float(replayer.timestamps[i])
            t0 = time.perf_counter()
            f = flt.update(pts_occl[i], val_occl[i], ts, single_view_rays=(rays_seq[i] if enable_ray else None))
            _ = rig.synthesize(f.points_3d_m, f.valid, ts, profile="8pt", include_head=True)
            proc_ms.append((time.perf_counter() - t0) * 1000.0)
            dlt_tot += f.dlt_joints
            ray_tot += f.ray_sphere_joints
            held_tot += f.held_joints
            for j in occl_joints:
                if occl_mask[i, j] and raw_valid[i, j] and f.valid[j]:
                    occl_hit += 1
                    errs_mm.append(float(np.linalg.norm(f.points_3d_m[j] - raw_unity[i, j])) * 1000.0)
            for bname in LEG_BONES:
                ia, ib = BONE_PAIRS[bname]
                if bool(f.valid[ia]) and bool(f.valid[ib]):
                    bones[bname].append(float(np.linalg.norm(f.points_3d_m[ia] - f.points_3d_m[ib])) * 1000.0)

        tot_occl = max(1, out["occluded_joint_frames"])
        out[label] = {
            "occluded_valid_count": occl_hit,
            "occluded_valid_rate": round(occl_hit / tot_occl, 4),
            "occluded_rmse_mm": round(float(np.sqrt(np.mean(np.square(errs_mm)))), 2) if errs_mm else None,
            "filtered_bones_mm": {b: _bone_stats(bones[b]) for b in LEG_BONES},
            "dlt_joints_total": dlt_tot,
            "ray_sphere_joints_total": ray_tot,
            "held_joints_total": held_tot,
            "median_proc_ms": round(float(np.median(proc_ms)), 3),
        }
    return out


def run_benchmark(
    replay_path: Path,
    alignment_path: Path,
    out_dir: Path,
    calibration_path: Path = Path("calibration.toml"),
) -> dict[str, Any]:
    replayer = RawStreamReplayer(replay_path)
    alignment, warn = WorldAlignment.load(alignment_path)
    if warn:
        print(f"[benchmark] WARNING: {warn}")

    n_frames = len(replayer)
    if n_frames == 0:
        raise RuntimeError(f"Empty replay file: {replay_path}")

    raw_unity = np.stack([alignment.cv_to_unity(replayer.points_3d_cv_mm[i]) for i in range(n_frames)], axis=0)
    raw_valid = replayer.valid

    raw_bones_mm: dict[str, list[float]] = {b: [] for b in LEG_BONES}
    for bname in LEG_BONES:
        ia, ib = BONE_PAIRS[bname]
        mask = raw_valid[:, ia] & raw_valid[:, ib]
        dists = np.linalg.norm(raw_unity[mask, ia] - raw_unity[mask, ib], axis=1) * 1000.0
        raw_bones_mm[bname] = [float(x) for x in dists if np.isfinite(x)]

    preset_results: dict[str, Any] = {}
    for preset in SMOOTH_PRESET_CYCLE:
        preset_results[preset] = _evaluate_stream(
            raw_unity,
            raw_valid,
            replayer.timestamps,
            alignment.bone_lengths_m,
            preset=preset,
            profile="3pt",
            enable_torso_gate=True,
            enable_single_view_ray_sphere=True,
        )

    ab_comparison = {
        "baseline_off_8pt": _evaluate_stream(
            raw_unity,
            raw_valid,
            replayer.timestamps,
            alignment.bone_lengths_m,
            preset="balanced",
            profile="8pt",
            enable_torso_gate=False,
            enable_single_view_ray_sphere=False,
        ),
        "upgraded_on_8pt": _evaluate_stream(
            raw_unity,
            raw_valid,
            replayer.timestamps,
            alignment.bone_lengths_m,
            preset="balanced",
            profile="8pt",
            enable_torso_gate=True,
            enable_single_view_ray_sphere=True,
        ),
    }
    occl_ab = _run_calibrated_occlusion_ab(replayer, raw_unity, alignment, calibration_path)

    report: dict[str, Any] = {
        "replay_file": str(replay_path),
        "alignment_file": str(alignment_path),
        "frames": n_frames,
        "duration_s": round(float(replayer.timestamps[-1] - replayer.timestamps[0]), 2) if n_frames > 1 else 0.0,
        "raw_bones_mm": {b: _bone_stats(raw_bones_mm[b]) for b in LEG_BONES},
        "presets": preset_results,
        "ab_comparison_balanced": ab_comparison,
        "single_view_occlusion_ab": occl_ab,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "replay_benchmark_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# Stage 2 Offline Replay Benchmark Report",
        "",
        f"- Replay: `{replay_path}` ({n_frames} frames, {report['duration_s']} s)",
        f"- Alignment: `{alignment_path}`",
        "",
        "## Leg Bone Length Stability (`std_mm`)",
        "",
        "|Bone|Raw std (mm)|Snappy std (mm)|Balanced std (mm)|Smooth std (mm)|",
        "|---|---|---|---|---|",
    ]
    for b in LEG_BONES:
        r_s = report["raw_bones_mm"][b]["std_mm"]
        sn_s = preset_results["snappy"]["filtered_bones_mm"][b]["std_mm"]
        ba_s = preset_results["balanced"]["filtered_bones_mm"][b]["std_mm"]
        sm_s = preset_results["smooth"]["filtered_bones_mm"][b]["std_mm"]
        md_lines.append(f"|{b}|{r_s}|{sn_s}|{ba_s}|{sm_s}|")

    md_lines.extend(
        [
            "",
            "## Preset Summary (`3pt` valid rates, gating & CPU time)",
            "",
            "|Preset|Rejected|Held|3pt 1 (Hip)|3pt 2 (L-Foot)|3pt 3 (R-Foot)|Head|Median ms|NaNs|",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for preset in SMOOTH_PRESET_CYCLE:
        pr = preset_results[preset]
        rates = pr["tracker_valid_rates_3pt"]
        md_lines.append(
            f"|{preset}|{pr['rejected_outliers_total']}|{pr['held_joints_total']}|"
            f"{rates['1']*100:.1f}%|{rates['2']*100:.1f}%|{rates['3']*100:.1f}%|{rates['head']*100:.1f}%|"
            f"{pr['median_proc_ms']:.3f}|{pr['nan_count']}|"
        )

    md_path = out_dir / "replay_benchmark_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Stage 2 smoothing presets on a recorded raw 3D stream.")
    parser.add_argument("--replay-raw", type=Path, default=Path("stage2_out/live_raw_30s.npz"))
    parser.add_argument("--alignment", type=Path, default=Path("tpose_alignment.json"))
    parser.add_argument("--calibration", type=Path, default=Path("calibration.toml"))
    parser.add_argument("--out-dir", type=Path, default=Path("stage2_out"))
    args = parser.parse_args()

    report = run_benchmark(args.replay_raw, args.alignment, args.out_dir, args.calibration)
    print(f"[benchmark] Frames={report['frames']} ({report['duration_s']}s)")
    for b in LEG_BONES:
        r_std = report["raw_bones_mm"][b]["std_mm"]
        sn = report["presets"]["snappy"]["filtered_bones_mm"][b]["std_mm"]
        ba = report["presets"]["balanced"]["filtered_bones_mm"][b]["std_mm"]
        sm = report["presets"]["smooth"]["filtered_bones_mm"][b]["std_mm"]
        print(f"  {b:12s}: raw={r_std:5.2f} -> snappy={sn:5.2f} | balanced={ba:5.2f} | smooth={sm:5.2f} mm")
    for preset in SMOOTH_PRESET_CYCLE:
        pr = report["presets"][preset]
        r = pr["tracker_valid_rates_3pt"]
        print(
            f"  [{preset:8s}] rej={pr['rejected_outliers_total']:3d} held={pr['held_joints_total']:4d} "
            f"3pt=(1:{r['1']*100:.1f}%, 2:{r['2']*100:.1f}%, 3:{r['3']*100:.1f}%, head:{r['head']*100:.1f}%) "
            f"med={pr['median_proc_ms']:.3f}ms nan={pr['nan_count']}"
        )

    ab = report["ab_comparison_balanced"]
    for tag in ("baseline_off_8pt", "upgraded_on_8pt"):
        e = ab[tag]
        r8 = e["tracker_valid_rates_8pt"]
        hw = e["torso_widths_mm"]["hip_width"]
        sw = e["torso_widths_mm"]["shoulder_width"]
        print(
            f"  [AB:{tag}] dlt={e['dlt_joints_total']} ray={e['ray_sphere_joints_total']} held={e['held_joints_total']} "
            f"swaps={e['torso_swaps_recovered_total']} w_rej={e['torso_width_rejects_total']} jumps={e['tracker_jump_events_gt_25cm']} "
            f"hip_std={hw['std_mm']}mm(max={hw['max_mm']}) sh_std={sw['std_mm']}mm(max={sw['max_mm']}) "
            f"8pt=(7:{r8['7']*100:.1f}%,8:{r8['8']*100:.1f}%) med={e['median_proc_ms']:.3f}ms"
        )
    if report["single_view_occlusion_ab"]:
        oa = report["single_view_occlusion_ab"]
        for tag in ("parent_hold_only", "ray_sphere_plus_hold"):
            e = oa[tag]
            print(
                f"  [OCCL:{tag}] valid={e['occluded_valid_count']}/{oa['occluded_joint_frames']} "
                f"({e['occluded_valid_rate']*100:.1f}%) rmse={e['occluded_rmse_mm']}mm "
                f"ray={e['ray_sphere_joints_total']} held={e['held_joints_total']} med={e['median_proc_ms']:.3f}ms"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
