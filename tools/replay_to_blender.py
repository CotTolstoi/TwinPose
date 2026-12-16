"""Offline replay helper: streams a recorded .npz through SkeletonFilter + rig.py to Blender UDP."""

from __future__ import annotations

import argparse
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tracker_stage2.alignment import WorldAlignment, compute_tpose_alignment
from tracker_stage2.blender_sender import (
    DEFAULT_BLENDER_HOST,
    DEFAULT_BLENDER_PORT,
    BlenderUDPSender,
)
from tracker_stage2.filtering import SMOOTH_PRESETS, SkeletonFilter
from tracker_stage2.replay import RawStreamReplayer
from tracker_stage2.rig import VRChatRigSynthesizer


def _read_cal_metadata(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("rb") as f:
        data = tomllib.load(f)
    meta = data.get("metadata", {})
    return dict(meta) if isinstance(meta, dict) else {}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay recorded raw 3D keypoints (.npz) through Stage 2 filter/rig into Blender UDP viewer."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("stage2_out/live_raw_30s.npz"),
        help="Path to recorded .npz file (default: stage2_out/live_raw_30s.npz)",
    )
    parser.add_argument(
        "--alignment",
        type=Path,
        default=Path("tpose_alignment.json"),
        help="Path to T-pose alignment JSON (default: tpose_alignment.json)",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("calibration.toml"),
        help="Path to calibration.toml (default: calibration.toml)",
    )
    parser.add_argument("--host", type=str, default=DEFAULT_BLENDER_HOST, help=f"Blender UDP host (default: {DEFAULT_BLENDER_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_BLENDER_PORT, help=f"Blender UDP port (default: {DEFAULT_BLENDER_PORT})")
    parser.add_argument("--fps", type=float, default=30.0, help="Replay pacing FPS (default: 30.0)")
    parser.add_argument("--loop", action="store_true", help="Loop replay continuously until Ctrl+C")
    parser.add_argument("--smooth-preset", choices=tuple(SMOOTH_PRESETS), default="balanced", help="Smoothing preset (default: balanced)")
    parser.add_argument("--max-jump-m", type=float, default=0.28, help="Kinematic single-step jump gate in meters (default: 0.28)")
    parser.add_argument("--max-hold-ms", type=float, default=150.0, help="Short occlusion hold duration in ms (default: 150.0)")
    parser.add_argument("--sole-offset-mm", type=float, default=20.0, help="Fallback auto-align sole offset in mm (default: 20.0)")
    parser.add_argument("--scale-factor", type=float, default=1.0, help="Fallback auto-align scale factor (default: 1.0)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.fps <= 0.0:
        raise ValueError(f"--fps must be > 0, got {args.fps}")

    replayer = RawStreamReplayer(args.input)
    if len(replayer) == 0:
        raise RuntimeError(f"Replay file is empty: {args.input}")

    cal_meta = _read_cal_metadata(args.calibration)
    if args.alignment.is_file():
        alignment, warn = WorldAlignment.load(args.alignment, cal_meta)
        if warn:
            print(f"[align] WARNING: {warn}", file=sys.stderr)
    else:
        n_boot = min(45, len(replayer))
        alignment = compute_tpose_alignment(
            replayer.points_3d_cv_mm[:n_boot],
            replayer.valid[:n_boot],
            sole_offset_mm=args.sole_offset_mm,
            scale_factor=args.scale_factor,
            calibration_meta=cal_meta,
        )
        print(f"[align] Auto-calibrated temporary alignment from first {n_boot} frames.")

    skel_filter = SkeletonFilter(
        preset=args.smooth_preset,
        max_jump_m=args.max_jump_m,
        max_hold_ms=args.max_hold_ms,
        bone_lengths_m=alignment.bone_lengths_m,
    )
    rig = VRChatRigSynthesizer(preset=args.smooth_preset)
    frame_period = 1.0 / float(args.fps)

    print(
        f"[replay-blender] Streaming {len(replayer)} frames from {args.input} -> "
        f"{args.host}:{args.port} @ {args.fps:.1f} FPS (loop={'ON' if args.loop else 'OFF'})"
    )

    sim_ts = 0.0
    total_frames = 0
    send_ms_acc = 0.0

    with BlenderUDPSender(host=args.host, port=args.port) as sender:
        try:
            next_tick = time.perf_counter()
            while True:
                skel_filter.reset()
                rig.reset()
                for frame in replayer:
                    sim_ts += frame_period
                    unity_raw = alignment.cv_to_unity(frame.points_3d_cv_mm)
                    filt = skel_filter.update(unity_raw, frame.valid, sim_ts)
                    poses = rig.synthesize(
                        filt.points_3d_m,
                        filt.valid,
                        sim_ts,
                        profile="8pt",
                        include_head=True,
                    )
                    sender.send_frame(sim_ts, filt.points_3d_m, filt.valid, poses)
                    total_frames += 1
                    send_ms_acc += sender.last_send_ms

                    next_tick += frame_period
                    sleep_s = next_tick - time.perf_counter()
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
                    elif sleep_s < -0.5:
                        next_tick = time.perf_counter()

                if not args.loop:
                    break
        except KeyboardInterrupt:
            print("\n[replay-blender] Stopped by user.")

        avg_ms = send_ms_acc / max(1, total_frames)
        print(
            f"[replay-blender] Done: frames={total_frames} | packets_sent={sender.packets_sent} | "
            f"avg_send_ms={avg_ms:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
