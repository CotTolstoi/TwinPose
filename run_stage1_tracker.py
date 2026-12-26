"""Stage 1 CLI runner for synchronized 2-camera 3D pose tracking."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from tracker_stage1.calibration import (
    ROTATION_CYCLE,
    ROTATION_MODES,
    load_calibration,
    rotate_image,
    triangulate_keypoints,
    unrotate_points,
)
from tracker_stage1.capture import CameraStream, SyncBuffer
from tracker_stage1.pose_estimator import POSE_MODES, Halpe26PoseEstimator, Pose2DResult
from tracker_stage1.telemetry import Stage1Telemetry
from tracker_stage1.twincam import is_twincam_url
from tracker_stage1.viewer import Stage1Viewer
from tracker_stage2.sync_engine import FreshASyncBuffer

NO_PAIR_HINT_S = 2.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 1 low-latency 2-camera 3D pose tracking pipeline (Halpe-26 + DLT)."
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("calibration.toml"),
        help="Path to calibration.toml (default: calibration.toml)",
    )
    parser.add_argument(
        "--cam-a-delay-ms",
        type=float,
        default=79.0,
        help="Camera B lag relative to Camera A in ms (default: 79.0)",
    )
    parser.add_argument(
        "--max-sync-err-ms",
        type=float,
        default=40.0,
        help="Maximum allowed sync timestamp error in ms (default: 40.0)",
    )
    parser.add_argument(
        "--cam-a-rotate",
        choices=ROTATION_MODES,
        default="cw90",
        help="Pre-inference rotation for Camera A (default: cw90)",
    )
    parser.add_argument(
        "--cam-b-rotate",
        choices=ROTATION_MODES,
        default="none",
        help="Pre-inference rotation for Camera B (default: none)",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.35,
        help="Minimum 2D keypoint confidence score for DLT (default: 0.35)",
    )
    parser.add_argument(
        "--max-reproj-px",
        type=float,
        default=12.0,
        help="Maximum allowed per-camera reprojection error in pixels (default: 12.0)",
    )
    parser.add_argument(
        "--det-interval",
        type=int,
        default=1,
        help="Run person detector every N frames per camera (default: 1)",
    )
    parser.add_argument(
        "--mode",
        choices=POSE_MODES,
        default="balanced",
        help="RTMPose/YOLOX mode (default: balanced)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Run duration in seconds; 0 runs until quit (default: 0)",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Disable OpenCV diagnostic window (headless benchmark mode)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("stage1_out"),
        help="Output directory for stage1_summary.json (default: ./stage1_out)",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow CPUExecutionProvider fallback if CUDA/TensorRT is unavailable",
    )
    return parser.parse_args(argv)


def _show_no_pair_hint(hint: str) -> int:
    """Show the hint in the viewer window and return the pressed key."""
    canvas = np.full((120, 960, 3), 18, dtype=np.uint8)
    cv2.putText(canvas, hint, (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 120, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "[ / ] delay +/-5ms | q / ESC quit", (12, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (215, 215, 215), 1)
    cv2.imshow(Stage1Viewer.WINDOW_NAME, canvas)
    return cv2.waitKey(1) & 0xFF


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    cameras = load_calibration(args.calibration)
    cam_a, cam_b = cameras[0], cameras[1]
    cam_sep_mm = float(np.linalg.norm(cam_a.world_position - cam_b.world_position))
    print(
        f"[cal] Cam A: '{cam_a.name}' (index={cam_a.index}, {cam_a.width}x{cam_a.height}), "
        f"Cam B: '{cam_b.name}' (index={cam_b.index}, {cam_b.width}x{cam_b.height}), "
        f"separation={cam_sep_mm:.1f} mm"
    )

    estimator = Halpe26PoseEstimator(
        mode=args.mode,
        det_interval=args.det_interval,
        allow_cpu=args.allow_cpu,
    )
    providers = estimator.active_providers
    print(f"[ort] Active providers -> detector: {providers['detector']} | pose: {providers['pose']}")

    # Warm up ONNX Runtime kernels before opening capture loops.
    dummy_a = np.zeros((cam_a.height, cam_a.width, 3), dtype=np.uint8)
    _ = estimator.infer(rotate_image(dummy_a, args.cam_a_rotate), camera_key="warmup")

    # TwinCam frames carry true capture times in one clock, so there is no delay left to compensate. They can arrive in
    # any order, and only the fresh buffer waits for the later camera.
    exact_sync = is_twincam_url(cam_a.effective_source) and is_twincam_url(cam_b.effective_source)
    sync_buffer = SyncBuffer(maxlen=45)
    fresh_buf = FreshASyncBuffer(exact_timestamps=True) if exact_sync else None
    stream_a: CameraStream | None = None
    stream_b: CameraStream | None = None
    viewer: Stage1Viewer | None = None

    delay_ms = 0.0 if exact_sync else float(args.cam_a_delay_ms)
    if exact_sync:
        print("[sync] Exact capture timestamps (TwinCam): --cam-a-delay-ms is not used")
    cam_a_rot = str(args.cam_a_rotate)
    cam_b_rot = str(args.cam_b_rotate)

    telemetry = Stage1Telemetry(
        active_providers=providers,
        config={
            "calibration": str(args.calibration),
            "cam_a_delay_ms": delay_ms,
            "max_sync_err_ms": args.max_sync_err_ms,
            "cam_a_rotate": cam_a_rot,
            "cam_b_rotate": cam_b_rot,
            "min_score": args.min_score,
            "max_reproj_px": args.max_reproj_px,
            "det_interval": args.det_interval,
            "mode": args.mode,
            "duration": args.duration,
            "no_gui": args.no_gui,
        },
    )

    try:
        stream_a = CameraStream(cam_a, target_fps=30, buffer_size=45, on_frame_buffer=fresh_buf or sync_buffer)
        sink_b = fresh_buf.make_b_sink() if fresh_buf else None
        stream_b = CameraStream(cam_b, target_fps=60, buffer_size=4, on_frame_buffer=sink_b)
        print(
            f"[cap] Opened Cam A ({cam_a.width}x{cam_a.height} @ {stream_a.reported_fps:.1f} fps) "
            f"and Cam B ({cam_b.width}x{cam_b.height} @ {stream_b.reported_fps:.1f} fps)"
        )

        if not args.no_gui:
            viewer = Stage1Viewer()

        cached_a_key: tuple[int, str] | None = None
        cached_a_pose: Pose2DResult | None = None
        cached_a_raw_kpts: np.ndarray | None = None
        cached_a_img_rot: np.ndarray | None = None

        t_start = time.perf_counter()
        last_log_ts = t_start
        last_pair_ts = t_start
        hint_printed = False

        while True:
            now = time.perf_counter()
            if args.duration > 0.0 and (now - t_start) >= args.duration:
                break

            if fresh_buf is not None:
                pair = fresh_buf.pop_pair(delay_ms=delay_ms, max_sync_err_ms=args.max_sync_err_ms, timeout_s=0.05)
            else:
                frame_b = stream_b.wait_latest(timeout_s=0.05)
                pair = sync_buffer.match(frame_b, delay_ms=delay_ms, max_sync_err_ms=args.max_sync_err_ms)

            if pair is None:
                if fresh_buf is not None or frame_b is not None:
                    telemetry.record_sync_miss()
                if now - last_pair_ts >= NO_PAIR_HINT_S:
                    hint = "No synchronized pairs. Check both cameras" + ("." if exact_sync else " and the delay.")
                    if not hint_printed:
                        print(f"[sync] {hint}")
                        hint_printed = True
                    key = _show_no_pair_hint(hint) if viewer is not None else 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        break
                    if key in (ord("["), ord("]")):
                        delay_ms += 5.0 if key == ord("]") else -5.0
                        print(f"[sync] cam_a_delay_ms -> {delay_ms:.1f} ms")
                continue

            last_pair_ts = now
            hint_printed = False
            frame_a, frame_b = pair.frame_a, pair.frame_b
            a_key = (frame_a.frame_id, cam_a_rot)
            if cached_a_key == a_key and cached_a_pose is not None and cached_a_raw_kpts is not None:
                pose_a = cached_a_pose
                kpts_a_raw = cached_a_raw_kpts
                img_a_rot = cached_a_img_rot if cached_a_img_rot is not None else rotate_image(frame_a.image, cam_a_rot)
                infer_a_ms = 0.0
                cam_a_cached = True
            else:
                img_a_rot = rotate_image(frame_a.image, cam_a_rot)
                pose_a = estimator.infer(img_a_rot, camera_key="cam_a")
                kpts_a_raw = unrotate_points(
                    pose_a.keypoints,
                    cam_a.width,
                    cam_a.height,
                    cam_a_rot,
                )
                cached_a_key = a_key
                cached_a_pose = pose_a
                cached_a_raw_kpts = kpts_a_raw
                cached_a_img_rot = img_a_rot if not args.no_gui else None
                infer_a_ms = pose_a.infer_ms
                cam_a_cached = False

            img_b_rot = rotate_image(frame_b.image, cam_b_rot)
            pose_b = estimator.infer(img_b_rot, camera_key="cam_b")
            kpts_b_raw = unrotate_points(
                pose_b.keypoints,
                cam_b.width,
                cam_b.height,
                cam_b_rot,
            )

            t_dlt0 = time.perf_counter()
            tri = triangulate_keypoints(
                kpts_a_raw,
                pose_a.scores,
                kpts_b_raw,
                pose_b.scores,
                cam_a,
                cam_b,
                min_score=args.min_score,
                max_reproj_px=args.max_reproj_px,
            )
            dlt_ms = (time.perf_counter() - t_dlt0) * 1000.0

            frame_done_ts = time.perf_counter()
            telemetry.record_frame(
                ts=frame_done_ts,
                sync_ms=pair.sync_lookup_ms,
                sync_err_ms=pair.sync_err_ms,
                infer_a_ms=infer_a_ms,
                infer_b_ms=pose_b.infer_ms,
                dlt_ms=dlt_ms,
                cam_a_cached=cam_a_cached,
                tri=tri,
            )

            if viewer is not None:
                action = viewer.render(
                    img_a_rot=img_a_rot,
                    img_b_rot=img_b_rot,
                    cam_a=cam_a,
                    cam_b=cam_b,
                    cam_a_rot=cam_a_rot,
                    cam_b_rot=cam_b_rot,
                    kpts_a_rot=pose_a.keypoints if pose_a.detected else np.empty((0, 2)),
                    scores_a=pose_a.scores if pose_a.detected else np.empty((0,)),
                    kpts_b_rot=pose_b.keypoints if pose_b.detected else np.empty((0, 2)),
                    scores_b=pose_b.scores if pose_b.detected else np.empty((0,)),
                    tri=tri,
                    min_score=args.min_score,
                    hz=telemetry.latest_hz,
                    infer_a_ms=pose_a.infer_ms,
                    infer_b_ms=pose_b.infer_ms,
                    dlt_ms=dlt_ms,
                    delay_ms=delay_ms,
                    sync_err_ms=pair.sync_err_ms,
                    reproj_med_px=telemetry.latest_reproj_median_px,
                    bones_mm=telemetry.latest_bones_mm,
                )
                if action.quit_requested:
                    break
                if action.delay_delta_ms != 0.0:
                    delay_ms += action.delay_delta_ms
                    print(f"[sync] cam_a_delay_ms -> {delay_ms:.1f} ms")
                if action.cycle_cam_a_rot:
                    idx = ROTATION_CYCLE.index(cam_a_rot) if cam_a_rot in ROTATION_CYCLE else 0
                    cam_a_rot = ROTATION_CYCLE[(idx + 1) % len(ROTATION_CYCLE)]
                    cached_a_key = None
                    print(f"[rot] cam_a_rotate -> {cam_a_rot}")
            elif (frame_done_ts - last_log_ts) >= 2.0:
                last_log_ts = frame_done_ts
                rep = (
                    f"{telemetry.latest_reproj_median_px:.2f}px"
                    if np.isfinite(telemetry.latest_reproj_median_px)
                    else "N/A"
                )
                print(
                    f"[live] {telemetry.latest_hz:5.1f} Hz | "
                    f"inferA={pose_a.infer_ms:4.1f}ms inferB={pose_b.infer_ms:4.1f}ms "
                    f"dlt={dlt_ms:4.2f}ms | reproj={rep}"
                )

    except KeyboardInterrupt:
        print("\n[stop] Interrupted by user.")
    finally:
        if viewer is not None:
            viewer.close()
        if stream_b is not None:
            stream_b.close()
        if stream_a is not None:
            stream_a.close()

    telemetry.config["cam_a_delay_ms_final"] = delay_ms
    telemetry.config["cam_a_rotate_final"] = cam_a_rot
    summary_path = telemetry.save_json(args.out_dir)
    summary = telemetry.build_summary()
    print(
        f"[done] frames={summary['frames_processed']} | 3D={summary['effective_3d_hz']} Hz | "
        f"reproj_med={summary['reprojection_error_px']['median_px']} px | "
        f"summary={summary_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
