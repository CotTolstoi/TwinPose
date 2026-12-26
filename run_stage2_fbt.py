"""Stage 2 VRChat OSC Full-Body Tracking (FBT) CLI runner."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import partial
import sys
import time
import tomllib
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from tracker_stage1.calibration import (
    ROTATION_MODES,
    calibration_for_source,
    load_calibration,
    parse_camera_source,
    rotate_image,
    triangulate_keypoints,
    unrotate_points,
    validate_intrinsics_sanity,
)
from tracker_stage1.capture import CameraStream
from tracker_stage1.pose_estimator import POSE_MODES
from tracker_stage1.twincam import is_twincam_url, parse_twincam_url
from tracker_stage2.alignment import (
    TposeCalibrator,
    WorldAlignment,
    compute_tpose_alignment,
    validate_alignment_sanity,
)
from tracker_stage2.filtering import (
    SMOOTH_PRESET_CYCLE,
    SMOOTH_PRESETS,
    MotionPredictor,
    SkeletonFilter,
    extract_single_view_rays,
)
from tracker_stage2.blender_sender import (
    DEFAULT_BLENDER_HOST,
    DEFAULT_BLENDER_PORT,
    BlenderUDPSender,
)
from tracker_stage2.gestures import AudioFeedback, GestureHudState, MacroGestureDetector
from tracker_stage2.osc_sender import VRChatOSCSender
from tracker_stage2.replay import RawStreamRecorder, RawStreamReplayer
from tracker_stage2.rig import PROFILE_CYCLE, TRACKER_PROFILES, VRChatRigSynthesizer
from tracker_stage2.pose_batch import POSE_TTA_MODES
from tracker_stage2.pose_upsampler import PoseUpsampler
from tracker_stage2.roi_pose_tracker import RoiPoseTracker
from tracker_stage2.steamvr_sender import DEFAULT_STEAMVR_PIPE, SteamVRSlimeSender
from tracker_stage2.sync_engine import FreshASyncBuffer, KeypointTimeAligner, SyncBuffer
from tracker_stage2.telemetry_stage2 import Stage2Telemetry
from tracker_stage2.video_session import DualVideoReader, DualVideoRecorder
from tracker_stage2.viewer_stage2 import Stage2Viewer
from tracker_stage2.web_remote import (
    DEFAULT_WEB_REMOTE_PORT,
    RemoteCommand,
    WebRemoteServer,
    try_openvr_recenter,
)

MAX_CALIBRATION_ERROR_PX = 10.0


class _ExplicitPathAction(argparse.Action):
    """Store a Path argument and record that it was explicitly supplied on the CLI."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, Path(values))
        setattr(namespace, f"_{self.dest}_explicit", True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2 low-latency 2-camera VRChat OSC Full-Body Tracking pipeline."
    )
    parser.set_defaults(_calibration_explicit=False, _alignment_explicit=False)
    parser.add_argument("--calibration", action=_ExplicitPathAction, type=Path, default=Path("calibration.toml"), help="Path to calibration.toml")
    parser.add_argument("--cam0", "--cam-a", dest="cam0", type=parse_camera_source, default=None, help="Override Cam A source: integer index (0, 1) or stream URL (http://..., rtsp://...)")
    parser.add_argument("--cam1", "--cam-b", dest="cam1", type=parse_camera_source, default=None, help="Override Cam B source: integer index (0, 1) or stream URL (http://..., rtsp://...)")
    parser.add_argument("--alignment", action=_ExplicitPathAction, type=Path, default=Path("tpose_alignment.json"), help="Path to T-pose alignment JSON")
    parser.add_argument("--cam-a-delay-ms", type=float, default=79.0, help="Cam B lag relative to Cam A in ms (default: 79.0)")
    parser.add_argument("--max-sync-err-ms", type=float, default=40.0, help="Max allowed sync error in ms (default: 40.0)")
    parser.add_argument("--cam-a-rotate", choices=ROTATION_MODES, default="none", help="Pre-inference rotation for Cam A (default: none)")
    parser.add_argument("--cam-b-rotate", choices=ROTATION_MODES, default="none", help="Pre-inference rotation for Cam B (default: none)")
    parser.add_argument("--min-score", type=float, default=0.35, help="Minimum 2D keypoint confidence score (default: 0.35)")
    parser.add_argument("--max-reproj-px", type=float, default=12.0, help="Maximum DLT reprojection error in px of the calibrated frame size (default: 12.0)")
    parser.add_argument("--mode", choices=POSE_MODES, default="balanced", help="RTMPose/YOLOX mode; light = for weak NVIDIA GPUs, lightweight = least accurate (default: balanced)")
    parser.add_argument("--sync-mode", choices=("fresh_a", "latest_b"), default="fresh_a", help="Frame sync pairing mode (default: fresh_a)")
    parser.add_argument("--roi-pad", type=float, default=0.30, help="Skeleton ROI padding ratio (default: 0.30)")
    parser.add_argument("--roi-min-joints", type=int, default=6, help="Min valid joints to keep ROI tracking (default: 6)")
    parser.add_argument("--pose-tta", choices=POSE_TTA_MODES, default=None, help="Average a mirrored (flip) and a tighter (full) crop per camera; off = fastest, always off on CPU (default: full, or off with --mode light)")
    parser.add_argument("--redetect-interval", type=int, default=0, help="Periodic YOLOX redetect frames; 0 = only on loss/lower-body guard (default: 0)")
    parser.add_argument("--profile", choices=tuple(TRACKER_PROFILES), default="3pt", help="VRChat tracker profile (default: 3pt)")
    parser.add_argument("--smooth-preset", choices=tuple(SMOOTH_PRESETS), default="balanced", help="Smoothing preset (default: balanced)")
    parser.add_argument("--head-align", choices=("none", "pulse", "continuous"), default="pulse", help="VRChat head alignment mode (default: pulse)")
    parser.add_argument("--tracker-backend", choices=("steamvr", "osc"), default="steamvr", help="Tracker pose output backend: native SteamVR SlimeVR pipe or VRChat OSC (default: steamvr)")
    parser.add_argument("--steamvr-pipe", type=str, default=DEFAULT_STEAMVR_PIPE, help=f"SlimeVR-OpenVR-Driver Named Pipe path (default: {DEFAULT_STEAMVR_PIPE})")
    parser.add_argument("--osc-gestures", action=argparse.BooleanOptionalAction, default=True, help="Enable VRChat OSC output for 3D macro-gestures /input/* and /avatar/parameters/* (default: enabled)")
    parser.add_argument("--osc-host", type=str, default="127.0.0.1", help="VRChat OSC target host (default: 127.0.0.1)")
    parser.add_argument("--osc-port", type=int, default=9000, help="VRChat OSC target UDP port (default: 9000)")
    parser.add_argument("--sole-offset-mm", type=float, default=20.0, help="Shoe sole thickness below heel/toe in mm (default: 20.0)")
    parser.add_argument("--scale-factor", type=float, default=1.0, help="Unity world scale multiplier (default: 1.0)")
    parser.add_argument("--max-jump-m", type=float, default=0.28, help="Kinematic single-step jump gate in meters (default: 0.28)")
    parser.add_argument("--predict-ms", type=float, default=0.0, help="Extrapolate fast joints this far ahead to offset camera latency; 0 = off, 40 is a good start for 100-130 ms total delay; quicker but rougher motion (default: 0)")
    parser.add_argument("--output-hz", type=float, default=0.0, help="Send tracker poses at this rate, extrapolated up to 35 ms between camera results (live and video replay); 0 = once per result, otherwise at least twice the camera rate, try 120 (default: 0)")
    parser.add_argument("--max-hold-ms", type=float, default=150.0, help="Short occlusion hold duration in ms (default: 150.0)")
    parser.add_argument("--bone-length-tol", type=float, default=0.08, help="Kinematic bone-length constraint tolerance ratio; < 0 disables (default: 0.08)")
    parser.add_argument("--duration", type=float, default=0.0, help="Run duration in seconds; 0 = until quit (default: 0)")
    parser.add_argument("--stop-file", type=Path, default=None, help="Finish cleanly (close the recording, write the summary) as soon as this file exists; used by the launcher's Stop button")
    parser.add_argument("--no-gui", action="store_true", help="Disable OpenCV diagnostic GUI")
    parser.add_argument("--dry-run", action="store_true", help="Build OSC bundles without transmitting UDP packets")
    parser.add_argument("--record-raw", type=Path, default=None, help="Record raw triangulated 3D keypoints to .npz")
    parser.add_argument("--replay-raw", type=Path, default=None, help="Replay raw triangulated 3D keypoints from .npz")
    parser.add_argument("--record-video-dir", type=Path, default=None, help="Record synchronized dual-camera video session into directory")
    parser.add_argument("--replay-video-dir", type=Path, default=None, help="Replay synchronized dual-camera video session from directory instead of live cameras")
    parser.add_argument("--replay-realtime", action="store_true", help="Pace video session replay to original frame intervals (default: max speed)")
    parser.add_argument("--out-dir", type=Path, default=Path("stage2_out"), help="Output directory for stage2_summary.json")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPUExecutionProvider fallback if GPU is unavailable")
    parser.add_argument("--gestures", action=argparse.BooleanOptionalAction, default=True, help="Enable 3D hands-free macro-gestures (default: enabled)")
    parser.add_argument("--gestures-config", type=Path, default=Path("gestures_config.json"), help="Path to gestures_config.json")
    parser.add_argument("--no-beep", action="store_true", help="Disable Windows winsound.Beep audio feedback for gestures")
    parser.add_argument("--safe-hotkeys", action="store_true", help="Map GUI hotkeys to F1-F6 to avoid colliding with VR-Emulator-Driver")
    parser.add_argument("--blender-preview", action="store_true", help="Stream live 3D skeleton and trackers to Blender viewer over local UDP (default: off)")
    parser.add_argument("--blender-host", type=str, default=DEFAULT_BLENDER_HOST, help=f"Blender UDP target host (default: {DEFAULT_BLENDER_HOST})")
    parser.add_argument("--blender-port", type=int, default=DEFAULT_BLENDER_PORT, help=f"Blender UDP target port (default: {DEFAULT_BLENDER_PORT})")
    parser.add_argument("--web-remote", action="store_true", help="Enable lightweight LAN mobile PWA web remote (default: off)")
    parser.add_argument("--web-remote-port", type=int, default=DEFAULT_WEB_REMOTE_PORT, help=f"Web remote HTTP/WebSocket port (default: {DEFAULT_WEB_REMOTE_PORT})")
    args = parser.parse_args(argv)
    if args.record_video_dir is not None and args.replay_video_dir is not None:
        parser.error("--record-video-dir and --replay-video-dir cannot be used together.")
    if args.output_hz != 0.0 and not 60.0 <= args.output_hz <= 1000.0:
        parser.error("--output-hz must be 0 (off) or between 60 and 1000.")
    return args


@dataclass(slots=True)
class Stage2ControlState:
    """Mutable runtime control state shared between GUI hotkeys and Web Remote."""

    profile: str
    smooth_preset: str
    osc_enabled: bool = True
    delay_ms: float = 0.0
    last_event: str = "Ready"


def dispatch_remote_command(
    cmd: RemoteCommand,
    state: Stage2ControlState,
    *,
    now_s: float,
    calibrator: TposeCalibrator | None = None,
    skel_filter: SkeletonFilter | None = None,
    rig: VRChatRigSynthesizer | None = None,
    blender_rig: VRChatRigSynthesizer | None = None,
    osc: VRChatOSCSender | None = None,
    poses: dict[str, Any] | None = None,
    use_steamvr: bool = True,
    osc_gestures_enabled: bool = True,
    vrchat_calibrate_osc: str = "/input/QuickMenuToggleLeft",
    on_steamvr_recenter: Callable[[], tuple[bool, str]] | None = None,
    on_vrchat_calibrate: Callable[[], str] | None = None,
) -> str:
    """Apply a single RemoteCommand to the Stage 2 control state and components."""
    action = str(cmd.action).strip().lower()
    value = cmd.value

    if action == "tpose":
        if calibrator is not None:
            calibrator.start(now_s)
            msg = "T-pose countdown started (3.0s)"
            print(f"[web-remote] {msg}")
        else:
            msg = "T-pose unavailable in this mode"
        state.last_event = msg
        return msg

    if action == "toggle_pause":
        state.osc_enabled = not state.osc_enabled
        msg = f"Tracking {'ON' if state.osc_enabled else 'PAUSED'}"
        print(f"[web-remote] {msg}")
        state.last_event = msg
        return msg

    if action == "pause":
        state.osc_enabled = False
        state.last_event = "Tracking PAUSED"
        return state.last_event

    if action == "resume":
        state.osc_enabled = True
        state.last_event = "Tracking ON"
        return state.last_event

    if action in ("set_profile", "cycle_profile"):
        if action == "cycle_profile" or value is None:
            next_profile = PROFILE_CYCLE[(PROFILE_CYCLE.index(state.profile) + 1) % len(PROFILE_CYCLE)]
        else:
            cand = str(value).strip().lower()
            if cand not in TRACKER_PROFILES:
                state.last_event = f"Invalid profile: {cand}"
                return state.last_event
            next_profile = cand
        state.profile = next_profile
        msg = f"Profile -> {next_profile}"
        print(f"[web-remote] {msg}")
        state.last_event = msg
        return msg

    if action in ("set_smoothing", "cycle_smoothing"):
        smooth_aliases = {"low": "snappy", "balanced": "balanced", "high": "smooth"}
        if action == "cycle_smoothing" or value is None:
            next_preset = SMOOTH_PRESET_CYCLE[
                (SMOOTH_PRESET_CYCLE.index(state.smooth_preset) + 1) % len(SMOOTH_PRESET_CYCLE)
            ]
        else:
            raw_cand = str(value).strip().lower()
            cand = smooth_aliases.get(raw_cand, raw_cand)
            if cand not in SMOOTH_PRESETS:
                state.last_event = f"Invalid smoothing: {raw_cand}"
                return state.last_event
            next_preset = cand
        state.smooth_preset = next_preset
        if skel_filter is not None:
            skel_filter.set_preset(next_preset)
        if rig is not None:
            rig.set_preset(next_preset)
        if blender_rig is not None:
            blender_rig.set_preset(next_preset)
        msg = f"Smoothing -> {next_preset}"
        print(f"[web-remote] {msg}")
        state.last_event = msg
        return msg

    if action == "head_align":
        if not use_steamvr and osc is not None and poses and "head" in poses:
            osc.send_head_pulse(poses["head"])
            msg = "Head align pulse sent"
        elif use_steamvr:
            msg = "Head align skipped (SteamVR active)"
        else:
            msg = "Head pose unavailable"
        print(f"[web-remote] {msg}")
        state.last_event = msg
        return msg

    if action == "steamvr_recenter":
        recenter_fn = on_steamvr_recenter or try_openvr_recenter
        ok, detail = recenter_fn()
        msg = detail if ok else f"Recenter: {detail}"
        print(f"[web-remote] {msg}")
        state.last_event = msg
        return msg

    if action == "vrchat_calibrate":
        if on_vrchat_calibrate is not None:
            msg = on_vrchat_calibrate()
        elif osc is not None and osc_gestures_enabled:
            target_addr = str(value).strip() if value else vrchat_calibrate_osc
            if not target_addr.startswith("/"):
                target_addr = f"/input/{target_addr}"
            osc.trigger_input_pulse(target_addr, duration_ms=100.0, now_s=now_s)
            msg = f"VRChat calibrate pulse -> {target_addr}"
        else:
            msg = "VRChat calibrate suppressed (--no-osc-gestures)"
        print(f"[web-remote] {msg}")
        state.last_event = msg
        return msg

    state.last_event = f"Unknown action: {action}"
    return state.last_event


def _build_gesture_detector(args: argparse.Namespace) -> tuple[MacroGestureDetector | None, AudioFeedback]:
    beep_enabled = bool(
        not args.no_beep
        and not args.no_gui
        and args.replay_raw is None
        and args.replay_video_dir is None
    )
    audio_fb = AudioFeedback(enabled=beep_enabled)
    if not args.gestures:
        return None, audio_fb
    if not args.gestures_config.is_file():
        print(f"[gestures] WARNING: config not found ({args.gestures_config}); gestures disabled.", file=sys.stderr)
        return None, audio_fb
    detector = MacroGestureDetector.from_config_file(args.gestures_config, audio=audio_fb)
    enabled_names = [r.name for r in detector.rules]
    print(f"[gestures] Enabled ({len(enabled_names)}): {', '.join(enabled_names) if enabled_names else 'none'}")
    return detector, audio_fb


def _apply_gesture_events(
    events: list[Any],
    poses: dict[str, Any] | None,
    osc: VRChatOSCSender,
    telemetry: Stage2Telemetry,
    tracking_enabled: bool,
    now_s: float,
    tracker_backend: str = "osc",
    osc_gestures_enabled: bool = True,
) -> bool:
    for ev in events:
        telemetry.record_gesture(ev.name)
        if ev.action_type == "local":
            if ev.action == "head_pulse":
                if tracker_backend == "osc" and poses and "head" in poses and tracking_enabled:
                    osc.send_head_pulse(poses["head"])
                    print(f"[gesture] {ev.name} -> head_pulse")
                elif tracker_backend == "steamvr":
                    print(f"[gesture] {ev.name} -> head_pulse (skipped in steamvr backend)")
                else:
                    print(f"[gesture] {ev.name} -> head_pulse")
            elif ev.action == "toggle_osc_pause":
                tracking_enabled = not tracking_enabled
                print(f"[gesture] {ev.name} -> Tracker output {'ON' if tracking_enabled else 'PAUSED'}")
        elif ev.action_type == "osc_input":
            if osc_gestures_enabled:
                osc.trigger_input_pulse(ev.action, duration_ms=ev.pulse_ms, now_s=now_s)
                print(f"[gesture] {ev.name} -> {ev.action} (pulse {ev.pulse_ms:.0f}ms)")
            else:
                print(f"[gesture] {ev.name} -> {ev.action} (suppressed: --no-osc-gestures)")
    return tracking_enabled


def _read_cal_metadata(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("rb") as f:
        data = tomllib.load(f)
    meta = data.get("metadata", {})
    return dict(meta) if isinstance(meta, dict) else {}


def _warn_high_calibration_error(cal_meta: dict[str, Any]) -> None:
    error_px = cal_meta.get("reprojection_error_px")
    if isinstance(error_px, (int, float)) and error_px > MAX_CALIBRATION_ERROR_PX:
        print(
            f"[cal] WARNING: the calibration has a reprojection error of {error_px:.1f} px "
            f"(more than {MAX_CALIBRATION_ERROR_PX:g} px); 3D will be inaccurate, run Stereo Calibrate again",
            file=sys.stderr,
        )


def _live_source_warnings(src_a: int | str, src_b: int | str, sync_mode: str) -> list[str]:
    """Camera combinations that work, but not the way the settings suggest."""
    if is_twincam_url(src_a) != is_twincam_url(src_b):
        return [
            "only one camera is TwinCam: its frames carry the capture time, the other camera's the arrival time, so "
            "a delay measured before does not fit; run Delay / Sync Probe again for this pair"
        ]
    if is_twincam_url(src_a) and sync_mode == "fresh_a":
        fps_a, fps_b = (parse_twincam_url(str(src))[2]["fps"] for src in (src_a, src_b))
        if fps_b > fps_a:
            return [
                f"cam_b runs at {fps_b} FPS and cam_a at {fps_a}: tracking follows cam_a, so it stays at {fps_a} Hz; "
                f"raise the FPS of cam_a instead"
            ]
    return []


def _stop_requested(args: argparse.Namespace) -> bool:
    if args.stop_file is None or not args.stop_file.exists():
        return False
    print("[stop] Stop requested.")
    return True


def run_replay(args: argparse.Namespace) -> int:
    """Offline replay pipeline from a recorded raw 3D .npz file."""
    replayer = RawStreamReplayer(args.replay_raw)
    if len(replayer) == 0:
        raise RuntimeError(f"Replay file is empty: {args.replay_raw}")

    cal_meta = _read_cal_metadata(args.calibration)
    _warn_high_calibration_error(cal_meta)
    replay_cams = None
    if args.calibration.is_file():
        replay_cams = load_calibration(args.calibration)
        for idx, rcam in enumerate(replay_cams):
            suffix = "a" if idx == 0 else ("b" if idx == 1 else str(idx))
            for w in validate_intrinsics_sanity(
                rcam.K,
                (rcam.width, rcam.height),
                cam_label=f"cam_{suffix} ({rcam.name})",
            ):
                print(f"[cal] WARNING [{w['code']}]: {w['message']}", file=sys.stderr)

    alignment: WorldAlignment | None = None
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
        alignment.save(args.alignment)
        print(f"[align] Auto-calibrated alignment from first {n_boot} replay frames -> {args.alignment}")

    if alignment is not None and replay_cams is not None:
        for w in validate_alignment_sanity(alignment, replay_cams):
            print(f"[align] WARNING [{w['code']}]: {w['message']}", file=sys.stderr)

    skel_filter = SkeletonFilter(
        preset=args.smooth_preset,
        max_jump_m=args.max_jump_m,
        max_hold_ms=args.max_hold_ms,
        bone_lengths_m=alignment.bone_lengths_m,
        bone_length_tol=args.bone_length_tol,
    )
    rig = VRChatRigSynthesizer(preset=args.smooth_preset)
    use_steamvr = args.tracker_backend == "steamvr"
    steamvr = (
        SteamVRSlimeSender(pipe_name=args.steamvr_pipe, dry_run=args.dry_run)
        if use_steamvr
        else None
    )
    osc = VRChatOSCSender(
        host=args.osc_host,
        port=args.osc_port,
        dry_run=args.dry_run,
        enable_trackers=(not use_steamvr),
    )
    blender_sender = (
        BlenderUDPSender(host=args.blender_host, port=args.blender_port)
        if args.blender_preview
        else None
    )
    blender_rig = VRChatRigSynthesizer(preset=args.smooth_preset) if blender_sender is not None else None
    if blender_sender is not None:
        print(f"[blender] Preview UDP -> {args.blender_host}:{args.blender_port}")
    gesture_detector, audio_fb = _build_gesture_detector(args)
    telemetry = Stage2Telemetry(
        active_providers={"detector": ["replay"], "pose": ["replay"]},
        config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if not k.startswith("_")},
        sync_mode=args.sync_mode,
    )
    viewer = None if args.no_gui else Stage2Viewer(safe_hotkeys=args.safe_hotkeys)
    ctrl_state = Stage2ControlState(profile=str(args.profile), smooth_preset=str(args.smooth_preset))
    web_remote: WebRemoteServer | None = None
    if args.web_remote:
        web_remote = WebRemoteServer(
            port=args.web_remote_port,
            osc_host=args.osc_host,
            osc_port=args.osc_port,
            dry_run=args.dry_run,
        )
        lan_url = web_remote.start()
        print(f"[web-remote] LAN URL -> {lan_url}")
    head_pulse_sent = False
    last_remote_telem_ts = 0.0

    try:
        for frame in replayer:
            if _stop_requested(args):
                break
            t0 = time.perf_counter()
            osc.poll_input_pulses(now_s=frame.ts)
            unity_raw = alignment.cv_to_unity(frame.points_3d_cv_mm)
            filt = skel_filter.update(unity_raw, frame.valid, frame.ts)
            poses = rig.synthesize(
                filt.points_3d_m,
                filt.valid,
                frame.ts,
                profile=ctrl_state.profile,
                include_head=(not use_steamvr and args.head_align != "none"),
            )
            if web_remote is not None:
                for cmd in web_remote.poll_commands():
                    dispatch_remote_command(
                        cmd,
                        ctrl_state,
                        now_s=frame.ts,
                        calibrator=None,
                        skel_filter=skel_filter,
                        rig=rig,
                        blender_rig=blender_rig,
                        osc=osc,
                        poses=poses,
                        use_steamvr=use_steamvr,
                        osc_gestures_enabled=bool(args.osc_gestures),
                    )
            gesture_hud: GestureHudState | None = None
            if gesture_detector is not None:
                events, gesture_hud = gesture_detector.update(filt.points_3d_m, filt.valid, frame.ts)
                ctrl_state.osc_enabled = _apply_gesture_events(
                    events,
                    poses,
                    osc,
                    telemetry,
                    ctrl_state.osc_enabled,
                    frame.ts,
                    tracker_backend=args.tracker_backend,
                    osc_gestures_enabled=bool(args.osc_gestures),
                )

            sent = False
            if ctrl_state.osc_enabled:
                if steamvr is not None:
                    sent = steamvr.send_poses(poses, TRACKER_PROFILES[ctrl_state.profile])
                else:
                    sent = osc.send_trackers(
                        poses,
                        TRACKER_PROFILES[ctrl_state.profile],
                        include_head=(args.head_align == "continuous"),
                    )
                    if args.head_align == "pulse" and not head_pulse_sent and "head" in poses:
                        osc.send_head_pulse(poses["head"])
                        head_pulse_sent = True
            elif steamvr is not None:
                steamvr.send_poses({}, ())  # otherwise paused trackers stay frozen in SteamVR
            if blender_sender is not None and blender_rig is not None:
                blender_poses = blender_rig.synthesize(
                    filt.points_3d_m,
                    filt.valid,
                    frame.ts,
                    profile="8pt",
                    include_head=True,
                )
                blender_sender.send_frame(frame.ts, filt.points_3d_m, filt.valid, blender_poses)
            proc_ms = (time.perf_counter() - t0) * 1000.0

            telemetry.record_frame(
                ts=frame.ts,
                sync_ms=0.0,
                sync_err_ms=frame.sync_err_ms,
                infer_a_ms=0.0,
                infer_b_ms=0.0,
                dlt_ms=0.0,
                filter_rig_osc_ms=proc_ms,
                cam_a_cached=False,
                reproj_err_px=frame.reproj_err_px,
                tri_valid=frame.valid,
                raw_pts_cv_mm=frame.points_3d_cv_mm,
                raw_valid=frame.valid,
                filt_pts_unity_m=filt.points_3d_m,
                filt_valid=filt.valid,
                poses=poses,
                osc_sent=sent,
                rejected_outliers=filt.rejected_outliers,
                held_joints=filt.held_joints,
            )

            if viewer is not None:
                action = viewer.render(
                    img_a_rot=None,
                    img_b_rot=None,
                    cam_a=None,
                    cam_b=None,
                    cam_a_rot="none",
                    cam_b_rot="none",
                    kpts_a_rot=np.empty((0, 2)),
                    scores_a=np.empty((0,)),
                    bbox_a_rot=None,
                    used_yolox_a=False,
                    kpts_b_rot=np.empty((0, 2)),
                    scores_b=np.empty((0,)),
                    bbox_b_rot=None,
                    used_yolox_b=False,
                    reproj_a_raw=np.empty((0, 2)),
                    reproj_b_raw=np.empty((0, 2)),
                    tri_valid=frame.valid,
                    unity_pts_m=filt.points_3d_m,
                    unity_valid=filt.valid,
                    poses=poses,
                    min_score=args.min_score,
                    hz=telemetry.latest_hz,
                    roi_rate_pct=100.0,
                    sync_err_ms=frame.sync_err_ms,
                    reproj_med_px=telemetry.latest_reproj_median_px,
                    delay_ms=args.cam_a_delay_ms,
                    osc_enabled=ctrl_state.osc_enabled,
                    dry_run=args.dry_run,
                    profile=ctrl_state.profile,
                    smooth_preset=ctrl_state.smooth_preset,
                    bones_mm=telemetry.latest_filt_bones_mm,
                    gesture_hud=gesture_hud,
                    tracker_backend=args.tracker_backend,
                    steamvr_connected=(steamvr.connected if steamvr is not None else False),
                    osc_gestures_enabled=bool(args.osc_gestures),
                )
                if action.quit_requested:
                    break
            if web_remote is not None and (frame.ts - last_remote_telem_ts) >= 0.20:
                last_remote_telem_ts = frame.ts
                web_remote.update_telemetry(
                    {
                        "hz": round(float(telemetry.latest_hz), 1),
                        "cam_a_roi_pct": 100.0,
                        "cam_b_roi_pct": 100.0,
                        "steamvr_connected": bool(steamvr.connected if steamvr is not None else False),
                        "tracker_backend": args.tracker_backend,
                        "tracking_enabled": ctrl_state.osc_enabled,
                        "profile": ctrl_state.profile,
                        "smooth_preset": ctrl_state.smooth_preset,
                        "tpose_active": False,
                        "tpose_status": "",
                        "last_event": ctrl_state.last_event,
                    }
                )
    finally:
        if web_remote is not None:
            web_remote.stop()
        if viewer is not None:
            viewer.close()
        audio_fb.close()
        if steamvr is not None:
            steamvr.close()
        if blender_sender is not None:
            blender_sender.close()
        osc.close()

    steamvr_stats = steamvr.get_telemetry() if steamvr is not None else None
    telemetry.set_runtime_totals(
        {},
        osc.packets_sent,
        osc.messages_sent,
        osc.packets_dropped,
        steamvr_totals=steamvr_stats,
    )
    summary_path = telemetry.save_json(args.out_dir)
    summary = telemetry.build_summary()
    print(
        f"[replay-done] frames={summary['frames_processed']} | osc_packets={osc.packets_sent} | "
        f"summary={summary_path}"
    )
    return 0


def run_live(args: argparse.Namespace) -> int:
    """Live 2-camera (or recorded dual-video replay) Stage 2 VRChat OSC FBT pipeline."""
    video_reader: DualVideoReader | None = None
    video_recorder: DualVideoRecorder | None = None
    stream_a: CameraStream | None = None
    stream_b: CameraStream | None = None
    web_remote: WebRemoteServer | None = None
    viewer: Stage2Viewer | None = None
    audio_fb: AudioFeedback | None = None
    steamvr: SteamVRSlimeSender | None = None
    blender_sender: BlenderUDPSender | None = None
    osc: VRChatOSCSender | None = None
    upsampler: PoseUpsampler | None = None
    recorder: RawStreamRecorder | None = None
    telemetry: Stage2Telemetry | None = None
    tracker: RoiPoseTracker | None = None
    video_rec_stats: dict[str, Any] | None = None
    video_replay_stats: dict[str, Any] | None = None
    cal_path = Path(args.calibration)
    align_path = Path(args.alignment)
    pairs_read = 0
    replay_start_wall = 0.0

    try:
        if args.replay_video_dir is not None:
            video_reader = DualVideoReader(args.replay_video_dir)
            if not getattr(args, "_calibration_explicit", False) and video_reader.calibration_path is not None:
                cal_path = video_reader.calibration_path
            if not getattr(args, "_alignment_explicit", False) and video_reader.alignment_path is not None:
                align_path = video_reader.alignment_path
            print(
                f"[replay-video] Session -> {args.replay_video_dir} | pairs={len(video_reader)} | "
                f"realtime={bool(args.replay_realtime)} | cal={cal_path} | align={align_path}"
            )

        cameras = load_calibration(cal_path)
        cam_a, cam_b = cameras[0], cameras[1]
        src_a = args.cam0 if args.cam0 is not None else cam_a.effective_source
        src_b = args.cam1 if args.cam1 is not None else cam_b.effective_source
        if video_reader is not None:  # a session keeps the original calibration next to video of another size
            src_a = video_reader.meta.get("cam_a_source", cam_a.effective_source)
            src_b = video_reader.meta.get("cam_b_source", cam_b.effective_source)
        cam_a, cam_b = calibration_for_source(cam_a, src_a), calibration_for_source(cam_b, src_b)
        if video_reader is not None:
            for cam, side in ((cam_a, "a"), (cam_b, "b")):
                video_size = (video_reader.meta.get(f"width_{side}"), video_reader.meta.get(f"height_{side}"))
                if all(video_size) and video_size != (cam.width, cam.height):
                    raise ValueError(
                        f"Camera '{cam.name}': the recorded video is {video_size[0]}x{video_size[1]}, but the calibration "
                        f"is for {cam.width}x{cam.height}. Use the calibration this session was recorded with."
                    )
        # The limit is in pixels of the calibrated size, so it has to shrink or grow with the picture.
        max_reproj_px = args.max_reproj_px * min(
            cam_a.K[0, 0] / cameras[0].K[0, 0], cam_b.K[0, 0] / cameras[1].K[0, 0]
        )
        if max_reproj_px != args.max_reproj_px:
            print(f"[cal] Reprojection limit scaled with the picture: {args.max_reproj_px:g} -> {max_reproj_px:.1f} px")
        # TwinCam frames carry true capture times in one clock, so there is no delay left to compensate.
        if video_reader is not None:
            exact_sync = bool(video_reader.meta.get("exact_timestamps", False))
        else:
            exact_sync = is_twincam_url(src_a) and is_twincam_url(src_b)
        sync_delay_ms = 0.0 if exact_sync else float(args.cam_a_delay_ms)
        if exact_sync and video_reader is None:
            print("[sync] Exact capture timestamps (TwinCam): --cam-a-delay-ms is not used")
        if video_reader is None:
            for message in _live_source_warnings(src_a, src_b, args.sync_mode):
                print(f"[sync] WARNING: {message}", file=sys.stderr)
        time_aligner = KeypointTimeAligner(min_score=args.min_score) if exact_sync else None
        cal_meta = _read_cal_metadata(cal_path)
        _warn_high_calibration_error(cal_meta)
        cam_sep_mm = float(np.linalg.norm(cam_a.world_position - cam_b.world_position))
        cal_meta.setdefault("separation_mm", cam_sep_mm)

        src_a_desc = f"replay:{args.replay_video_dir}" if video_reader is not None else src_a
        src_b_desc = f"replay:{args.replay_video_dir}" if video_reader is not None else src_b
        print(
            f"[cal] Cam A: '{cam_a.name}' (src={src_a_desc}, {cam_a.width}x{cam_a.height}), "
            f"Cam B: '{cam_b.name}' (src={src_b_desc}, {cam_b.width}x{cam_b.height}), "
            f"separation={cam_sep_mm:.1f} mm"
        )
        for cam_obj, cam_label in ((cam_a, f"cam_a ({cam_a.name})"), (cam_b, f"cam_b ({cam_b.name})")):
            for w in validate_intrinsics_sanity(
                cam_obj.K,
                (cam_obj.width, cam_obj.height),
                cam_label=cam_label,
            ):
                print(f"[cal] WARNING [{w['code']}]: {w['message']}", file=sys.stderr)

        tracker = RoiPoseTracker(
            mode=args.mode,
            roi_pad=args.roi_pad,
            roi_min_joints=args.roi_min_joints,
            redetect_interval=args.redetect_interval,
            allow_cpu=args.allow_cpu,
            pose_tta=args.pose_tta,
        )
        providers = tracker.active_providers
        print(f"[ort] Active providers -> detector: {providers['detector']} | pose: {providers['pose']}")

        # Warm up ORT GPU kernels
        dummy_a = np.zeros((cam_a.height, cam_a.width, 3), dtype=np.uint8)
        _ = tracker.infer(rotate_image(dummy_a, args.cam_a_rotate), camera_key="warmup")
        tracker.warmup(cam_a.width, cam_a.height)
        tracker.reset_camera("warmup")
        tracker.roi_hits.clear()
        tracker.yolox_calls.clear()
        tracker.forced_lower_redetects.clear()

        alignment: WorldAlignment | None = None
        if align_path.is_file():
            alignment, warn = WorldAlignment.load(align_path, cal_meta)
            if warn:
                print(f"[align] WARNING: {warn}", file=sys.stderr)
            else:
                print(f"[align] Loaded T-pose alignment -> {align_path}")
            for w in validate_alignment_sanity(alignment, cameras):
                print(f"[align] WARNING [{w['code']}]: {w['message']}", file=sys.stderr)
        else:
            print(f"[align] {align_path} not found; press 'T' in GUI to capture T-pose.")

        calibrator = TposeCalibrator(
            countdown_s=3.0,
            target_frames=45,
            sole_offset_mm=args.sole_offset_mm,
            scale_factor=args.scale_factor,
            calibration_meta=cal_meta,
        )
        skel_filter = SkeletonFilter(
            preset=args.smooth_preset,
            max_jump_m=args.max_jump_m,
            max_hold_ms=args.max_hold_ms,
            bone_lengths_m=alignment.bone_lengths_m if alignment is not None else None,
            bone_length_tol=args.bone_length_tol,
        )
        predictor = MotionPredictor(lead_ms=args.predict_ms)
        rig = VRChatRigSynthesizer(preset=args.smooth_preset)
        use_steamvr = args.tracker_backend == "steamvr"
        steamvr = (
            SteamVRSlimeSender(pipe_name=args.steamvr_pipe, dry_run=args.dry_run)
            if use_steamvr
            else None
        )
        osc = VRChatOSCSender(
            host=args.osc_host,
            port=args.osc_port,
            dry_run=args.dry_run,
            enable_trackers=(not use_steamvr),
        )
        send_trackers = (
            steamvr.send_poses
            if steamvr is not None
            else partial(osc.send_trackers, include_head=(args.head_align == "continuous"))
        )
        if args.output_hz > 0.0:
            upsampler = PoseUpsampler(send_trackers, args.output_hz)
        blender_sender = (
            BlenderUDPSender(host=args.blender_host, port=args.blender_port)
            if args.blender_preview
            else None
        )
        blender_rig = VRChatRigSynthesizer(preset=args.smooth_preset) if blender_sender is not None else None
        if blender_sender is not None:
            print(f"[blender] Preview UDP -> {args.blender_host}:{args.blender_port}")
        print(
            f"[backend] tracker={args.tracker_backend} "
            f"({'pipe=' + args.steamvr_pipe if use_steamvr else f'osc={args.osc_host}:{args.osc_port}'}) | "
            f"osc_gestures={'ON' if args.osc_gestures else 'OFF'}"
        )
        gesture_detector, audio_fb = _build_gesture_detector(args)
        recorder = RawStreamRecorder() if args.record_raw is not None else None
        if video_reader is None and args.record_video_dir is not None:
            video_recorder = DualVideoRecorder(
                args.record_video_dir,
                fps=30.0,
                calibration_path=cal_path,
                alignment_path=align_path,
                meta={
                    "sync_mode": args.sync_mode,
                    "cam_a_delay_ms": sync_delay_ms,
                    "exact_timestamps": exact_sync,
                    "max_sync_err_ms": float(args.max_sync_err_ms),
                    "cam_a_rotate": args.cam_a_rotate,
                    "cam_b_rotate": args.cam_b_rotate,
                    "cam_a_name": cam_a.name,
                    "cam_b_name": cam_b.name,
                    "cam_a_source": src_a,
                    "cam_b_source": src_b,
                },
            )
            print(f"[rec-video] Recording synchronized session -> {args.record_video_dir}")

        ctrl_state = Stage2ControlState(
            profile=str(args.profile),
            smooth_preset=str(args.smooth_preset),
            osc_enabled=True,
            delay_ms=sync_delay_ms,
        )
        if args.web_remote:
            web_remote = WebRemoteServer(
                port=args.web_remote_port,
                osc_host=args.osc_host,
                osc_port=args.osc_port,
                dry_run=args.dry_run,
            )
            lan_url = web_remote.start()
            print(f"[web-remote] LAN URL -> {lan_url}")

        telemetry_cfg = {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if not k.startswith("_")
        }
        telemetry_cfg["calibration_resolved"] = str(cal_path)
        telemetry_cfg["alignment_resolved"] = str(align_path)
        telemetry = Stage2Telemetry(
            active_providers=providers,
            config=telemetry_cfg,
            sync_mode=args.sync_mode,
        )
        telemetry.frame_age_from = "capture" if is_twincam_url(src_a) else "arrival"

        fresh_buf: FreshASyncBuffer | None = None
        legacy_buf: SyncBuffer | None = None
        pair_iter = None
        if video_reader is not None:
            pair_iter = video_reader.iter_pairs(realtime=bool(args.replay_realtime))
            replay_start_wall = time.perf_counter()
        elif args.sync_mode == "fresh_a":
            fresh_buf = FreshASyncBuffer(
                maxlen_a=60, maxlen_b=120, max_backlog_age_s=0.25, exact_timestamps=exact_sync
            )
            stream_a = CameraStream(cam_a, target_fps=30, buffer_size=60, on_frame_buffer=fresh_buf, source=src_a)
            stream_b = CameraStream(cam_b, target_fps=60, buffer_size=120, on_frame_buffer=fresh_buf.make_b_sink(), source=src_b)
        else:
            legacy_buf = SyncBuffer(maxlen=45)
            stream_a = CameraStream(cam_a, target_fps=30, buffer_size=45, on_frame_buffer=legacy_buf, source=src_a)
            stream_b = CameraStream(cam_b, target_fps=60, buffer_size=4, on_frame_buffer=None, source=src_b)

        viewer = None if args.no_gui else Stage2Viewer(safe_hotkeys=args.safe_hotkeys)
        cached_a_id = -1
        cached_a_pose = None
        cached_a_raw_kpts = None
        cached_a_img = None

        t_start = time.perf_counter()
        last_log_ts = t_start
        last_remote_telem_ts = 0.0
        skipped_a_at_start = 0
        last_poses: dict[str, Any] | None = None
        while True:
            now = time.perf_counter()
            if video_reader is None:
                osc.poll_input_pulses(now_s=now)
            if web_remote is not None:
                for cmd in web_remote.poll_commands():
                    dispatch_remote_command(
                        cmd,
                        ctrl_state,
                        now_s=now,
                        calibrator=calibrator,
                        skel_filter=skel_filter,
                        rig=rig,
                        blender_rig=blender_rig,
                        osc=osc,
                        poses=last_poses,
                        use_steamvr=use_steamvr,
                        osc_gestures_enabled=bool(args.osc_gestures),
                    )
            if args.duration > 0.0 and (now - t_start) >= args.duration:
                break
            if _stop_requested(args):
                break

            if pair_iter is not None:
                try:
                    pair = next(pair_iter)
                except StopIteration:
                    break
            elif fresh_buf is not None:
                pair = fresh_buf.pop_pair(delay_ms=ctrl_state.delay_ms, max_sync_err_ms=args.max_sync_err_ms, timeout_s=0.05)
            else:
                assert stream_b is not None
                fb = stream_b.wait_latest(timeout_s=0.05)
                pair = legacy_buf.match(fb, delay_ms=ctrl_state.delay_ms, max_sync_err_ms=args.max_sync_err_ms) if fb is not None and legacy_buf is not None else None

            if pair is None:
                telemetry.record_sync_miss()
                continue

            if fresh_buf is not None:
                if telemetry.cam_a_frames_skipped is None:  # frames that waited for cam_b to open do not count
                    skipped_a_at_start = fresh_buf.dropped_stale_a
                telemetry.cam_a_frames_skipped = fresh_buf.dropped_stale_a - skipped_a_at_start

            if video_reader is not None:
                pairs_read += 1
            if video_recorder is not None:
                video_recorder.record(pair)

            frame_a, frame_b = pair.frame_a, pair.frame_b
            if video_reader is None and args.sync_mode == "latest_b" and frame_a.frame_id == cached_a_id and cached_a_pose is not None:
                pose_a = cached_a_pose
                kpts_a_raw = cached_a_raw_kpts
                img_a_rot = cached_a_img if cached_a_img is not None else rotate_image(frame_a.image, args.cam_a_rotate)
                infer_a_ms = 0.0
                cam_a_cached = True
                img_b_rot = rotate_image(frame_b.image, args.cam_b_rotate)
                pose_b = tracker.infer(img_b_rot, camera_key="cam_b")
            else:
                img_a_rot = rotate_image(frame_a.image, args.cam_a_rotate)
                img_b_rot = rotate_image(frame_b.image, args.cam_b_rotate)
                pair_poses = tracker.infer_batch({"cam_a": img_a_rot, "cam_b": img_b_rot})
                pose_a, pose_b = pair_poses["cam_a"], pair_poses["cam_b"]
                kpts_a_raw = unrotate_points(pose_a.keypoints, cam_a.width, cam_a.height, args.cam_a_rotate)
                cached_a_id = frame_a.frame_id
                cached_a_pose = pose_a
                cached_a_raw_kpts = kpts_a_raw
                cached_a_img = img_a_rot if not args.no_gui else None
                infer_a_ms = pose_a.infer_ms
                cam_a_cached = False

            kpts_b_raw = unrotate_points(pose_b.keypoints, cam_b.width, cam_b.height, args.cam_b_rotate)

            if time_aligner is not None:
                kpts_b_raw = time_aligner.align(kpts_b_raw, pose_b.scores, pair.frame_b.ts, pair.frame_a.ts)

            t_dlt0 = time.perf_counter()
            tri = triangulate_keypoints(
                kpts_a_raw,
                pose_a.scores,
                kpts_b_raw,
                pose_b.scores,
                cam_a,
                cam_b,
                min_score=args.min_score,
                max_reproj_px=max_reproj_px,
            )
            dlt_ms = (time.perf_counter() - t_dlt0) * 1000.0

            frame_ts = float(pair.frame_a.ts) if video_reader is not None or exact_sync else time.perf_counter()
            if video_reader is not None:
                osc.poll_input_pulses(now_s=frame_ts)
            if recorder is not None:
                recorder.append(frame_ts, tri.points_3d, tri.valid, tri.reproj_err_px, pair.sync_err_ms)

            new_align = calibrator.step(tri.points_3d, tri.valid, now_s=frame_ts)
            if new_align is not None:
                alignment = new_align
                alignment.save(align_path)
                if video_recorder is not None:
                    video_recorder.update_alignment(align_path)
                skel_filter.set_bone_lengths(alignment.bone_lengths_m)
                skel_filter.reset()
                predictor.reset()
                rig.reset()
                if upsampler is not None:
                    upsampler.reset()
                if blender_rig is not None:
                    blender_rig.reset()
                if gesture_detector is not None:
                    gesture_detector.reset()
                print(f"[align] Saved T-pose alignment -> {align_path}")
                for w in validate_alignment_sanity(alignment, cameras):
                    print(f"[align] WARNING [{w['code']}]: {w['message']}", file=sys.stderr)

            t_fro0 = time.perf_counter()
            unity_pts_m: np.ndarray | None = None
            unity_valid: np.ndarray | None = None
            poses: dict[str, Any] | None = None
            gesture_hud: GestureHudState | None = None
            osc_sent = False
            rejected_outliers = 0
            held_joints = 0
            frame_age_ms: float | None = None

            if alignment is not None:
                unity_raw = alignment.cv_to_unity(tri.points_3d)
                sv_rays = extract_single_view_rays(
                    kpts_a_raw,
                    pose_a.scores,
                    kpts_b_raw,
                    pose_b.scores,
                    tri.valid,
                    cam_a,
                    cam_b,
                    alignment,
                    min_score=max(0.55, float(args.min_score)),
                )
                filt = skel_filter.update(unity_raw, tri.valid, frame_ts, single_view_rays=sv_rays)
                unity_pts_m = filt.points_3d_m
                unity_valid = filt.valid
                rejected_outliers = filt.rejected_outliers
                held_joints = filt.held_joints
                out_pts_m = predictor.update(filt.points_3d_m, filt.valid, frame_ts)
                poses = rig.synthesize(
                    out_pts_m,
                    filt.valid,
                    frame_ts,
                    profile=ctrl_state.profile,
                    include_head=(not use_steamvr and args.head_align != "none"),
                )
                last_poses = poses
                if gesture_detector is not None:
                    events, gesture_hud = gesture_detector.update(filt.points_3d_m, filt.valid, frame_ts)
                    ctrl_state.osc_enabled = _apply_gesture_events(
                        events,
                        poses,
                        osc,
                        telemetry,
                        ctrl_state.osc_enabled,
                        # Releases are polled with the clock in live runs, and frame_ts can be 100 ms behind it.
                        frame_ts if video_reader is not None else time.perf_counter(),
                        tracker_backend=args.tracker_backend,
                        osc_gestures_enabled=bool(args.osc_gestures),
                    )
                if not use_steamvr and new_align is not None and args.head_align == "pulse" and ctrl_state.osc_enabled and "head" in poses:
                    osc.send_head_pulse(poses["head"])
                if ctrl_state.osc_enabled:
                    active_ids = TRACKER_PROFILES[ctrl_state.profile]
                    if upsampler is not None:
                        osc_sent = upsampler.submit(poses, active_ids, frame_ts)
                    else:
                        osc_sent = send_trackers(poses, active_ids)
                elif steamvr is not None:
                    if upsampler is not None:
                        upsampler.reset()
                    steamvr.send_poses({}, ())  # otherwise paused trackers stay frozen in SteamVR
                if video_reader is None:
                    frame_age_ms = (time.perf_counter() - frame_a.ts) * 1000.0
                if blender_sender is not None and blender_rig is not None:
                    blender_poses = blender_rig.synthesize(
                        out_pts_m,
                        filt.valid,
                        frame_ts,
                        profile="8pt",
                        include_head=True,
                    )
                    blender_sender.send_frame(frame_ts, out_pts_m, filt.valid, blender_poses)

            fro_ms = (time.perf_counter() - t_fro0) * 1000.0

            telemetry.record_frame(
                ts=frame_ts,
                sync_ms=pair.sync_lookup_ms,
                sync_err_ms=pair.sync_err_ms,
                infer_a_ms=infer_a_ms,
                infer_b_ms=pose_b.infer_ms,
                dlt_ms=dlt_ms,
                filter_rig_osc_ms=fro_ms,
                cam_a_cached=cam_a_cached,
                reproj_err_px=tri.reproj_err_px,
                tri_valid=tri.valid,
                raw_pts_cv_mm=tri.points_3d,
                raw_valid=tri.valid,
                filt_pts_unity_m=unity_pts_m,
                filt_valid=unity_valid,
                poses=poses,
                osc_sent=osc_sent,
                rejected_outliers=rejected_outliers,
                held_joints=held_joints,
                frame_age_ms=frame_age_ms,
            )

            stats = tracker.get_stats()
            hits = sum(int(v["roi_hits"]) for v in stats.values())
            yols = sum(int(v["yolox_calls"]) for v in stats.values())
            roi_pct = 100.0 * hits / max(1, hits + yols)
            cam_a_stats = stats.get("cam_a", {})
            cam_b_stats = stats.get("cam_b", {})
            cam_a_roi_pct = float(cam_a_stats.get("roi_hit_rate", 0.0)) * 100.0
            cam_b_roi_pct = float(cam_b_stats.get("roi_hit_rate", 0.0)) * 100.0

            if web_remote is not None and (now - last_remote_telem_ts) >= 0.20:
                last_remote_telem_ts = now
                web_remote.update_telemetry(
                    {
                        "hz": round(float(telemetry.latest_hz), 1),
                        "cam_a_roi_pct": round(cam_a_roi_pct, 1),
                        "cam_b_roi_pct": round(cam_b_roi_pct, 1),
                        "steamvr_connected": bool(steamvr.connected if steamvr is not None else False),
                        "tracker_backend": args.tracker_backend,
                        "tracking_enabled": ctrl_state.osc_enabled,
                        "profile": ctrl_state.profile,
                        "smooth_preset": ctrl_state.smooth_preset,
                        "tpose_active": calibrator.is_active,
                        "tpose_status": calibrator.status_text(frame_ts),
                        "last_event": ctrl_state.last_event,
                    }
                )

            age = f"{frame_age_ms:.0f} ms" if frame_age_ms is not None else "N/A"
            if viewer is not None:
                action = viewer.render(
                    img_a_rot=img_a_rot,
                    img_b_rot=img_b_rot,
                    cam_a=cam_a,
                    cam_b=cam_b,
                    cam_a_rot=args.cam_a_rotate,
                    cam_b_rot=args.cam_b_rotate,
                    kpts_a_rot=pose_a.keypoints if pose_a.detected else np.empty((0, 2)),
                    scores_a=pose_a.scores if pose_a.detected else np.empty((0,)),
                    bbox_a_rot=pose_a.bbox,
                    used_yolox_a=pose_a.used_yolox,
                    kpts_b_rot=pose_b.keypoints if pose_b.detected else np.empty((0, 2)),
                    scores_b=pose_b.scores if pose_b.detected else np.empty((0,)),
                    bbox_b_rot=pose_b.bbox,
                    used_yolox_b=pose_b.used_yolox,
                    reproj_a_raw=tri.proj_a,
                    reproj_b_raw=tri.proj_b,
                    tri_valid=tri.valid,
                    unity_pts_m=unity_pts_m,
                    unity_valid=unity_valid,
                    poses=poses,
                    min_score=args.min_score,
                    hz=telemetry.latest_hz,
                    roi_rate_pct=roi_pct,
                    sync_err_ms=pair.sync_err_ms,
                    reproj_med_px=telemetry.latest_reproj_median_px,
                    delay_ms=ctrl_state.delay_ms,
                    osc_enabled=ctrl_state.osc_enabled,
                    dry_run=args.dry_run,
                    profile=ctrl_state.profile,
                    smooth_preset=ctrl_state.smooth_preset,
                    bones_mm=telemetry.latest_filt_bones_mm,
                    tpose_banner=calibrator.status_text(frame_ts),
                    gesture_hud=gesture_hud,
                    tracker_backend=args.tracker_backend,
                    steamvr_connected=(steamvr.connected if steamvr is not None else False),
                    osc_gestures_enabled=bool(args.osc_gestures),
                )
                if action.quit_requested:
                    break
                if video_reader is None and (now - last_log_ts) >= 0.5:
                    last_log_ts = now
                    cv2.setWindowTitle(
                        viewer.WINDOW_NAME,
                        f"{viewer.WINDOW_NAME} | frame age {age} | skipped cam_a frames {telemetry.cam_a_frames_skipped or 0}",
                    )
                if action.start_tpose:
                    calibrator.start(frame_ts)
                    print("[align] T-pose countdown started (3.0s)...")
                if action.send_head_pulse and poses and "head" in poses:
                    if not use_steamvr:
                        osc.send_head_pulse(poses["head"])
                        print("[osc] Sent manual /tracking/trackers/head pulse.")
                    else:
                        print("[steamvr] head_pulse ignored (SteamVR handles HMD alignment).")
                if action.cycle_profile:
                    ctrl_state.profile = PROFILE_CYCLE[(PROFILE_CYCLE.index(ctrl_state.profile) + 1) % len(PROFILE_CYCLE)]
                    print(f"[rig] Profile -> {ctrl_state.profile}")
                if action.cycle_smooth:
                    ctrl_state.smooth_preset = SMOOTH_PRESET_CYCLE[(SMOOTH_PRESET_CYCLE.index(ctrl_state.smooth_preset) + 1) % len(SMOOTH_PRESET_CYCLE)]
                    skel_filter.set_preset(ctrl_state.smooth_preset)
                    rig.set_preset(ctrl_state.smooth_preset)
                    if blender_rig is not None:
                        blender_rig.set_preset(ctrl_state.smooth_preset)
                    print(f"[filter] Smoothing preset -> {ctrl_state.smooth_preset}")
                if action.delay_delta_ms != 0.0:
                    ctrl_state.delay_ms += action.delay_delta_ms
                    print(f"[sync] cam_a_delay_ms -> {ctrl_state.delay_ms:.1f} ms")
                if action.toggle_osc:
                    ctrl_state.osc_enabled = not ctrl_state.osc_enabled
                    print(f"[osc] Sending -> {'ON' if ctrl_state.osc_enabled else 'PAUSED'}")
            elif (now - last_log_ts) >= 2.0:
                last_log_ts = now
                rep = f"{telemetry.latest_reproj_median_px:.2f}px" if np.isfinite(telemetry.latest_reproj_median_px) else "N/A"
                tag = "replay-video" if video_reader is not None else "live"
                print(
                    f"[{tag}] {telemetry.latest_hz:4.1f} Hz | ROI={roi_pct:5.1f}% | "
                    f"infer=({infer_a_ms:4.1f},{pose_b.infer_ms:4.1f})ms | reproj={rep}"
                    + (f" | age={age} | skipped_a={telemetry.cam_a_frames_skipped or 0}" if video_reader is None else "")
                )
    except KeyboardInterrupt:
        print("\n[stop] Interrupted by user.")
    finally:
        # First, so that the trackers do not hang frozen in SteamVR while a recording is being saved.
        if upsampler is not None:
            upsampler.close()
        if steamvr is not None:
            steamvr.close()
        if web_remote is not None:
            web_remote.stop()
        if viewer is not None:
            viewer.close()
        if audio_fb is not None:
            audio_fb.close()
        if stream_b is not None:
            stream_b.close()
        if stream_a is not None:
            stream_a.close()
        if video_recorder is not None:
            video_rec_stats = video_recorder.close()
            print(
                f"[rec-video] Saved {video_rec_stats['frames_written']} pairs "
                f"(dropped={video_rec_stats['frames_dropped']}, codec={video_rec_stats['codec']}) -> "
                f"{video_rec_stats['output_dir']}"
            )
        if video_reader is not None:
            replay_elapsed_s = max(0.0, time.perf_counter() - replay_start_wall) if replay_start_wall > 0.0 else 0.0
            replay_fps = (pairs_read / replay_elapsed_s) if replay_elapsed_s > 0.0 else 0.0
            video_replay_stats = {
                "session_dir": str(video_reader.session_dir),
                "pairs_total": len(video_reader),
                "pairs_read": pairs_read,
                "realtime": bool(args.replay_realtime),
                "wall_elapsed_s": round(replay_elapsed_s, 3),
                "replay_fps": round(replay_fps, 2),
                "calibration_path": str(cal_path),
                "alignment_path": str(align_path),
            }
            video_reader.close()
            print(
                f"[replay-video] Read {pairs_read}/{video_replay_stats['pairs_total']} pairs "
                f"in {replay_elapsed_s:.2f}s ({replay_fps:.1f} pairs/s, realtime={bool(args.replay_realtime)})"
            )
        if blender_sender is not None:
            blender_sender.close()
        if osc is not None:
            osc.close()
        if recorder is not None and args.record_raw is not None:
            saved = recorder.save(args.record_raw)
            print(f"[rec] Saved {len(recorder)} raw 3D frames -> {saved}")

    assert telemetry is not None and tracker is not None and osc is not None
    telemetry.config["cam_a_delay_ms_final"] = ctrl_state.delay_ms
    telemetry.config["profile_final"] = ctrl_state.profile
    telemetry.config["smooth_preset_final"] = ctrl_state.smooth_preset
    telemetry.video_recording = video_rec_stats
    telemetry.video_replay = video_replay_stats
    steamvr_stats = steamvr.get_telemetry() if steamvr is not None else None
    telemetry.set_runtime_totals(
        tracker.get_stats(),
        osc.packets_sent,
        osc.messages_sent,
        osc.packets_dropped,
        steamvr_totals=steamvr_stats,
    )
    summary_path = telemetry.save_json(args.out_dir)
    summary = telemetry.build_summary()
    print(
        f"[done] frames={summary['frames_processed']} | 3D={summary['effective_3d_hz']} Hz | "
        f"cache_hits={summary['cam_a_cache_hits']} | ROI={summary['roi_tracking']['overall_roi_hit_rate']*100:.1f}% | "
        f"summary={summary_path}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.replay_raw is not None:
        return run_replay(args)
    return run_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
