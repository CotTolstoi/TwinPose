"""Stage 2 OpenCV diagnostic GUI with ROI boxes, Unity 3D gizmos, and live hotkeys."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from tracker_stage1.calibration import (
    HALPE26_SKELETON_LINKS,
    CameraCalibration,
    rotate_points,
)
from .gestures import GestureHudState
from .rig import TrackerPose


@dataclass(slots=True)
class Stage2ViewerAction:
    """User actions decoded from Stage 2 diagnostic window hotkeys."""

    quit_requested: bool = False
    start_tpose: bool = False
    send_head_pulse: bool = False
    cycle_profile: bool = False
    cycle_smooth: bool = False
    delay_delta_ms: float = 0.0
    toggle_osc: bool = False


class Stage2Viewer:
    """Single-window diagnostic GUI for Stage 2 FBT calibration, ROI, and OSC."""

    WINDOW_NAME = "VRChat FBT - Stage 2 Diagnostic"

    def __init__(self, target_panel_height: int = 500, safe_hotkeys: bool = False) -> None:
        self.target_panel_height = target_panel_height
        self.safe_hotkeys = bool(safe_hotkeys)
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)

    @staticmethod
    def decode_key(key_ex: int, safe_hotkeys: bool = False) -> Stage2ViewerAction:
        """Decode OpenCV waitKeyEx code into viewer action (supports F1-F6 safe hotkeys)."""
        action = Stage2ViewerAction()
        if key_ex < 0:
            return action

        low = key_ex & 0xFF
        # Windows/GTK OpenCV F1..F6 codes
        if key_ex in (0x700000, 0xFFBE):
            action.start_tpose = True
            return action
        if key_ex in (0x710000, 0xFFBF):
            action.send_head_pulse = True
            return action
        if key_ex in (0x720000, 0xFFC0):
            action.cycle_profile = True
            return action
        if key_ex in (0x730000, 0xFFC1):
            action.cycle_smooth = True
            return action
        if key_ex in (0x740000, 0xFFC2):
            action.toggle_osc = True
            return action
        if key_ex in (0x750000, 0xFFC3) or low == 27:
            action.quit_requested = True
            return action
        if low == ord("["):
            action.delay_delta_ms = -2.0
            return action
        if low == ord("]"):
            action.delay_delta_ms = 2.0
            return action

        if not safe_hotkeys:
            if low in (ord("q"), ord("Q")):
                action.quit_requested = True
            elif low in (ord("t"), ord("T")):
                action.start_tpose = True
            elif low in (ord("h"), ord("H")):
                action.send_head_pulse = True
            elif low in (ord("p"), ord("P")):
                action.cycle_profile = True
            elif low in (ord("f"), ord("F")):
                action.cycle_smooth = True
            elif low in (ord("o"), ord("O")):
                action.toggle_osc = True
        return action

    @staticmethod
    def _resize_to_height(img: np.ndarray, height: int) -> tuple[np.ndarray, float]:
        h, w = img.shape[:2]
        if h == height:
            return img.copy(), 1.0
        scale = height / float(h)
        new_w = max(1, int(round(w * scale)))
        return cv2.resize(img, (new_w, height), interpolation=cv2.INTER_LINEAR), scale

    @staticmethod
    def _draw_cam_overlay(
        canvas: np.ndarray,
        scale: float,
        kpts_rot: np.ndarray,
        scores: np.ndarray,
        bbox_rot: np.ndarray | None,
        used_yolox: bool,
        reproj_raw: np.ndarray,
        valid_3d: np.ndarray,
        raw_w: int,
        raw_h: int,
        rot_mode: str,
        min_score: float,
        title: str,
    ) -> None:
        if bbox_rot is not None:
            x1, y1, x2, y2 = (bbox_rot * scale).astype(int)
            box_color = (0, 220, 255) if used_yolox else (60, 235, 90)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2, cv2.LINE_AA)
            tag = "YOLOX" if used_yolox else "ROI"
            cv2.putText(
                canvas,
                tag,
                (max(4, x1), max(42, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                box_color,
                1,
                cv2.LINE_AA,
            )

        if kpts_rot.size > 0 and scores.size > 0:
            pts_scaled = kpts_rot * scale
            for ia, ib, color in HALPE26_SKELETON_LINKS:
                if scores[ia] >= min_score and scores[ib] >= min_score:
                    pa = (int(round(pts_scaled[ia, 0])), int(round(pts_scaled[ia, 1])))
                    pb = (int(round(pts_scaled[ib, 0])), int(round(pts_scaled[ib, 1])))
                    cv2.line(canvas, pa, pb, color, 2, cv2.LINE_AA)
            for i in range(kpts_rot.shape[0]):
                if scores[i] >= min_score:
                    p = (int(round(pts_scaled[i, 0])), int(round(pts_scaled[i, 1])))
                    cv2.circle(canvas, p, 3, (0, 255, 255), -1, cv2.LINE_AA)

        if reproj_raw.size > 0 and np.any(valid_3d):
            reproj_view = rotate_points(reproj_raw, raw_w, raw_h, rot_mode) * scale
            for i in np.flatnonzero(valid_3d):
                rx, ry = reproj_view[i]
                if np.isfinite(rx) and np.isfinite(ry):
                    cv2.circle(canvas, (int(round(rx)), int(round(ry))), 4, (255, 0, 255), 1, cv2.LINE_AA)

        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 26), (18, 18, 18), -1)
        cv2.putText(canvas, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 235, 235), 1, cv2.LINE_AA)

    @staticmethod
    def _draw_unity_panels(
        panel_w: int,
        panel_h: int,
        unity_pts_m: np.ndarray | None,
        unity_valid: np.ndarray | None,
        poses: dict[str, TrackerPose] | None,
        tpose_banner: str,
    ) -> np.ndarray:
        panel = np.full((panel_h, panel_w, 3), 22, dtype=np.uint8)
        half_h = panel_h // 2
        cv2.line(panel, (0, half_h), (panel_w, half_h), (65, 65, 65), 1)
        cv2.putText(panel, "Unity Front (X-Y m)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 225, 255), 1, cv2.LINE_AA)
        cv2.putText(panel, "Unity Top-Down (X-Z m)", (10, half_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 255, 220), 1, cv2.LINE_AA)

        if unity_pts_m is None or unity_valid is None or not np.any(unity_valid):
            msg = tpose_banner or "Press 'T' for T-Pose Align"
            cv2.putText(panel, msg, (16, half_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (90, 210, 255), 1, cv2.LINE_AA)
            return panel

        # Fixed human-scale Unity viewport: X in [-1.2, +1.2], Y in [-0.15, 2.05], Z in [-1.2, +1.2]
        scale_xy = min((panel_w - 30) / 2.4, (half_h - 36) / 2.2)
        scale_xz = min((panel_w - 30) / 2.4, (half_h - 36) / 2.4)

        def proj_front(p: np.ndarray) -> tuple[int, int]:
            px = int(round(panel_w * 0.5 + p[0] * scale_xy))
            py = int(round(half_h - 18 - p[1] * scale_xy))
            return px, py

        def proj_top(p: np.ndarray) -> tuple[int, int]:
            px = int(round(panel_w * 0.5 + p[0] * scale_xz))
            py = int(round(half_h + half_h * 0.54 - p[2] * scale_xz))
            return px, py

        # Draw Y=0 floor line in Front view and origin cross in Top-Down view
        fl_y = proj_front(np.array([0.0, 0.0, 0.0]))[1]
        cv2.line(panel, (12, fl_y), (panel_w - 12, fl_y), (95, 95, 130), 1, cv2.LINE_AA)
        ox, oz = proj_top(np.array([0.0, 0.0, 0.0]))
        cv2.drawMarker(panel, (ox, oz), (95, 95, 130), cv2.MARKER_CROSS, 10, 1)

        for ia, ib, color in HALPE26_SKELETON_LINKS:
            if unity_valid[ia] and unity_valid[ib]:
                pa = unity_pts_m[ia]
                pb = unity_pts_m[ib]
                cv2.line(panel, proj_front(pa), proj_front(pb), color, 2, cv2.LINE_AA)
                cv2.line(panel, proj_top(pa), proj_top(pb), color, 2, cv2.LINE_AA)

        if poses:
            axis_len = 0.14
            axis_colors = ((0, 0, 255), (0, 255, 0), (255, 0, 0))  # +X Red, +Y Green, +Z Blue
            for tid, tp in poses.items():
                if not tp.valid:
                    continue
                p0 = tp.position_m
                f0 = proj_front(p0)
                t0 = proj_top(p0)
                cv2.circle(panel, f0, 4, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(panel, t0, 4, (255, 255, 255), -1, cv2.LINE_AA)
                for col_idx in range(3):
                    p1 = p0 + tp.rotation_matrix[:, col_idx] * axis_len
                    cv2.line(panel, f0, proj_front(p1), axis_colors[col_idx], 2, cv2.LINE_AA)
                    cv2.line(panel, t0, proj_top(p1), axis_colors[col_idx], 2, cv2.LINE_AA)
                cv2.putText(panel, tid, (f0[0] + 5, f0[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 235, 235), 1, cv2.LINE_AA)

        if tpose_banner:
            cv2.rectangle(panel, (8, half_h - 32), (panel_w - 8, half_h - 4), (0, 90, 170), -1)
            cv2.putText(panel, tpose_banner, (14, half_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

        return panel

    def render(
        self,
        img_a_rot: np.ndarray | None,
        img_b_rot: np.ndarray | None,
        cam_a: CameraCalibration | None,
        cam_b: CameraCalibration | None,
        cam_a_rot: str,
        cam_b_rot: str,
        kpts_a_rot: np.ndarray,
        scores_a: np.ndarray,
        bbox_a_rot: np.ndarray | None,
        used_yolox_a: bool,
        kpts_b_rot: np.ndarray,
        scores_b: np.ndarray,
        bbox_b_rot: np.ndarray | None,
        used_yolox_b: bool,
        reproj_a_raw: np.ndarray,
        reproj_b_raw: np.ndarray,
        tri_valid: np.ndarray,
        unity_pts_m: np.ndarray | None,
        unity_valid: np.ndarray | None,
        poses: dict[str, TrackerPose] | None,
        min_score: float,
        hz: float,
        roi_rate_pct: float,
        sync_err_ms: float,
        reproj_med_px: float,
        delay_ms: float,
        osc_enabled: bool,
        dry_run: bool,
        profile: str,
        smooth_preset: str,
        bones_mm: dict[str, float],
        tpose_banner: str = "",
        gesture_hud: GestureHudState | None = None,
        tracker_backend: str = "osc",
        steamvr_connected: bool = False,
        osc_gestures_enabled: bool = True,
    ) -> Stage2ViewerAction:
        panels: list[np.ndarray] = []
        if img_a_rot is not None and cam_a is not None:
            pan_a, sc_a = self._resize_to_height(img_a_rot, self.target_panel_height)
            self._draw_cam_overlay(
                pan_a, sc_a, kpts_a_rot, scores_a, bbox_a_rot, used_yolox_a,
                reproj_a_raw, tri_valid, cam_a.width, cam_a.height, cam_a_rot,
                min_score, f"Cam A ({cam_a.name}) rot={cam_a_rot}",
            )
            panels.append(pan_a)

        if img_b_rot is not None and cam_b is not None:
            pan_b, sc_b = self._resize_to_height(img_b_rot, self.target_panel_height)
            self._draw_cam_overlay(
                pan_b, sc_b, kpts_b_rot, scores_b, bbox_b_rot, used_yolox_b,
                reproj_b_raw, tri_valid, cam_b.width, cam_b.height, cam_b_rot,
                min_score, f"Cam B ({cam_b.name}) rot={cam_b_rot}",
            )
            panels.append(pan_b)

        unity_panel = self._draw_unity_panels(
            360 if panels else 640,
            self.target_panel_height,
            unity_pts_m,
            unity_valid,
            poses,
            tpose_banner,
        )
        panels.append(unity_panel)

        top_row = np.hstack(panels)
        hud_h = 92
        hud = np.full((hud_h, top_row.shape[1], 3), 14, dtype=np.uint8)

        rep_str = f"{reproj_med_px:.2f}px" if np.isfinite(reproj_med_px) else "N/A"
        if tracker_backend == "steamvr":
            if dry_run:
                svr_str = "DRY-RUN"
            elif not osc_enabled:
                svr_str = "PAUSED"
            elif steamvr_connected:
                svr_str = "ON"
            else:
                svr_str = "WAIT"
            gest_str = "ON" if osc_gestures_enabled else "OFF"
            chan_str = f"SteamVR: {svr_str} ({profile}) | OSC Gestures: {gest_str}"
        else:
            osc_str = "DRY-RUN" if dry_run else ("ON" if osc_enabled else "PAUSED")
            chan_str = f"OSC: {osc_str} ({profile})"
        lf = f"{bones_mm.get('left_femur', np.nan):.0f}" if np.isfinite(bones_mm.get("left_femur", np.nan)) else "-"
        lt = f"{bones_mm.get('left_tibia', np.nan):.0f}" if np.isfinite(bones_mm.get("left_tibia", np.nan)) else "-"

        line1 = (
            f"3D: {hz:4.1f} Hz | {chan_str} | ROI: {roi_rate_pct:5.1f}% | "
            f"sync_err: {sync_err_ms:+5.1f}ms (delay {delay_ms:.1f}ms) | reproj: {rep_str} | "
            f"smooth: {smooth_preset} | L-Leg: {lf}/{lt}mm"
        )
        if self.safe_hotkeys:
            line2 = (
                "SafeHotkeys: F1 T-pose | F2 HeadPulse | F3 Profile(3/6/8pt) | F4 Smooth | [ / ] delay +/-2ms | F5 OSC | F6/ESC Quit"
            )
        else:
            line2 = (
                "Hotkeys: T T-pose | H HeadPulse | P Profile(3/6/8pt) | F Smooth | [ / ] delay +/-2ms | O OSC On/Off | Q/ESC Quit"
            )
        cv2.putText(hud, line1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 240, 140), 1, cv2.LINE_AA)
        cv2.putText(hud, line2, (10, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 215, 215), 1, cv2.LINE_AA)

        # Subtle gesture progress bar + last triggered action
        last_g = "-"
        if gesture_hud is not None and gesture_hud.last_triggered_name:
            last_g = f"{gesture_hud.last_triggered_name} -> {gesture_hud.last_triggered_action}"
        active_g = gesture_hud.active_name if (gesture_hud and gesture_hud.active_name) else "idle"
        prog = float(gesture_hud.progress) if gesture_hud is not None else 0.0
        cv2.putText(
            hud,
            f"Gesture: {active_g} | Last: {last_g}",
            (10, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (180, 220, 255),
            1,
            cv2.LINE_AA,
        )
        bar_w = 180
        bar_x0 = max(360, top_row.shape[1] - bar_w - 16)
        bar_y0, bar_y1 = 64, 78
        cv2.rectangle(hud, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y1), (55, 55, 55), 1)
        if prog > 0.0:
            fill_w = max(2, int(round(bar_w * min(1.0, prog))))
            bar_col = (70, 230, 130) if prog >= 0.99 else (0, 200, 255)
            cv2.rectangle(hud, (bar_x0 + 1, bar_y0 + 1), (bar_x0 + fill_w - 1, bar_y1 - 1), bar_col, -1)

        cv2.imshow(self.WINDOW_NAME, np.vstack([top_row, hud]))
        key_ex = cv2.waitKeyEx(1)
        return self.decode_key(key_ex, safe_hotkeys=self.safe_hotkeys)

    def close(self) -> None:
        cv2.destroyAllWindows()
