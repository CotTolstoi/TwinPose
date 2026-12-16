"""Lightweight OpenCV diagnostic viewer for Stage 1 alignment and 3D checks."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import (
    HALPE26_SKELETON_LINKS,
    CameraCalibration,
    TriangulationResult,
    rotate_points,
)


@dataclass(slots=True)
class ViewerAction:
    """User action decoded from diagnostic window hotkeys."""

    quit_requested: bool = False
    delay_delta_ms: float = 0.0
    cycle_cam_a_rot: bool = False


class Stage1Viewer:
    """Single-window OpenCV diagnostic HUD for 2D/3D pose alignment."""

    WINDOW_NAME = "VRChat Tracker - Stage 1 Diagnostic"

    def __init__(self, target_panel_height: int = 520) -> None:
        self.target_panel_height = target_panel_height
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)

    @staticmethod
    def _resize_to_height(img: np.ndarray, height: int) -> tuple[np.ndarray, float]:
        h, w = img.shape[:2]
        if h == height:
            return img.copy(), 1.0
        scale = height / float(h)
        new_w = max(1, int(round(w * scale)))
        resized = cv2.resize(img, (new_w, height), interpolation=cv2.INTER_LINEAR)
        return resized, scale

    @staticmethod
    def _draw_2d_and_reproj(
        canvas: np.ndarray,
        scale: float,
        kpts_rot: np.ndarray,
        scores: np.ndarray,
        reproj_raw: np.ndarray,
        valid_3d: np.ndarray,
        raw_w: int,
        raw_h: int,
        rot_mode: str,
        min_score: float,
        title: str,
    ) -> None:
        if kpts_rot.size > 0 and scores.size > 0:
            pts_scaled = kpts_rot * scale
            for idx_a, idx_b, color in HALPE26_SKELETON_LINKS:
                if scores[idx_a] >= min_score and scores[idx_b] >= min_score:
                    pa = (int(round(pts_scaled[idx_a, 0])), int(round(pts_scaled[idx_a, 1])))
                    pb = (int(round(pts_scaled[idx_b, 0])), int(round(pts_scaled[idx_b, 1])))
                    cv2.line(canvas, pa, pb, color, 2, cv2.LINE_AA)

            for i in range(kpts_rot.shape[0]):
                if scores[i] >= min_score:
                    p = (int(round(pts_scaled[i, 0])), int(round(pts_scaled[i, 1])))
                    cv2.circle(canvas, p, 3, (0, 255, 255), -1, cv2.LINE_AA)

        # Overlay DLT reprojected 3D dots (magenta) rotated back into the displayed view.
        if reproj_raw.size > 0 and np.any(valid_3d):
            reproj_view = rotate_points(reproj_raw, raw_w, raw_h, rot_mode) * scale
            for i in np.flatnonzero(valid_3d):
                rx, ry = reproj_view[i]
                if np.isfinite(rx) and np.isfinite(ry):
                    cv2.circle(
                        canvas,
                        (int(round(rx)), int(round(ry))),
                        4,
                        (255, 0, 255),
                        1,
                        cv2.LINE_AA,
                    )

        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 26), (18, 18, 18), -1)
        cv2.putText(
            canvas,
            title,
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_ortho_panel(panel_w: int, panel_h: int, tri: TriangulationResult) -> np.ndarray:
        panel = np.full((panel_h, panel_w, 3), 24, dtype=np.uint8)
        half_h = panel_h // 2

        cv2.line(panel, (0, half_h), (panel_w, half_h), (65, 65, 65), 1)
        cv2.putText(
            panel,
            "3D Front (X-Y mm)",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 220, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            "3D Top-Down (X-Z mm)",
            (10, half_h + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 255, 220),
            1,
            cv2.LINE_AA,
        )

        valid_idx = np.flatnonzero(tri.valid)
        if valid_idx.size == 0:
            cv2.putText(
                panel,
                "No valid 3D points",
                (18, half_h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (120, 120, 140),
                1,
                cv2.LINE_AA,
            )
            return panel

        pts = tri.points_3d[valid_idx]
        x_vals = pts[:, 0]
        y_vals = pts[:, 1]
        z_vals = pts[:, 2]

        cx = float(np.median(x_vals))
        cy = float(np.median(y_vals))
        cz = float(np.median(z_vals))
        span_xy = max(
            800.0,
            float(np.ptp(x_vals)) * 1.35 if x_vals.size > 1 else 800.0,
            float(np.ptp(y_vals)) * 1.35 if y_vals.size > 1 else 800.0,
        )
        span_xz = max(
            800.0,
            float(np.ptp(x_vals)) * 1.35 if x_vals.size > 1 else 800.0,
            float(np.ptp(z_vals)) * 1.35 if z_vals.size > 1 else 800.0,
        )

        scale_xy = min((panel_w - 40) / span_xy, (half_h - 45) / span_xy)
        scale_xz = min((panel_w - 40) / span_xz, (half_h - 45) / span_xz)

        def _proj_front(p: np.ndarray) -> tuple[int, int]:
            px = int(round(panel_w * 0.5 + (p[0] - cx) * scale_xy))
            py = int(round(half_h * 0.55 + (p[1] - cy) * scale_xy))
            return px, py

        def _proj_top(p: np.ndarray) -> tuple[int, int]:
            px = int(round(panel_w * 0.5 + (p[0] - cx) * scale_xz))
            py = int(round(half_h + half_h * 0.55 - (p[2] - cz) * scale_xz))
            return px, py

        for idx_a, idx_b, color in HALPE26_SKELETON_LINKS:
            if tri.valid[idx_a] and tri.valid[idx_b]:
                pa3 = tri.points_3d[idx_a]
                pb3 = tri.points_3d[idx_b]
                cv2.line(panel, _proj_front(pa3), _proj_front(pb3), color, 2, cv2.LINE_AA)
                cv2.line(panel, _proj_top(pa3), _proj_top(pb3), color, 2, cv2.LINE_AA)

        for idx in valid_idx:
            p3 = tri.points_3d[idx]
            cv2.circle(panel, _proj_front(p3), 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(panel, _proj_top(p3), 3, (255, 255, 255), -1, cv2.LINE_AA)

        return panel

    def render(
        self,
        img_a_rot: np.ndarray,
        img_b_rot: np.ndarray,
        cam_a: CameraCalibration,
        cam_b: CameraCalibration,
        cam_a_rot: str,
        cam_b_rot: str,
        kpts_a_rot: np.ndarray,
        scores_a: np.ndarray,
        kpts_b_rot: np.ndarray,
        scores_b: np.ndarray,
        tri: TriangulationResult,
        min_score: float,
        hz: float,
        infer_a_ms: float,
        infer_b_ms: float,
        dlt_ms: float,
        delay_ms: float,
        sync_err_ms: float,
        reproj_med_px: float,
        bones_mm: dict[str, float],
    ) -> ViewerAction:
        """Render combined frame and return decoded hotkey action."""
        pan_a, scale_a = self._resize_to_height(img_a_rot, self.target_panel_height)
        pan_b, scale_b = self._resize_to_height(img_b_rot, self.target_panel_height)

        self._draw_2d_and_reproj(
            pan_a,
            scale_a,
            kpts_a_rot,
            scores_a,
            tri.proj_a,
            tri.valid,
            cam_a.width,
            cam_a.height,
            cam_a_rot,
            min_score,
            f"Cam A ({cam_a.name} idx={cam_a.index}) rot={cam_a_rot}",
        )
        self._draw_2d_and_reproj(
            pan_b,
            scale_b,
            kpts_b_rot,
            scores_b,
            tri.proj_b,
            tri.valid,
            cam_b.width,
            cam_b.height,
            cam_b_rot,
            min_score,
            f"Cam B ({cam_b.name} idx={cam_b.index}) rot={cam_b_rot}",
        )
        ortho = self._draw_ortho_panel(320, self.target_panel_height, tri)

        top_row = np.hstack([pan_a, pan_b, ortho])
        hud_h = 74
        hud = np.full((hud_h, top_row.shape[1], 3), 14, dtype=np.uint8)

        rep_str = f"{reproj_med_px:.2f}px" if np.isfinite(reproj_med_px) else "N/A"
        lf = f"{bones_mm['left_femur']:.0f}" if np.isfinite(bones_mm.get("left_femur", np.nan)) else "-"
        rf = f"{bones_mm['right_femur']:.0f}" if np.isfinite(bones_mm.get("right_femur", np.nan)) else "-"
        lt = f"{bones_mm['left_tibia']:.0f}" if np.isfinite(bones_mm.get("left_tibia", np.nan)) else "-"
        rt = f"{bones_mm['right_tibia']:.0f}" if np.isfinite(bones_mm.get("right_tibia", np.nan)) else "-"

        line1 = (
            f"3D: {hz:5.1f} Hz | inferA: {infer_a_ms:4.1f} ms | inferB: {infer_b_ms:4.1f} ms | "
            f"DLT: {dlt_ms:4.2f} ms | delay: {delay_ms:5.1f} ms | sync_err: {sync_err_ms:+5.1f} ms | "
            f"reproj(med): {rep_str}"
        )
        line2 = (
            f"Femur L/R: {lf}/{rf} mm | Tibia L/R: {lt}/{rt} mm | "
            f"Hotkeys: [ / ] delay +/-5ms | r cycle Cam A rot | q / ESC quit"
        )
        cv2.putText(hud, line1, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (90, 240, 140), 1, cv2.LINE_AA)
        cv2.putText(hud, line2, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (215, 215, 215), 1, cv2.LINE_AA)

        composed = np.vstack([top_row, hud])
        cv2.imshow(self.WINDOW_NAME, composed)

        key = cv2.waitKey(1) & 0xFF
        action = ViewerAction()
        if key in (ord("q"), ord("Q"), 27):
            action.quit_requested = True
        elif key == ord("["):
            action.delay_delta_ms = -5.0
        elif key == ord("]"):
            action.delay_delta_ms = 5.0
        elif key in (ord("r"), ord("R")):
            action.cycle_cam_a_rot = True
        return action

    def close(self) -> None:
        cv2.destroyAllWindows()
