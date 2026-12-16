"""Zero-extra-ML-model 3D macro-gesture detector on Unity-space Halpe-26 joints."""

from __future__ import annotations

import json
import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import winsound  # type: ignore
except ImportError:  # pragma: no cover - non-Windows fallback
    winsound = None  # type: ignore

IDX_NOSE = 0
IDX_LEFT_EAR = 3
IDX_RIGHT_EAR = 4
IDX_LEFT_SHOULDER = 5
IDX_RIGHT_SHOULDER = 6
IDX_LEFT_ELBOW = 7
IDX_RIGHT_ELBOW = 8
IDX_LEFT_WRIST = 9
IDX_RIGHT_WRIST = 10
IDX_LEFT_HIP = 11
IDX_RIGHT_HIP = 12
IDX_HEAD = 17


@dataclass(slots=True)
class GestureRule:
    """Configuration for a single 3D macro-gesture."""

    name: str
    enabled: bool = True
    hold_s: float = 0.85
    cooldown_s: float = 2.0
    max_speed_mps: float = 0.22
    action_type: str = "local"
    action: str = "head_pulse"
    pulse_ms: float = 80.0
    params: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class GestureEvent:
    """Triggered gesture event emitted once hold_s completes."""

    name: str
    action_type: str
    action: str
    pulse_ms: float
    ts: float


@dataclass(slots=True)
class GestureHudState:
    """Lightweight HUD status for active gesture arming and last trigger."""

    active_name: str = ""
    progress: float = 0.0
    last_triggered_name: str = ""
    last_triggered_action: str = ""
    last_triggered_ts: float = -1e9


class AudioFeedback:
    """Non-blocking Windows winsound.Beep worker for gesture arming and confirmation."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled) and (winsound is not None)
        self._queue: queue.Queue[tuple[int, int] | None] = queue.Queue(maxsize=4)
        self._thread: threading.Thread | None = None
        if self.enabled:
            self._thread = threading.Thread(target=self._worker, name="GestureAudio", daemon=True)
            self._thread.start()

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            freq, dur = item
            try:
                if winsound is not None:
                    winsound.Beep(freq, dur)
            except Exception:
                pass

    def _enqueue(self, freq_hz: int, dur_ms: int) -> None:
        if not self.enabled:
            return
        try:
            self._queue.put_nowait((int(freq_hz), int(dur_ms)))
        except queue.Full:
            pass

    def play_arming(self) -> None:
        self._enqueue(660, 35)

    def play_confirm(self) -> None:
        self._enqueue(980, 85)

    def close(self) -> None:
        if self._thread is not None:
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            self._thread.join(timeout=0.3)
            self._thread = None


class MacroGestureDetector:
    """Pure geometric 3D pose state machine with velocity gating, hold, grace, and cooldowns."""

    def __init__(
        self,
        rules: list[GestureRule],
        global_cooldown_s: float = 1.0,
        max_grace_frames: int = 1,
        audio: AudioFeedback | None = None,
    ) -> None:
        self.rules = [r for r in rules if r.enabled]
        self.global_cooldown_s = float(global_cooldown_s)
        self.max_grace_frames = max(0, int(max_grace_frames))
        self.audio = audio

        self._prev_ts: float | None = None
        self._prev_wrists: dict[int, np.ndarray | None] = {
            IDX_LEFT_WRIST: None,
            IDX_RIGHT_WRIST: None,
        }
        self._hold_start: dict[str, float | None] = {r.name: None for r in self.rules}
        self._miss_streak: dict[str, int] = {r.name: 0 for r in self.rules}
        self._arming_beeped: dict[str, bool] = {r.name: False for r in self.rules}
        self._rule_cd_until: dict[str, float] = {r.name: -1e9 for r in self.rules}
        self._global_cd_until: float = -1e9

        self._last_trig_name: str = ""
        self._last_trig_action: str = ""
        self._last_trig_ts: float = -1e9

    @classmethod
    def from_config_file(
        cls,
        path: str | Path,
        audio: AudioFeedback | None = None,
    ) -> MacroGestureDetector:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        default_pulse = float(data.get("default_pulse_ms", 80.0))
        rules: list[GestureRule] = []
        for item in data.get("gestures", []):
            rules.append(
                GestureRule(
                    name=str(item["name"]),
                    enabled=bool(item.get("enabled", True)),
                    hold_s=float(item.get("hold_s", 0.85)),
                    cooldown_s=float(item.get("cooldown_s", 2.0)),
                    max_speed_mps=float(item.get("max_speed_mps", 0.22)),
                    action_type=str(item.get("action_type", "local")),
                    action=str(item.get("action", "")),
                    pulse_ms=float(item.get("pulse_ms", default_pulse)),
                    params={k: float(v) for k, v in dict(item.get("params", {})).items()},
                )
            )
        return cls(
            rules=rules,
            global_cooldown_s=float(data.get("global_cooldown_s", 1.0)),
            max_grace_frames=int(data.get("max_grace_frames", 1)),
            audio=audio,
        )

    def reset(self) -> None:
        self._prev_ts = None
        self._prev_wrists = {IDX_LEFT_WRIST: None, IDX_RIGHT_WRIST: None}
        for name in self._hold_start:
            self._hold_start[name] = None
            self._miss_streak[name] = 0
            self._arming_beeped[name] = False
            self._rule_cd_until[name] = -1e9
        self._global_cd_until = -1e9
        self._last_trig_name = ""
        self._last_trig_action = ""
        self._last_trig_ts = -1e9

    def _clear_holds(self) -> None:
        for name in self._hold_start:
            self._hold_start[name] = None
            self._miss_streak[name] = 0
            self._arming_beeped[name] = False

    @staticmethod
    def _match_rule(
        rule: GestureRule,
        pts: np.ndarray,
        val: np.ndarray,
        spd_l: float,
        spd_r: float,
    ) -> bool:
        def ok(j: int) -> bool:
            return bool(val[j]) and bool(np.all(np.isfinite(pts[j])))

        name = rule.name
        p = rule.params
        max_spd = rule.max_speed_mps

        if name == "both_hands_above_head":
            if not (ok(IDX_LEFT_WRIST) and ok(IDX_RIGHT_WRIST) and (ok(IDX_HEAD) or ok(IDX_NOSE))):
                return False
            if spd_l > max_spd or spd_r > max_spd:
                return False
            head_y = float(pts[IDX_HEAD, 1]) if ok(IDX_HEAD) else float(pts[IDX_NOSE, 1])
            min_h = p.get("min_height_above_head_m", 0.15)
            min_sep = p.get("min_sep_m", 0.10)
            max_sep = p.get("max_sep_m", 0.85)
            sep = float(np.linalg.norm(pts[IDX_LEFT_WRIST] - pts[IDX_RIGHT_WRIST]))
            return (
                float(pts[IDX_LEFT_WRIST, 1]) >= head_y + min_h
                and float(pts[IDX_RIGHT_WRIST, 1]) >= head_y + min_h
                and min_sep <= sep <= max_sep
            )

        if name == "crossed_wrists_chest":
            if not (
                ok(IDX_LEFT_WRIST)
                and ok(IDX_RIGHT_WRIST)
                and ok(IDX_LEFT_SHOULDER)
                and ok(IDX_RIGHT_SHOULDER)
                and ok(IDX_LEFT_HIP)
                and ok(IDX_RIGHT_HIP)
            ):
                return False
            if spd_l > max_spd or spd_r > max_spd:
                return False
            sh_vec = pts[IDX_RIGHT_SHOULDER] - pts[IDX_LEFT_SHOULDER]
            sh_norm = float(np.linalg.norm(sh_vec))
            if sh_norm <= 0.05:
                return False
            sh_right_u = sh_vec / sh_norm
            dw = float(np.linalg.norm(pts[IDX_LEFT_WRIST] - pts[IDX_RIGHT_WRIST]))
            mid_hip_y = 0.5 * (float(pts[IDX_LEFT_HIP, 1]) + float(pts[IDX_RIGHT_HIP, 1]))
            mid_sh_y = 0.5 * (float(pts[IDX_LEFT_SHOULDER, 1]) + float(pts[IDX_RIGHT_SHOULDER, 1]))
            wl_y = float(pts[IDX_LEFT_WRIST, 1])
            wr_y = float(pts[IDX_RIGHT_WRIST, 1])
            cross_proj = float(np.dot(pts[IDX_LEFT_WRIST] - pts[IDX_RIGHT_WRIST], sh_right_u))
            return (
                dw <= p.get("max_wrist_dist_m", 0.18)
                and mid_hip_y <= wl_y <= mid_sh_y
                and mid_hip_y <= wr_y <= mid_sh_y
                and cross_proj >= p.get("min_cross_proj_m", -0.04)
            )

        if name == "right_hand_to_ear":
            if not (ok(IDX_RIGHT_WRIST) and (ok(IDX_RIGHT_EAR) or ok(IDX_HEAD)) and ok(IDX_LEFT_WRIST) and ok(IDX_LEFT_SHOULDER)):
                return False
            if spd_r > max_spd:
                return False
            ref = pts[IDX_RIGHT_EAR] if ok(IDX_RIGHT_EAR) else pts[IDX_HEAD]
            dist = float(np.linalg.norm(pts[IDX_RIGHT_WRIST] - ref))
            return dist <= p.get("max_dist_m", 0.22) and float(pts[IDX_LEFT_WRIST, 1]) < float(pts[IDX_LEFT_SHOULDER, 1])

        if name == "left_hand_to_ear":
            if not (ok(IDX_LEFT_WRIST) and (ok(IDX_LEFT_EAR) or ok(IDX_HEAD)) and ok(IDX_RIGHT_WRIST) and ok(IDX_RIGHT_SHOULDER)):
                return False
            if spd_l > max_spd:
                return False
            ref = pts[IDX_LEFT_EAR] if ok(IDX_LEFT_EAR) else pts[IDX_HEAD]
            dist = float(np.linalg.norm(pts[IDX_LEFT_WRIST] - ref))
            return dist <= p.get("max_dist_m", 0.22) and float(pts[IDX_RIGHT_WRIST, 1]) < float(pts[IDX_RIGHT_SHOULDER, 1])

        if name == "both_hands_on_hips":
            if not (
                ok(IDX_LEFT_WRIST)
                and ok(IDX_RIGHT_WRIST)
                and ok(IDX_LEFT_HIP)
                and ok(IDX_RIGHT_HIP)
                and ok(IDX_LEFT_ELBOW)
                and ok(IDX_RIGHT_ELBOW)
            ):
                return False
            if spd_l > max_spd or spd_r > max_spd:
                return False
            dl = float(np.linalg.norm(pts[IDX_LEFT_WRIST] - pts[IDX_LEFT_HIP]))
            dr = float(np.linalg.norm(pts[IDX_RIGHT_WRIST] - pts[IDX_RIGHT_HIP]))
            hip_w = float(np.linalg.norm(pts[IDX_RIGHT_HIP] - pts[IDX_LEFT_HIP]))
            elb_w = float(np.linalg.norm(pts[IDX_RIGHT_ELBOW] - pts[IDX_LEFT_ELBOW]))
            max_d = p.get("max_wrist_hip_dist_m", 0.20)
            return dl <= max_d and dr <= max_d and elb_w > hip_w + p.get("min_elbow_flare_m", 0.18)

        return False

    def update(
        self,
        points_m: np.ndarray,
        valid: np.ndarray,
        ts: float,
    ) -> tuple[list[GestureEvent], GestureHudState]:
        """Evaluate all enabled gestures on the current filtered Unity skeleton."""
        pts = np.asarray(points_m, dtype=np.float64).reshape(26, 3)
        val = np.asarray(valid, dtype=bool).reshape(26)
        now_ts = float(ts)
        dt = 0.0333 if self._prev_ts is None else max(1e-4, now_ts - self._prev_ts)
        self._prev_ts = now_ts

        speeds: dict[int, float] = {}
        for wj in (IDX_LEFT_WRIST, IDX_RIGHT_WRIST):
            if bool(val[wj]) and bool(np.all(np.isfinite(pts[wj]))):
                prev_w = self._prev_wrists[wj]
                speeds[wj] = float(np.linalg.norm(pts[wj] - prev_w) / dt) if prev_w is not None else float("inf")
                self._prev_wrists[wj] = pts[wj].copy()
            else:
                speeds[wj] = float("inf")
                self._prev_wrists[wj] = None

        spd_l = speeds[IDX_LEFT_WRIST]
        spd_r = speeds[IDX_RIGHT_WRIST]

        events: list[GestureEvent] = []
        best_name = ""
        best_prog = 0.0

        for rule in self.rules:
            rname = rule.name
            if now_ts < self._global_cd_until or now_ts < self._rule_cd_until[rname]:
                self._hold_start[rname] = None
                self._miss_streak[rname] = 0
                self._arming_beeped[rname] = False
                continue

            matched = self._match_rule(rule, pts, val, spd_l, spd_r)
            if matched:
                self._miss_streak[rname] = 0
                if self._hold_start[rname] is None:
                    self._hold_start[rname] = now_ts
                    self._arming_beeped[rname] = False
                held_s = now_ts - float(self._hold_start[rname])
                prog = min(1.0, max(0.0, held_s / max(1e-3, rule.hold_s)))

                if not self._arming_beeped[rname] and held_s >= 0.25 * rule.hold_s:
                    self._arming_beeped[rname] = True
                    if self.audio is not None:
                        self.audio.play_arming()

                if held_s >= rule.hold_s:
                    ev = GestureEvent(
                        name=rname,
                        action_type=rule.action_type,
                        action=rule.action,
                        pulse_ms=rule.pulse_ms,
                        ts=now_ts,
                    )
                    events.append(ev)
                    self._rule_cd_until[rname] = now_ts + rule.cooldown_s
                    self._global_cd_until = now_ts + self.global_cooldown_s
                    self._last_trig_name = rname
                    self._last_trig_action = rule.action
                    self._last_trig_ts = now_ts
                    self._clear_holds()
                    if self.audio is not None:
                        self.audio.play_confirm()
                    best_name = rname
                    best_prog = 1.0
                    break

                if prog > best_prog:
                    best_prog = prog
                    best_name = rname
            else:
                if self._hold_start[rname] is not None:
                    self._miss_streak[rname] += 1
                    if self._miss_streak[rname] > self.max_grace_frames:
                        self._hold_start[rname] = None
                        self._miss_streak[rname] = 0
                        self._arming_beeped[rname] = False
                    else:
                        held_s = now_ts - float(self._hold_start[rname])
                        prog = min(1.0, max(0.0, held_s / max(1e-3, rule.hold_s)))
                        if prog > best_prog:
                            best_prog = prog
                            best_name = rname

        hud = GestureHudState(
            active_name=best_name,
            progress=best_prog,
            last_triggered_name=self._last_trig_name,
            last_triggered_action=self._last_trig_action,
            last_triggered_ts=self._last_trig_ts,
        )
        return events, hud
