"""Lightweight LAN Web Remote (mobile PWA + RFC 6455 WebSocket + VRChat OSC locomotion)."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import queue
import socket
import struct
import threading
import time
from typing import Any, Callable

from .osc_sender import encode_osc_message_f, encode_osc_message_i

DEFAULT_WEB_REMOTE_PORT = 8090
_WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

_APP_ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 192 192">
  <rect width="192" height="192" rx="40" fill="#0b0f17"/>
  <circle cx="96" cy="96" r="64" fill="none" stroke="#38bdf8" stroke-width="10"/>
  <circle cx="96" cy="96" r="24" fill="#38bdf8"/>
  <path d="M96 20v20M96 152v20M20 96h20M152 96h20" stroke="#7dd3fc" stroke-width="8" stroke-linecap="round"/>
</svg>
"""

_WEB_MANIFEST = {
    "name": "VRChatTracker Remote",
    "short_name": "FBT Remote",
    "start_url": "/",
    "display": "standalone",
    "background_color": "#0b0f17",
    "theme_color": "#0b0f17",
    "orientation": "any",
    "icons": [
        {
            "src": "/icon.svg",
            "sizes": "any",
            "type": "image/svg+xml",
            "purpose": "any maskable",
        }
    ],
}

_MOBILE_PWA_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no,viewport-fit=cover">
<meta name="theme-color" content="#0b0f17">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<link rel="manifest" href="/manifest.webmanifest">
<link rel="icon" href="/icon.svg" type="image/svg+xml">
<title>VRChatTracker Remote</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131a26;
    --panel-2: #1a2333;
    --border: #263248;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --danger: #ef4444;
  }
  * {
    box-sizing: border-box;
    -webkit-tap-highlight-color: transparent;
    user-select: none;
    -webkit-user-select: none;
  }
  html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    overflow-x: hidden;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    touch-action: none;
    overscroll-behavior: none;
  }
  .app {
    display: flex;
    flex-direction: column;
    min-height: 100dvh;
    padding: max(8px, env(safe-area-inset-top)) 10px max(10px, env(safe-area-inset-bottom)) 10px;
    gap: 8px;
    max-width: 960px;
    margin: 0 auto;
  }
  .status-bar {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 6px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 8px;
  }
  .stat {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    background: var(--panel-2);
    border-radius: 8px;
    padding: 5px 4px;
    min-width: 0;
  }
  .stat-label {
    font-size: 10px;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--muted);
    white-space: nowrap;
  }
  .stat-val {
    font-size: 14px;
    font-weight: 700;
    margin-top: 2px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .dot-ok { color: var(--ok); }
  .dot-warn { color: var(--warn); }
  .dot-bad { color: var(--danger); }

  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 8px 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .card-title {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .row {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }
  .btn {
    flex: 1 1 0;
    min-height: 44px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
    font-size: 13px;
    font-weight: 600;
    padding: 8px 10px;
    cursor: pointer;
    touch-action: none;
    transition: transform 0.06s ease, background 0.12s ease, border-color 0.12s ease;
  }
  .btn:active, .btn.pressed {
    transform: scale(0.97);
    background: #233046;
  }
  .btn-primary {
    background: #0c4a6e;
    border-color: #0284c7;
    color: #e0f2fe;
  }
  .btn-active {
    background: #14532d;
    border-color: #22c55e;
    color: #dcfce7;
  }
  .btn-paused {
    background: #7f1d1d;
    border-color: #ef4444;
    color: #fee2e2;
  }
  .seg-group {
    display: flex;
    flex: 1 1 180px;
    background: #0e141f;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 3px;
    gap: 3px;
  }
  .seg-btn {
    flex: 1;
    min-height: 36px;
    border: 0;
    border-radius: 7px;
    background: transparent;
    color: var(--muted);
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    touch-action: none;
  }
  .seg-btn.active {
    background: var(--accent);
    color: #06131f;
  }

  .loco-card {
    flex: 1 1 auto;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .loco-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    align-items: center;
    padding: 4px 0;
  }
  .joy-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
  }
  .joy-pad {
    position: relative;
    width: min(42vw, 184px);
    height: min(42vw, 184px);
    border-radius: 50%;
    background: radial-gradient(circle at center, #1b2638 0%, #0e1522 75%);
    border: 2px solid #334155;
    touch-action: none;
  }
  .joy-deadzone {
    position: absolute;
    left: 50%;
    top: 50%;
    width: 16%;
    height: 16%;
    transform: translate(-50%, -50%);
    border-radius: 50%;
    border: 1px dashed rgba(148, 163, 184, 0.35);
    pointer-events: none;
  }
  .joy-knob {
    position: absolute;
    left: 50%;
    top: 50%;
    width: 56px;
    height: 56px;
    margin-left: -28px;
    margin-top: -28px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 35%, #7dd3fc, #0284c7);
    border: 2px solid #bae6fd;
    box-shadow: 0 4px 14px rgba(2, 132, 199, 0.45);
    pointer-events: none;
  }
  .joy-readout {
    font-size: 11px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .right-pad {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    width: 100%;
  }
  .right-pad .btn-wide {
    grid-column: span 2;
    min-height: 50px;
  }
  .toast {
    font-size: 11px;
    color: #7dd3fc;
    min-height: 14px;
    text-align: right;
  }
  .tpose-overlay {
    position: fixed;
    inset: 0;
    background: rgba(6, 10, 18, 0.90);
    display: none;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    z-index: 50;
    padding: 24px;
    text-align: center;
  }
  .tpose-overlay.visible {
    display: flex;
  }
  .tpose-title {
    font-size: 16px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 10px;
  }
  .tpose-text {
    font-size: clamp(28px, 7vw, 48px);
    font-weight: 800;
    color: var(--accent);
  }
  .tpose-sub {
    margin-top: 12px;
    font-size: 14px;
    color: var(--text);
  }
  @media (max-width: 420px) {
    .status-bar { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .btn { font-size: 12px; padding: 6px; }
  }
</style>
</head>
<body>
<div class="app">
  <div class="status-bar">
    <div class="stat">
      <span class="stat-label">3D Hz</span>
      <span class="stat-val" id="st-hz">--</span>
    </div>
    <div class="stat">
      <span class="stat-label">Cam A ROI</span>
      <span class="stat-val" id="st-roia">--%</span>
    </div>
    <div class="stat">
      <span class="stat-label">Cam B ROI</span>
      <span class="stat-val" id="st-roib">--%</span>
    </div>
    <div class="stat">
      <span class="stat-label">SteamVR</span>
      <span class="stat-val dot-warn" id="st-svr">--</span>
    </div>
    <div class="stat">
      <span class="stat-label">Link</span>
      <span class="stat-val dot-bad" id="st-ws">OFF</span>
    </div>
  </div>

  <div class="card">
    <div class="card-title">
      <span>Tracker Controls</span>
      <span class="toast" id="toast">Ready</span>
    </div>
    <div class="row">
      <button class="btn btn-primary" id="btn-tpose">T-Pose Align</button>
      <button class="btn btn-active" id="btn-pause">Tracking: ON</button>
    </div>
    <div class="row">
      <div class="seg-group" id="grp-profile">
        <button class="seg-btn" data-profile="3pt">3pt</button>
        <button class="seg-btn" data-profile="6pt">6pt</button>
        <button class="seg-btn" data-profile="8pt">8pt</button>
      </div>
      <div class="seg-group" id="grp-smooth">
        <button class="seg-btn" data-smooth="low">low</button>
        <button class="seg-btn" data-smooth="balanced">bal</button>
        <button class="seg-btn" data-smooth="high">high</button>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="card-title"><span>SteamVR / VRChat Actions</span></div>
    <div class="row">
      <button class="btn" id="btn-head">Head Align Pulse</button>
      <button class="btn" id="btn-recenter">SteamVR Recenter</button>
      <button class="btn" id="btn-vrc-cal">VRChat Calibrate</button>
    </div>
  </div>

  <div class="card loco-card">
    <div class="card-title">
      <span>Locomotion (OSC)</span>
      <span id="loco-status">Idle</span>
    </div>
    <div class="loco-grid">
      <div class="joy-wrap">
        <div class="joy-pad" id="joy-pad">
          <div class="joy-deadzone"></div>
          <div class="joy-knob" id="joy-knob"></div>
        </div>
        <div class="joy-readout" id="joy-readout">V: 0.00  H: 0.00</div>
      </div>
      <div class="right-pad">
        <button class="btn" id="btn-turn-l">Turn L</button>
        <button class="btn" id="btn-turn-r">Turn R</button>
        <button class="btn btn-wide btn-primary" id="btn-jump">Jump</button>
        <button class="btn btn-wide" id="btn-run">Run: OFF</button>
      </div>
    </div>
  </div>
</div>

<div class="tpose-overlay" id="tpose-overlay">
  <div class="tpose-title">T-Pose Calibration</div>
  <div class="tpose-text" id="tpose-text">HOLD T-POSE</div>
  <div class="tpose-sub">Stand facing forward with arms out horizontally</div>
</div>

<script>
(() => {
  const DEADZONE = 0.08;
  const SEND_INTERVAL_MS = 33; // ~30 Hz
  const KEEPALIVE_MS = 150;

  let ws = null;
  let wsConnected = false;
  let reconnectTimer = null;

  let joyPointerId = null;
  let joyV = 0.0;
  let joyH = 0.0;
  let lookH = 0.0;
  let jumpVal = 0;
  let runActive = false;
  let lastSentAt = 0;
  let dirtyLoco = false;

  const stHz = document.getElementById("st-hz");
  const stRoiA = document.getElementById("st-roia");
  const stRoiB = document.getElementById("st-roib");
  const stSvr = document.getElementById("st-svr");
  const stWs = document.getElementById("st-ws");
  const toastEl = document.getElementById("toast");
  const locoStatus = document.getElementById("loco-status");
  const btnPause = document.getElementById("btn-pause");
  const btnRun = document.getElementById("btn-run");
  const tposeOverlay = document.getElementById("tpose-overlay");
  const tposeText = document.getElementById("tpose-text");
  const joyPad = document.getElementById("joy-pad");
  const joyKnob = document.getElementById("joy-knob");
  const joyReadout = document.getElementById("joy-readout");

  function setToast(msg) {
    if (msg) toastEl.textContent = msg;
  }

  function applyDeadzone(v) {
    return Math.abs(v) < DEADZONE ? 0.0 : Math.max(-1.0, Math.min(1.0, v));
  }

  function updateWsBadge(ok) {
    wsConnected = ok;
    stWs.textContent = ok ? "WS OK" : "RETRY";
    stWs.className = "stat-val " + (ok ? "dot-ok" : "dot-bad");
  }

  function sendJson(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(obj));
      return true;
    }
    return false;
  }

  function sendCommand(action, value = null) {
    if (sendJson({ type: "command", action, value })) {
      return;
    }
    fetch("/api/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, value })
    }).catch(() => {});
  }

  function sendLocomotion(forceZero = false) {
    const payload = {
      type: "locomotion",
      vertical: forceZero ? 0.0 : joyV,
      horizontal: forceZero ? 0.0 : joyH,
      look_horizontal: forceZero ? 0.0 : lookH,
      jump: forceZero ? 0 : jumpVal,
      force_zero: forceZero
    };
    if (!sendJson(payload) && forceZero) {
      try {
        navigator.sendBeacon("/api/locomotion/stop", "{}");
      } catch (_) {}
    }
    lastSentAt = performance.now();
    dirtyLoco = false;
    const moving = !forceZero && (joyV !== 0 || joyH !== 0 || lookH !== 0 || jumpVal !== 0);
    locoStatus.textContent = moving ? "Active" : "Idle";
  }

  function emergencyZero() {
    const wasMoving = joyV !== 0 || joyH !== 0 || lookH !== 0 || jumpVal !== 0 || joyPointerId !== null;
    joyPointerId = null;
    joyV = 0.0;
    joyH = 0.0;
    lookH = 0.0;
    jumpVal = 0;
    joyKnob.style.transform = "translate(0px, 0px)";
    joyReadout.textContent = "V: 0.00  H: 0.00";
    document.getElementById("btn-turn-l").classList.remove("pressed");
    document.getElementById("btn-turn-r").classList.remove("pressed");
    document.getElementById("btn-jump").classList.remove("pressed");
    if (wasMoving) {
      sendLocomotion(true);
    }
    try {
      navigator.sendBeacon("/api/locomotion/stop", "{}");
    } catch (_) {}
  }

  function applyTelemetry(d) {
    if (!d) return;
    if (typeof d.hz === "number") stHz.textContent = d.hz.toFixed(1);
    if (typeof d.cam_a_roi_pct === "number") stRoiA.textContent = d.cam_a_roi_pct.toFixed(0) + "%";
    if (typeof d.cam_b_roi_pct === "number") stRoiB.textContent = d.cam_b_roi_pct.toFixed(0) + "%";

    if (d.tracker_backend === "steamvr") {
      stSvr.textContent = d.steamvr_connected ? "CONN" : "WAIT";
      stSvr.className = "stat-val " + (d.steamvr_connected ? "dot-ok" : "dot-warn");
    } else {
      stSvr.textContent = "OSC";
      stSvr.className = "stat-val dot-ok";
    }

    const on = d.tracking_enabled !== false;
    btnPause.textContent = on ? "Tracking: ON" : "Tracking: PAUSED";
    btnPause.className = "btn " + (on ? "btn-active" : "btn-paused");

    document.querySelectorAll("[data-profile]").forEach((el) => {
      el.classList.toggle("active", el.dataset.profile === d.profile);
    });
    const smoothAlias = d.smooth_preset === "snappy" ? "low" : (d.smooth_preset === "smooth" ? "high" : d.smooth_preset);
    document.querySelectorAll("[data-smooth]").forEach((el) => {
      el.classList.toggle("active", el.dataset.smooth === smoothAlias);
    });

    if (typeof d.run_active === "boolean") {
      runActive = d.run_active;
      btnRun.textContent = runActive ? "Run: ON" : "Run: OFF";
      btnRun.className = "btn btn-wide " + (runActive ? "btn-active" : "");
    }

    if (d.tpose_active && d.tpose_status) {
      tposeText.textContent = d.tpose_status;
      tposeOverlay.classList.add("visible");
    } else {
      tposeOverlay.classList.remove("visible");
    }
    if (d.last_event) setToast(d.last_event);
  }

  function connectWs() {
    if (reconnectTimer) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${location.host}/ws`;
    try {
      ws = new WebSocket(url);
    } catch (_) {
      updateWsBadge(false);
      reconnectTimer = setTimeout(connectWs, 1200);
      return;
    }
    ws.onopen = () => {
      updateWsBadge(true);
      sendJson({ type: "ping" });
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "telemetry") applyTelemetry(msg.data);
      } catch (_) {}
    };
    ws.onclose = () => {
      updateWsBadge(false);
      emergencyZero();
      reconnectTimer = setTimeout(connectWs, 1000);
    };
    ws.onerror = () => {
      updateWsBadge(false);
      try { ws.close(); } catch (_) {}
    };
  }

  // Tracker & SteamVR/VRChat Buttons
  document.getElementById("btn-tpose").addEventListener("click", () => {
    sendCommand("tpose");
    setToast("T-Pose requested");
  });
  btnPause.addEventListener("click", () => sendCommand("toggle_pause"));
  document.getElementById("btn-head").addEventListener("click", () => sendCommand("head_align"));
  document.getElementById("btn-recenter").addEventListener("click", () => sendCommand("steamvr_recenter"));
  document.getElementById("btn-vrc-cal").addEventListener("click", () => sendCommand("vrchat_calibrate"));

  document.querySelectorAll("[data-profile]").forEach((btn) => {
    btn.addEventListener("click", () => sendCommand("set_profile", btn.dataset.profile));
  });
  document.querySelectorAll("[data-smooth]").forEach((btn) => {
    btn.addEventListener("click", () => sendCommand("set_smoothing", btn.dataset.smooth));
  });

  // Virtual 2D Joystick
  function updateJoystickFromPoint(clientX, clientY) {
    const rect = joyPad.getBoundingClientRect();
    const cx = rect.left + rect.width * 0.5;
    const cy = rect.top + rect.height * 0.5;
    const maxR = Math.max(10, rect.width * 0.5 - 28);
    let dx = clientX - cx;
    let dy = clientY - cy;
    const dist = Math.hypot(dx, dy);
    if (dist > maxR) {
      dx = (dx / dist) * maxR;
      dy = (dy / dist) * maxR;
    }
    joyKnob.style.transform = `translate(${dx.toFixed(1)}px, ${dy.toFixed(1)}px)`;
    joyH = applyDeadzone(dx / maxR);
    joyV = applyDeadzone(-dy / maxR);
    joyReadout.textContent = `V: ${joyV.toFixed(2)}  H: ${joyH.toFixed(2)}`;
    dirtyLoco = true;
  }

  joyPad.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    joyPointerId = e.pointerId;
    try { joyPad.setPointerCapture(e.pointerId); } catch (_) {}
    updateJoystickFromPoint(e.clientX, e.clientY);
    sendLocomotion(false);
  });
  joyPad.addEventListener("pointermove", (e) => {
    if (joyPointerId !== e.pointerId) return;
    e.preventDefault();
    updateJoystickFromPoint(e.clientX, e.clientY);
  });
  function releaseJoystick(e) {
    if (joyPointerId !== null && e && e.pointerId !== undefined && e.pointerId !== joyPointerId) return;
    joyPointerId = null;
    joyV = 0.0;
    joyH = 0.0;
    joyKnob.style.transform = "translate(0px, 0px)";
    joyReadout.textContent = "V: 0.00  H: 0.00";
    sendLocomotion(false);
  }
  joyPad.addEventListener("pointerup", releaseJoystick);
  joyPad.addEventListener("pointercancel", releaseJoystick);
  joyPad.addEventListener("touchend", releaseJoystick);
  joyPad.addEventListener("touchcancel", releaseJoystick);

  function bindHoldButton(el, onDown, onUp) {
    let activePtr = null;
    el.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      activePtr = e.pointerId;
      try { el.setPointerCapture(e.pointerId); } catch (_) {}
      el.classList.add("pressed");
      onDown();
      sendLocomotion(false);
    });
    const end = (e) => {
      if (activePtr !== null && e && e.pointerId !== undefined && e.pointerId !== activePtr) return;
      if (activePtr === null && !el.classList.contains("pressed")) return;
      activePtr = null;
      el.classList.remove("pressed");
      onUp();
      sendLocomotion(false);
    };
    el.addEventListener("pointerup", end);
    el.addEventListener("pointercancel", end);
    el.addEventListener("touchend", end);
    el.addEventListener("touchcancel", end);
  }

  bindHoldButton(document.getElementById("btn-turn-l"), () => { lookH = -1.0; }, () => { if (lookH < 0) lookH = 0.0; });
  bindHoldButton(document.getElementById("btn-turn-r"), () => { lookH = 1.0; }, () => { if (lookH > 0) lookH = 0.0; });
  bindHoldButton(document.getElementById("btn-jump"), () => { jumpVal = 1; }, () => { jumpVal = 0; });

  btnRun.addEventListener("click", () => {
    runActive = !runActive;
    btnRun.textContent = runActive ? "Run: ON" : "Run: OFF";
    btnRun.className = "btn btn-wide " + (runActive ? "btn-active" : "");
    sendJson({ type: "locomotion", run: runActive ? 1 : 0 });
  });

  // 30 Hz send loop + 150 ms keepalive while moving
  setInterval(() => {
    const now = performance.now();
    const moving = joyV !== 0 || joyH !== 0 || lookH !== 0 || jumpVal !== 0;
    if (dirtyLoco && (now - lastSentAt) >= SEND_INTERVAL_MS) {
      sendLocomotion(false);
    } else if (moving && (now - lastSentAt) >= KEEPALIVE_MS) {
      sendLocomotion(false);
    }
  }, 16);

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) emergencyZero();
  });
  window.addEventListener("blur", emergencyZero);
  window.addEventListener("pagehide", emergencyZero);

  connectWs();
})();
</script>
</body>
</html>
"""


def get_local_lan_ip() -> str:
    """Return the primary local LAN IPv4 address without sending external traffic."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return str(ip)
    except OSError:
        pass
    finally:
        sock.close()
    try:
        hostname_ip = socket.gethostbyname(socket.gethostname())
        if hostname_ip:
            return str(hostname_ip)
    except OSError:
        pass
    return "127.0.0.1"


def try_openvr_recenter() -> tuple[bool, str]:
    """Attempt to recenter SteamVR universe zero-pose via optional openvr package."""
    try:
        import openvr  # type: ignore[import-not-found]
    except ImportError:
        return False, "openvr package not installed; recenter skipped"

    initialized_here = False
    try:
        try:
            chaperone = openvr.VRChaperone()
        except Exception:
            openvr.init(openvr.VRApplication_Background)
            initialized_here = True
            chaperone = openvr.VRChaperone()
        chaperone.resetZeroPose(openvr.TrackingUniverseStanding)
        return True, "SteamVR standing zero pose reset"
    except Exception as exc:
        return False, f"SteamVR recenter failed: {exc}"
    finally:
        if initialized_here:
            try:
                openvr.shutdown()
            except Exception:
                pass


@dataclass(slots=True)
class RemoteCommand:
    """Thread-safe command queued from the web remote for the main Stage 2 loop."""

    action: str
    value: Any = None
    ts: float = field(default_factory=time.perf_counter)


class LocomotionOSCController:
    """Thread-safe VRChat OSC locomotion controller with deadzone, throttling, and failsafe."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9000,
        dry_run: bool = False,
        deadzone: float = 0.08,
        throttle_hz: float = 30.0,
        failsafe_timeout_s: float = 0.50,
        send_fn: Callable[[bytes], bool] | None = None,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.dry_run = bool(dry_run)
        self.deadzone = float(deadzone)
        self.throttle_interval_s = 1.0 / max(1.0, float(throttle_hz))
        self.failsafe_timeout_s = float(failsafe_timeout_s)
        self._send_fn = send_fn

        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        if not self.dry_run and self._send_fn is None:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        self._vertical = 0.0
        self._horizontal = 0.0
        self._look_horizontal = 0.0
        self._jump = 0
        self._run = 0

        self._last_tx_ts: dict[str, float] = {}
        self._last_heartbeat_ts = time.perf_counter()
        self.packets_sent = 0
        self.packets_dropped = 0
        self.last_failsafe_reason: str | None = None

    def _apply_deadzone(self, value: float) -> float:
        v = float(value)
        if not math.isfinite(v):
            return 0.0
        v = max(-1.0, min(1.0, v))
        return 0.0 if abs(v) < self.deadzone else v

    def _transmit_raw(self, payload: bytes) -> bool:
        if self._send_fn is not None:
            try:
                ok = bool(self._send_fn(payload))
            except Exception:
                ok = False
            if ok:
                self.packets_sent += 1
            else:
                self.packets_dropped += 1
            return ok
        if self.dry_run or self._sock is None:
            self.packets_sent += 1
            return True
        try:
            self._sock.sendto(payload, (self.host, self.port))
            self.packets_sent += 1
            return True
        except OSError:
            self.packets_dropped += 1
            return False

    def _maybe_send_float(
        self,
        address: str,
        prev: float,
        curr: float,
        now: float,
        force: bool,
    ) -> tuple[float, int]:
        is_zero_edge = (curr == 0.0 and prev != 0.0)
        last_tx = self._last_tx_ts.get(address, -1e9)
        should_send = force or is_zero_edge or (
            curr != 0.0 and (now - last_tx) >= self.throttle_interval_s
        )
        if not should_send:
            return curr, 0
        if self._transmit_raw(encode_osc_message_f(address, curr)):
            self._last_tx_ts[address] = now
            return curr, 1
        return curr, 0

    @property
    def is_moving(self) -> bool:
        with self._lock:
            return (
                self._vertical != 0.0
                or self._horizontal != 0.0
                or self._look_horizontal != 0.0
                or self._jump != 0
            )

    @property
    def run_enabled(self) -> bool:
        with self._lock:
            return bool(self._run)

    @property
    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "vertical": self._vertical,
                "horizontal": self._horizontal,
                "look_horizontal": self._look_horizontal,
                "jump": self._jump,
                "run": bool(self._run),
                "is_moving": (
                    self._vertical != 0.0
                    or self._horizontal != 0.0
                    or self._look_horizontal != 0.0
                    or self._jump != 0
                ),
            }

    def heartbeat(self, now_s: float | None = None) -> None:
        with self._lock:
            self._last_heartbeat_ts = time.perf_counter() if now_s is None else float(now_s)

    def update_axes(
        self,
        *,
        vertical: float | None = None,
        horizontal: float | None = None,
        look_horizontal: float | None = None,
        jump: int | bool | None = None,
        run: int | bool | None = None,
        toggle_run: bool = False,
        force_zero: bool = False,
        now_s: float | None = None,
    ) -> int:
        """Update locomotion axes/buttons and transmit OSC packets with throttling."""
        t_now = time.perf_counter() if now_s is None else float(now_s)
        sent = 0
        with self._lock:
            self._last_heartbeat_ts = t_now
            if force_zero:
                return self._zero_all_locked("client_zero", t_now)

            if vertical is not None:
                v_next = self._apply_deadzone(vertical)
                self._vertical, n = self._maybe_send_float(
                    "/input/Vertical", self._vertical, v_next, t_now, force=False
                )
                sent += n
            if horizontal is not None:
                h_next = self._apply_deadzone(horizontal)
                self._horizontal, n = self._maybe_send_float(
                    "/input/Horizontal", self._horizontal, h_next, t_now, force=False
                )
                sent += n
            if look_horizontal is not None:
                l_next = self._apply_deadzone(look_horizontal)
                self._look_horizontal, n = self._maybe_send_float(
                    "/input/LookHorizontal", self._look_horizontal, l_next, t_now, force=False
                )
                sent += n
            if jump is not None:
                j_next = 1 if int(bool(jump)) else 0
                if j_next != self._jump:
                    if self._transmit_raw(encode_osc_message_i("/input/Jump", j_next)):
                        sent += 1
                    self._jump = j_next
            if toggle_run:
                r_next = 0 if self._run else 1
                if self._transmit_raw(encode_osc_message_i("/input/Run", r_next)):
                    sent += 1
                self._run = r_next
            elif run is not None:
                r_next = 1 if int(bool(run)) else 0
                if r_next != self._run:
                    if self._transmit_raw(encode_osc_message_i("/input/Run", r_next)):
                        sent += 1
                    self._run = r_next
        return sent

    def _zero_all_locked(self, reason: str, now: float) -> int:
        sent = 0
        self.last_failsafe_reason = reason
        self._vertical = 0.0
        self._horizontal = 0.0
        self._look_horizontal = 0.0
        self._jump = 0
        for addr in ("/input/Vertical", "/input/Horizontal", "/input/LookHorizontal"):
            if self._transmit_raw(encode_osc_message_f(addr, 0.0)):
                self._last_tx_ts[addr] = now
                sent += 1
        if self._transmit_raw(encode_osc_message_i("/input/Jump", 0)):
            sent += 1
        return sent

    def zero_all(self, reason: str = "manual", now_s: float | None = None) -> int:
        """Immediately force all movement axes and jump to 0, bypassing throttle."""
        t_now = time.perf_counter() if now_s is None else float(now_s)
        with self._lock:
            return self._zero_all_locked(reason, t_now)

    def check_failsafe(self, now_s: float | None = None) -> bool:
        """Zero movement axes if moving and heartbeat expired (> failsafe_timeout_s)."""
        t_now = time.perf_counter() if now_s is None else float(now_s)
        with self._lock:
            moving = (
                self._vertical != 0.0
                or self._horizontal != 0.0
                or self._look_horizontal != 0.0
                or self._jump != 0
            )
            if not moving:
                return False
            if (t_now - self._last_heartbeat_ts) > self.failsafe_timeout_s:
                self._zero_all_locked("timeout", t_now)
                return True
            return False

    def on_client_disconnect(self, now_s: float | None = None) -> int:
        """Immediately zero movement axes when a client disconnects."""
        t_now = time.perf_counter() if now_s is None else float(now_s)
        with self._lock:
            moving = (
                self._vertical != 0.0
                or self._horizontal != 0.0
                or self._look_horizontal != 0.0
                or self._jump != 0
            )
            if not moving:
                return 0
            return self._zero_all_locked("disconnect", t_now)

    def close(self) -> None:
        with self._lock:
            self._zero_all_locked("shutdown", time.perf_counter())
            if self._sock is not None:
                try:
                    self._sock.close()
                finally:
                    self._sock = None


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("WebSocket closed")
        buf.extend(chunk)
    return bytes(buf)


def _ws_read_frame(sock: socket.socket) -> tuple[int, bytes]:
    header = _recv_exact(sock, 2)
    b1, b2 = header[0], header[1]
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F
    if length == 126:
        (length,) = struct.unpack(">H", _recv_exact(sock, 2))
    elif length == 127:
        (length,) = struct.unpack(">Q", _recv_exact(sock, 8))
    if length > 1024 * 1024:
        raise ValueError(f"WebSocket frame too large: {length}")
    mask_key = _recv_exact(sock, 4) if masked else b""
    payload = _recv_exact(sock, length) if length else b""
    if masked and payload:
        payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
    return opcode, payload


def _ws_encode_frame(opcode: int, payload: bytes) -> bytes:
    n = len(payload)
    out = bytearray([0x80 | (opcode & 0x0F)])
    if n < 126:
        out.append(n)
    elif n <= 0xFFFF:
        out.append(126)
        out.extend(struct.pack(">H", n))
    else:
        out.append(127)
        out.extend(struct.pack(">Q", n))
    out.extend(payload)
    return bytes(out)


class _WebRemoteHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], handler_cls: type[BaseHTTPRequestHandler], owner: WebRemoteServer) -> None:
        self.owner = owner
        super().__init__(server_address, handler_cls)


class _WebRemoteRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        # Keep console clean during high-FPS tracking.
        return

    @property
    def _remote(self) -> WebRemoteServer:
        return self.server.owner  # type: ignore[attr-defined]

    def _send_bytes(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0 or length > 65536:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", _MOBILE_PWA_HTML.encode("utf-8"))
            return
        if path == "/manifest.webmanifest":
            body = json.dumps(_WEB_MANIFEST).encode("utf-8")
            self._send_bytes(HTTPStatus.OK, "application/manifest+json; charset=utf-8", body)
            return
        if path == "/icon.svg":
            self._send_bytes(HTTPStatus.OK, "image/svg+xml", _APP_ICON_SVG.encode("utf-8"))
            return
        if path == "/api/status":
            body = json.dumps(self._remote.get_telemetry()).encode("utf-8")
            self._send_bytes(HTTPStatus.OK, "application/json", body)
            return
        if path == "/ws":
            self._handle_websocket()
            return
        self._send_bytes(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"not_found"}')

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/api/locomotion/stop":
            sent = self._remote.locomotion.zero_all(reason="beacon")
            body = json.dumps({"ok": True, "zero_packets": sent}).encode("utf-8")
            self._send_bytes(HTTPStatus.OK, "application/json", body)
            return
        if path == "/api/command":
            try:
                payload = self._read_json_body()
            except Exception:
                self._send_bytes(HTTPStatus.BAD_REQUEST, "application/json", b'{"error":"invalid_json"}')
                return
            self._remote.handle_client_payload(payload)
            body = json.dumps({"ok": True}).encode("utf-8")
            self._send_bytes(HTTPStatus.OK, "application/json", body)
            return
        self._send_bytes(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"not_found"}')

    def _handle_websocket(self) -> None:
        upgrade = (self.headers.get("Upgrade") or "").strip().lower()
        key = (self.headers.get("Sec-WebSocket-Key") or "").strip()
        if upgrade != "websocket" or not key:
            self._send_bytes(HTTPStatus.BAD_REQUEST, "text/plain", b"Expected WebSocket upgrade")
            return

        accept = base64.b64encode(
            hashlib.sha1((key + _WS_MAGIC_GUID).encode("ascii")).digest()
        ).decode("ascii")

        self.send_response(HTTPStatus.SWITCHING_PROTOCOLS)
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept)
        self.end_headers()

        conn: socket.socket = self.connection
        conn.settimeout(0.25)
        send_lock = threading.Lock()
        stop_ev = threading.Event()
        remote = self._remote

        def send_frame(opcode: int, payload: bytes) -> bool:
            frame = _ws_encode_frame(opcode, payload)
            with send_lock:
                try:
                    conn.sendall(frame)
                    return True
                except OSError:
                    return False

        def telemetry_pump() -> None:
            # Push initial snapshot immediately, then ~5 Hz updates.
            while not stop_ev.is_set() and not remote._stop_event.is_set():
                snap = remote.get_telemetry()
                msg = json.dumps({"type": "telemetry", "data": snap}).encode("utf-8")
                if not send_frame(0x1, msg):
                    break
                stop_ev.wait(0.20)

        pump_thread = threading.Thread(target=telemetry_pump, name="web-remote-ws-tx", daemon=True)
        pump_thread.start()

        try:
            while not remote._stop_event.is_set():
                try:
                    opcode, payload = _ws_read_frame(conn)
                except socket.timeout:
                    continue
                except (EOFError, OSError, ValueError):
                    break

                if opcode == 0x8:  # Close
                    send_frame(0x8, b"")
                    break
                if opcode == 0x9:  # Ping -> Pong
                    send_frame(0xA, payload)
                    remote.locomotion.heartbeat()
                    continue
                if opcode == 0xA:  # Pong
                    remote.locomotion.heartbeat()
                    continue
                if opcode == 0x1:  # Text
                    try:
                        data = json.loads(payload.decode("utf-8"))
                    except Exception:
                        continue
                    if isinstance(data, dict):
                        remote.handle_client_payload(data)
        finally:
            stop_ev.set()
            remote.locomotion.on_client_disconnect()
            pump_thread.join(timeout=0.5)


class WebRemoteServer:
    """Background daemon LAN server providing PWA UI, WebSocket telemetry, and OSC locomotion."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = DEFAULT_WEB_REMOTE_PORT,
        osc_host: str = "127.0.0.1",
        osc_port: int = 9000,
        dry_run: bool = False,
        failsafe_timeout_s: float = 0.50,
        locomotion: LocomotionOSCController | None = None,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.locomotion = locomotion or LocomotionOSCController(
            host=osc_host,
            port=osc_port,
            dry_run=dry_run,
            failsafe_timeout_s=failsafe_timeout_s,
        )
        self._commands: queue.Queue[RemoteCommand] = queue.Queue()
        self._telemetry_lock = threading.Lock()
        self._telemetry: dict[str, Any] = {
            "hz": 0.0,
            "cam_a_roi_pct": 0.0,
            "cam_b_roi_pct": 0.0,
            "steamvr_connected": False,
            "tracker_backend": "steamvr",
            "tracking_enabled": True,
            "profile": "3pt",
            "smooth_preset": "balanced",
            "tpose_active": False,
            "tpose_status": "",
            "run_active": False,
            "last_event": "Ready",
        }
        self._stop_event = threading.Event()
        self._httpd: _WebRemoteHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._watchdog_thread: threading.Thread | None = None
        self.actual_port: int = self.port

    @property
    def lan_url(self) -> str:
        return f"http://{get_local_lan_ip()}:{self.actual_port}"

    def start(self) -> str:
        if self._httpd is not None:
            return self.lan_url
        self._stop_event.clear()
        self._httpd = _WebRemoteHTTPServer((self.host, self.port), _WebRemoteRequestHandler, self)
        self.actual_port = int(self._httpd.server_address[1])
        self._http_thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="web-remote-http",
            daemon=True,
        )
        self._http_thread.start()
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop,
            name="web-remote-watchdog",
            daemon=True,
        )
        self._watchdog_thread.start()
        return self.lan_url

    def _watchdog_loop(self) -> None:
        while not self._stop_event.wait(0.05):
            self.locomotion.check_failsafe()

    def stop(self) -> None:
        self._stop_event.set()
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            finally:
                self._httpd = None
        if self._http_thread is not None:
            self._http_thread.join(timeout=1.5)
            self._http_thread = None
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=1.0)
            self._watchdog_thread = None
        self.locomotion.close()

    def enqueue_command(self, action: str, value: Any = None) -> None:
        self._commands.put(RemoteCommand(action=str(action), value=value))

    def poll_commands(self) -> list[RemoteCommand]:
        cmds: list[RemoteCommand] = []
        while True:
            try:
                cmds.append(self._commands.get_nowait())
            except queue.Empty:
                break
        return cmds

    def handle_client_payload(self, payload: dict[str, Any]) -> None:
        msg_type = str(payload.get("type", "")).strip().lower()
        if msg_type == "ping":
            self.locomotion.heartbeat()
            return
        if msg_type == "locomotion" or any(
            k in payload for k in ("vertical", "horizontal", "look_horizontal", "jump", "run", "force_zero")
        ):
            self.locomotion.update_axes(
                vertical=payload.get("vertical"),
                horizontal=payload.get("horizontal"),
                look_horizontal=payload.get("look_horizontal"),
                jump=payload.get("jump"),
                run=payload.get("run"),
                toggle_run=bool(payload.get("toggle_run", False)),
                force_zero=bool(payload.get("force_zero", False)),
            )
            return
        action = payload.get("action")
        if action:
            self.enqueue_command(str(action), payload.get("value"))

    def update_telemetry(self, snapshot: dict[str, Any]) -> None:
        with self._telemetry_lock:
            self._telemetry.update(snapshot)
            self._telemetry["run_active"] = self.locomotion.run_enabled

    def get_telemetry(self) -> dict[str, Any]:
        with self._telemetry_lock:
            out = dict(self._telemetry)
            out["run_active"] = self.locomotion.run_enabled
            return out
