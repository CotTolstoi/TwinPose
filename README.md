# TwinPose

**TwinPose** is a dual-camera optical Full-Body Tracking (FBT) pipeline for **SteamVR** and **Blender** built in Python. It triangulates 2D Halpe-26 body-and-foot keypoints from two synchronized cameras (Android smartphones via IP Webcam over Wi-Fi or USB webcams) into 3D tracker poses (3-point, 6-point, or 8-point) and outputs them to SteamVR through the SlimeVR OpenVR Named Pipe (`\\.\pipe\SlimeVRDriver`) or streams them live to Blender over UDP.

> **Status: `v0.1.1` (Early Development)**
> - Tested end-to-end through stereo calibration and Blender 3D preview (`--dry-run`).
> - **Known alpha limitations:**
>   - **Windows + NVIDIA CUDA** (`onnxruntime-gpu` + CUDA/cuDNN). AMD/Intel through DirectML is experimental (`.\install.ps1 -DirectML`) and has not been tested on AMD or Intel hardware.
>   - **Live SteamVR / VRChat stress test** (without `--dry-run`) is still pending.

## Demo

![TwinPose Blender 3D Preview Demo](docs/media/twinpose_demo.gif)

*Live 3D preview in Blender (`tools/blender_fbt_viewer.py`, `--dry-run`) showing optical leg raises, kicks, squats, and 360° turning from two synchronized Wi-Fi cameras.*

## Features

- **PySide6 Desktop Launcher (`twinpose_launcher.py`)**: Configure Cam A & Cam B sources independently as **`IP (URL)`** (manual stream URL) or **`Standard (List)`** (dropdown populated by **Scan Local Cameras**), run Mono / Delay / Stereo calibration, inspect preflight checks, launch the Blender 3D viewer, and start tracking to SteamVR or Blender from a single window.
- **Two-Step Stereo Calibration (`calibrate_stereo.py`)**: ChArUco mono intrinsics (`intrinsics.json`) + `CALIB_FIX_INTRINSIC` stereo extrinsics (`calibration.toml`).
- **Camera Sync & Latency Probe (`cam_sync_probe.py`)**: Measures per-camera FPS, jitter, and relative `Cam B − Cam A` delay offset (`--cam-a-delay-ms`).
- **Real-Time 3D Tracking Pipeline (`run_stage2_fbt.py`)**:
  - Skeleton-guided ROI tracking (`YOLOX-m` + `RTMPose-m Halpe-26` via `rtmlib` / ONNX Runtime CUDA).
  - DLT triangulation, One Euro smoothing, kinematic bone-length invariants, ankle-swap guard, and short occlusion hold.
  - Native SteamVR output via `\\.\pipe\SlimeVRDriver` (`3pt`, `6pt`, `8pt`), optional VRChat OSC macro-gestures, and live Blender UDP preview (`127.0.0.1:9870`).

## Requirements

- **OS:** Windows 10 / 11 (64-bit)
- **Python:** 3.12
- **GPU:** NVIDIA GPU with CUDA / cuDNN runtime compatible with `onnxruntime-gpu`
- **Cameras:** Two Android smartphones running [IP Webcam](https://play.google.com/store/apps/details?id=com.pas.webcam) (1280×720 MJPEG over Wi-Fi) or two USB webcams
- **Python packages:** listed in `requirements.txt` (`PySide6`, `numpy`, `opencv-contrib-python`, `onnxruntime-gpu`, `rtmlib`, plus `pytest` for tests)
- **Optional:**
  - **SteamVR** + **SlimeVR-OpenVR-Driver** (`\\.\pipe\SlimeVRDriver`) for VR tracker output
  - **Blender 3.6 – 5.x** for the real-time 3D preview (`tools/blender_fbt_viewer.py`)

## Quick Start

### 1. Install Dependencies & Launch TwinPose UI

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
.\.venv\Scripts\python.exe twinpose_launcher.py
```

Run launcher unit tests (Git checkout only, the release zip has no tests):

```powershell
python -m pytest tests/test_twinpose_launcher.py -v
```

The launcher saves your camera URLs, delay offset, Blender path, and tracking options locally in `twinpose_config.json` (git-ignored).

### 2. Camera Setup (Android IP Webcam)

For stable triangulation, lock sensor settings on both phones in IP Webcam:
- Resolution: `1280x720`, FPS: `30`
- Manual exposure & ISO, manual/fixed focus (disable autofocus)
- Keep MJPEG quality at `50%–65%` (going lower hurts RTMPose keypoint accuracy without removing Wi-Fi jitter)
- Place cameras at ~35°–45° convergence angle covering head-to-feet

### 3. Calibration Workflow

Run the steps in order from the **Calibration** section of the launcher (or via CLI):

1. **Mono Calibration (Cam A & Cam B)** — captures ChArUco board views and writes `intrinsics.json`:
   ```powershell
   python calibrate_stereo.py mono --cam a --source http://<PHONE_A_IP>:8080/video
   python calibrate_stereo.py mono --cam b --source http://<PHONE_B_IP>:8080/video
   ```
   For USB webcams, pass the device index instead (e.g. `--source 0`, `--source 1`).
2. **Delay / Sync Probe** — measures relative camera delay and saves `cam_sync_out/sync_report.json`:
   ```powershell
   python cam_sync_probe.py --cam-a http://<PHONE_A_IP>:8080/video --cam-b http://<PHONE_B_IP>:8080/video
   ```
   Click **Load Measured Delay** in the launcher to populate `Cam A Delay (ms)`.
3. **Stereo Calibration** — computes camera baseline and extrinsics into `calibration.toml`:
   ```powershell
   python calibrate_stereo.py stereo --cam0 http://<PHONE_A_IP>:8080/video --cam1 http://<PHONE_B_IP>:8080/video --cam-a-delay-ms 8.0 --min-common-corners 4 --max-sync-err-ms 50.0
   ```
4. **T-Pose Alignment** — once tracking starts, stand in a neutral T-pose and press **`F1`** (with `--safe-hotkeys`) or **`T`** in the preview window to save `tpose_alignment.json`.

## Output Targets

### Blender 3D Preview (Dry-Run)

1. In TwinPose Launcher, set your `blender.exe` path (if not in `PATH`) and click **Launch Blender Viewer** (runs `blender --python tools/blender_fbt_viewer.py` listening on UDP `127.0.0.1:9870`).
2. Select **Blender Preview (Dry-Run)** as the Output Target and click **Start Tracking**.

### SteamVR (SlimeVR Pipe)

1. Ensure `driver_slimevr` is enabled in SteamVR (you can audit or switch modes via the **SteamVR Helper** dropdown in the launcher or `powershell -ExecutionPolicy Bypass -File .\steamvr_mode.ps1 -Mode audit`).
2. Start SteamVR and confirm the **SlimeVR Pipe** preflight indicator turns green (`Active`).
3. Select **SteamVR (SlimeVR Pipe)** (or **SteamVR + Blender Preview**) and click **Start Tracking**.

For detailed SteamVR mode switching, VRChat OSC setup, macro-gestures, and hotkeys, see [`STAGE2_README.md`](STAGE2_README.md).

## Project Structure

- `twinpose_launcher.py` — PySide6 desktop launcher
- `run_stage2_fbt.py` — Main Stage 2 stereo FBT runtime
- `calibrate_stereo.py` — ChArUco mono + stereo calibration CLI
- `cam_sync_probe.py` — Camera discovery, FPS/jitter diagnostics, and flash-based sync probe
- `tracker_stage1/` — Camera capture, calibration loaders, and base pose estimation
- `tracker_stage2/` — ROI pose tracker, DLT triangulation, kinematic filtering, SteamVR/OSC output, gestures
- `tools/blender_fbt_viewer.py` — Standalone real-time 3D viewer for Blender 3.6–5.x
- `steamvr_mode.ps1` / `launch_vrchat_fbt.ps1` — Windows SteamVR driver switcher & preflight scripts

## Model & Licensing Notice

TwinPose currently uses `YOLOX-m` and `RTMPose-m (body7-halpe26)` via `rtmlib`. Note that Halpe-26 / RTMPose pretrained weights carry **non-commercial** dataset/model license restrictions. For any commercial distribution, these weights must be replaced with commercially licensed pose models.
