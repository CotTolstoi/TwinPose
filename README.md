# TwinPose

**Full-body tracking for SteamVR and Blender from two ordinary phones.** No trackers on your body: two cameras watch you, a neural network finds your joints in both pictures, and TwinPose turns them into 3D tracker poses for your hips and feet (3, 6 or 8 trackers).

![A mannequin repeats high knee raises and a deep squat tracked by two phones](docs/media/twinpose_demo.webp)

*Real movements recorded with two phones, tracked by TwinPose and rendered in Blender. The green dots are the three trackers sent to SteamVR by default: hips and feet.*

> **Status: `v0.1.1`, early development.** Tracking, calibration, recording and the Blender preview have been tested with real phones. The SteamVR output has **not** been tested yet in a live SteamVR / VRChat session, so expect rough edges there.

## Features

- **Two phones or two webcams.** Use the bundled Android app **TwinCam** (recommended), [IP Webcam](https://play.google.com/store/apps/details?id=com.pas.webcam), or USB webcams.
- **TwinCam:** H.264 video over Wi-Fi or USB, manual exposure, ISO, focus and zoom, up to 120 or 240 FPS on phones that support it. Every frame carries its capture time, so you do not have to measure the delay between the phones.
- **One window for everything:** calibration, camera settings, start checks, tracking, recording and the Blender viewer.
- **Steady legs:** bone lengths, left/right swap protection, and recovery of a foot that only one camera sees.
- **Outputs:** SteamVR (through the SlimeVR driver), Blender, and VRChat OSC with hand gestures.
- **Record once, replay any time:** save both videos, run the tracker on them again, and rate or compare recordings.
- **`light` mode** for weaker NVIDIA cards.

## Requirements

| | |
| :--- | :--- |
| System | Windows 10 / 11 (64-bit), Python 3.12 |
| Graphics card | NVIDIA with an up-to-date driver. AMD and Intel are [experimental](#amd-and-intel-graphics-cards-experimental) |
| Cameras | Two Android phones or two USB webcams, on tripods or shelves |
| For SteamVR | [SlimeVR OpenVR driver](https://github.com/SlimeVR/SlimeVR-OpenVR-Driver) |
| For the preview | Blender 3.6 – 5.x (optional) |
| For calibration | One printed A4 page |

## Quick start

### 1. Install

Download `TwinPose-0.1.1.zip` from [Releases](https://github.com/CotTolstoi/TwinPose/releases), unpack it, open PowerShell in that folder and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
.\.venv\Scripts\python.exe twinpose_launcher.py
```

The second command opens TwinPose; use it every time. The first start downloads the neural networks. In the commands below, `python` means `.\.venv\Scripts\python.exe`.

### 2. Set up the phones

1. Download `TwinCam.apk` from [Releases](https://github.com/CotTolstoi/TwinPose/releases) on both phones (Android 8 or newer) and install it; it is also in the zip (or run `adb install -r TwinCam.apk` with USB debugging on).
2. Open TwinCam on both phones and keep it on the screen. It shows the phone's address.
3. In TwinPose click **TwinCam Control...**, connect both phones, set up the picture and save it as a profile.
4. Click **Use TwinCam Profile**.

Good settings to start with:

- **1280×960 at 30 FPS.** It shows more of the room above and below you than 1280×720.
- **Exposure 10 ms**, or shorter if you have bright light. Long exposure smears fast legs.
- **The lowest ISO that still gives a bright picture**, with focus and white balance locked. A lamp helps more than any setting.
- Both cameras must see you from head to feet, from directions about 35–45° apart.

Anyone on the same network can open the picture while TwinCam is on the screen. Use it only on a network you trust.

<details>
<summary>Using IP Webcam or USB webcams instead</summary>

- **IP Webcam:** 1280×720, 30 FPS, manual exposure, ISO and focus, MJPEG quality 50–65%. The address is `http://<PHONE_IP>:8080/video`.
- **USB webcams:** choose **Standard (List)** and click **Scan Local Cameras**.
- These cameras do not report capture times. After mono calibration run **Delay / Sync Probe**, then click **Load Measured Delay**.

</details>

### 3. Calibrate

Print the [calibration board](docs/media/calibration_board_A4.pdf) on A4 at 100% scale ("Actual size", not "Fit to page"). Glue it to something flat. Check with a ruler that one square is 55 mm.

Then, in the **Calibration** section:

1. **Mono Calibrate Cam A** and **Mono Calibrate Cam B**: show the board to one camera at a time, 0.4–1.2 m away and tilted in different directions.
2. **Stereo Calibrate**: put the cameras in their final places and show the board to both at once.
3. **T-pose**: start tracking, press **T** in the preview window (**F1** with *Safe Hotkeys*) and stand in a T-pose until the countdown ends.

If a camera moves, repeat steps 2 and 3. Changing between 30 FPS and faster modes also needs a new calibration, because phones often crop the picture differently there.

### 4. Track

**Blender:** click **Launch Blender Viewer**, choose **Blender Preview (Dry-Run)** and click **Start Tracking**.

**SteamVR:** install the SlimeVR OpenVR driver, start SteamVR and wait until **SlimeVR Pipe** turns green. Choose **SteamVR (SlimeVR Pipe)** and click **Start Tracking**. To check SteamVR without any cameras, run `python tools/steamvr_pipe_check.py`: it moves three trackers.

VRChat OSC, gestures and hotkeys are described in [`STAGE2_README.md`](STAGE2_README.md) (in Ukrainian).

## Record and compare

Tick **Record Video Session** before you start. To run the tracker on a recording and watch it in Blender:

```powershell
python run_stage2_fbt.py --replay-video-dir recordings/<SESSION> --replay-realtime --dry-run --blender-preview
```

To rate a recording, or compare two:

```powershell
python tools/session_report.py recordings/<SESSION>
python tools/session_report.py recordings/<FIRST> recordings/<SECOND>
```

The report finds cut-off feet, dark pictures and a calibration that no longer fits. To compare, record the same exercises both times, at least 40 seconds each.

## Performance

Measured on an RTX 3090. The delay is only what the PC adds; phone and network delay come on top. It was measured with a recorded person sent by two simulated phones.

| Cameras | Poses per second | Delay added by the PC |
| :--- | :--- | :--- |
| 30 + 30 FPS | 29.5 | 24 ms |
| 60 + 60 FPS | 54 | 37 ms |
| 120 + 30 FPS | 55 | 29 ms |

| Mode | Time per pair of pictures | Video memory |
| :--- | :--- | :--- |
| `balanced` (default) | 13.7 ms | 778 MB |
| `light` | 8.2 ms | 458 MB |

`light` is a little less accurate and lets the feet tremble more. It has not been tested on a weak card yet.

## Known limits

- Fast kicks are the hardest part: feet can lag or drop out briefly, above all when they leave one camera's picture.
- One person at a time.
- `steamvr_mode.ps1` and the **SteamVR Helper** need backup folders from the author's PC. On other PCs use them only for `audit`.
- Running without a graphics card works (**Allow CPU**) but is too slow for live tracking.

### AMD and Intel graphics cards (experimental)

`.\install.ps1 -DirectML` creates a separate environment in `.venv-directml`. It has only been run on an NVIDIA card so far, so reports from AMD and Intel owners are welcome.

## For developers

```powershell
git clone https://github.com/CotTolstoi/TwinPose.git
cd TwinPose
powershell -ExecutionPolicy Bypass -File .\install.ps1
.\.venv\Scripts\python.exe -m pytest
```

| Path | What it is |
| :--- | :--- |
| `twinpose_launcher.py` | Main window |
| `twincam_control.py` | Camera settings for phones with TwinCam |
| `run_stage2_fbt.py` | The tracker |
| `calibrate_stereo.py`, `cam_sync_probe.py` | Calibration and delay measurement |
| `tracker_stage1/`, `tracker_stage2/` | Cameras; pose, 3D, filter and outputs |
| `tools/` | Blender viewer, session report, SteamVR check |
| `android/twincam/` | TwinCam source code and [its README](android/twincam/README.md) |
| `build_release.ps1` | Builds the release zip and stops if it finds private data |

## License

The code is under the [MIT license](LICENSE). The neural networks (`YOLOX-m` and `RTMPose-m` with Halpe-26) are downloaded separately. Their weights carry **non-commercial** restrictions, so a commercial product needs other models.
