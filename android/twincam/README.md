# TwinCam

Android camera app for TwinPose. It replaces IP Webcam: hardware H.264 instead of MJPEG, manual exposure, ISO and focus, and a true capture time for every frame, so the sync offset does not have to be measured.

## Install

Needs the Android SDK (build-tools and a platform) and JDK 17+. Connect the phone with USB debugging enabled:

```powershell
.\android\twincam\build.ps1 -Install          # add -Serial <id> when several phones are connected
py -m pip install -r requirements.txt         # adds PyAV, the H.264 decoder
```

Open TwinCam on the phone and keep it on screen. It shows the address to use as `--cam0` / `--cam1`:

```powershell
py run_stage2_fbt.py --cam0 "twincam://192.168.31.5:8090?iso=6400" --cam1 "twincam://192.168.31.252:8090?iso=3200" ...
```

The easiest way to choose settings is **`py twincam_control.py`** (or *TwinCam Control...* in the launcher): live picture of both phones, sliders, automatic ISO and focus, profiles. It also works while the tracker runs, then without the picture. *Use TwinCam Profile* in the launcher takes the saved addresses.

### USB

`twincam://usb` instead of the address, or `twincam://usb/SERIAL` when several phones are connected (`adb devices` lists them). It needs USB debugging and `adb` from the Android SDK Platform-Tools. The app is opened on the phone automatically.

### Options

`exposure_ns` (10000000), `iso` (3200), `focus_distance` in dioptres (0.30), `bitrate` (8000000), `width`, `height`, `fps`, `zoom` (1.0), `pan_x` / `pan_y` (-1..1, ignored by phones that only zoom to the centre), `white_balance`, `white_balance_lock`, `noise_reduction`, `sharpening` (Android's mode numbers), `torch`, `camera_id`, `sync_period_us` (0 = off; the same value on both phones locks their exposures together if both sensors support that frame period).

### 60 and 120 FPS

`?fps=120&exposure_ns=5000000` asks for a fast camera mode; the phone answers with an error if it has none for that size. The exposure is limited to the frame period, so it needs bright light. The bitrate defaults to 16 Mbit/s above 30 FPS, and `sync_period_us` cannot be combined with it.

Tested on a Redmi Note 8 2021 (MT6768, TrebleDroid 13): 120 FPS works. Its camera has no 60 FPS mode, so TwinCam records at 120 and sends every second frame. Android refuses the standard high-speed session on that phone, so TwinCam sets MediaTek's `smvrMode` parameter instead. Frames leave that camera in groups of four, which makes the delay about 20 ms longer than at 30 FPS.

Anyone on the same network can open the camera while the app is on screen, as with IP Webcam. Use it on a trusted network only.

## Protocol (port 8090, little-endian)

- **TCP, video:** the PC sends one JSON line with the settings and gets one JSON line back, then binary packets: a 40-byte header `<IBBHIIqqII` (magic `TPC1`, key frame, 0, 0, sequence, size, mid-exposure ns of the first row, sent ns, exposure us, rolling shutter us) followed by an H.264 access unit. Later JSON lines from the PC are commands: `set`, `shift`, `key`.
- **TCP, `{"role": "control"}`:** every JSON line is a command and is answered with the phone's status; `"describe": 1` adds the camera's capabilities.
- **TCP, `{"role": "clock"}`:** the pings below over TCP, for USB.
- **UDP:** `<IIq` (magic `TPPG`, sequence, PC ns) is answered with the same 16 bytes plus the phone's `System.nanoTime()`.
