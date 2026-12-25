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

Options: `exposure_ns` (10000000), `iso` (3200), `focus_distance` (0.30), `bitrate` (8000000), `width`, `height`, `fps`, `sync_period_us` (0 = off; the same value on both phones locks their exposures together if both sensors support that frame period).

Anyone on the same network can open the camera while the app is on screen, as with IP Webcam. Use it on a trusted network only.

## Protocol (port 8090, little-endian)

- **TCP:** the PC sends one JSON line with the settings and gets one JSON line back, then binary packets: a 40-byte header `<IBBHIIqqII` (magic `TPC1`, key frame, 0, 0, sequence, size, mid-exposure ns, sent ns, exposure us, rolling shutter us) followed by an H.264 access unit. Later JSON lines from the PC are commands: `set`, `shift`, `key`.
- **UDP:** `<IIq` (magic `TPPG`, sequence, PC ns) is answered with the same 16 bytes plus the phone's `System.nanoTime()`.
