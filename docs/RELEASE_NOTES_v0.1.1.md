# TwinPose v0.1.1

First public release: full-body tracking for SteamVR and Blender from two phones.

**This is an early version.** Cameras, calibration, recording and the Blender preview have been tested with real phones. The SteamVR output has not been tested yet in a live SteamVR / VRChat session.

## Highlights

- **TwinCam**, our own Android camera app (included as `TwinCam.apk`): H.264 over Wi-Fi or USB, full manual control, 60, 120 or 240 FPS on phones that support it, and a capture time in every frame.
- **Much less delay at high frame rates:** in a test with simulated phones the PC part fell from 289 to 39 ms at 60 FPS. At 30 FPS it is about 24 ms.
- **Steadier feet** when one camera loses a leg.
- **Record and replay** both camera videos, plus a report that rates a recording or compares two.
- **`light` mode** for weaker NVIDIA cards.
- **Experimental DirectML** for AMD and Intel cards. It has not been tested on such cards yet.

## Install

1. Download and unpack `TwinPose-0.1.1.zip`.
2. In that folder run `powershell -ExecutionPolicy Bypass -File .\install.ps1`.
3. Start `.\.venv\Scripts\python.exe twinpose_launcher.py` and follow the [README](https://github.com/CotTolstoi/TwinPose#quick-start).

You need Windows 10 / 11, Python 3.12, an NVIDIA card and two Android phones or webcams.

## Good to know

- Phones must be calibrated once, and again after a camera moves.
- Fast kicks can still lag or drop out briefly.
- The neural network weights are for non-commercial use only.

`TwinPose-0.1.1.zip.sha256` holds the checksum of the zip.
