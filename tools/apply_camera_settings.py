"""Apply camera_settings.json to IP Webcam phones and verify the result.

IP Webcam answers "Ok" but ignores manual sensor settings while its camera is idle,
so a /video stream is held open while the settings are applied.

    py tools/apply_camera_settings.py [--file camera_settings.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

DEFAULT_FILE = Path(__file__).resolve().parent.parent / "camera_settings.json"
TIMEOUT_S = 6.0


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as resp:
        return resp.read()


def _same(expected: str, actual: str | None) -> bool:
    try:
        return abs(float(expected) - float(actual)) < 1e-6  # "0.30" == "0.3"
    except (TypeError, ValueError):
        return str(expected) == str(actual)


def apply_camera(name: str, url: str, settings: dict[str, str]) -> bool:
    stop = threading.Event()
    streaming = threading.Event()

    def hold_stream() -> None:
        try:
            with urllib.request.urlopen(f"{url}/video", timeout=TIMEOUT_S) as resp:
                while not stop.is_set() and resp.read(65536):
                    streaming.set()
        except OSError:
            pass  # reported below as "no video"

    holder = threading.Thread(target=hold_stream, daemon=True)
    holder.start()
    try:
        if not streaming.wait(TIMEOUT_S + 2.0):
            print(f"[{name}] ERROR: no video from {url} (is the IP Webcam server running?)")
            return False
        time.sleep(1.5)
        for key, value in settings.items():
            _get(f"{url}/settings/{key}?set={value}")
            time.sleep(0.4)
        time.sleep(1.0)
        current = json.loads(_get(f"{url}/status.json"))["curvals"]
    except (OSError, ValueError, KeyError) as exc:
        print(f"[{name}] ERROR: {exc}")
        return False
    finally:
        stop.set()
        holder.join(3.0)

    wrong = {k: (v, current.get(k)) for k, v in settings.items() if not _same(v, current.get(k))}
    for key, (want, got) in wrong.items():
        print(f"[{name}] MISMATCH {key}: wanted {want}, phone reports {got}")
    if not wrong:
        print(f"[{name}] OK: " + ", ".join(f"{k}={v}" for k, v in settings.items()))
    return not wrong


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply saved IP Webcam settings to both phones.")
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE, help="Settings JSON (default: camera_settings.json)")
    args = parser.parse_args()
    cameras = json.loads(args.file.read_text(encoding="utf-8"))["cameras"]
    results = [apply_camera(name, cam["url"].rstrip("/"), cam["settings"]) for name, cam in cameras.items()]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
