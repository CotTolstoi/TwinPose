"""TwinCam over a USB cable: a TCP tunnel made by adb (Android's USB debugging tool)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

APP_COMPONENT = "org.twinpose.cam/.MainActivity"


class UsbError(RuntimeError):
    """A problem the user can fix: no adb, no phone, USB debugging not allowed."""


def find_adb() -> str:
    name = "adb.exe" if os.name == "nt" else "adb"
    roots = [os.environ.get("ANDROID_HOME"), os.environ.get("ANDROID_SDK_ROOT")]
    if os.environ.get("LOCALAPPDATA"):
        roots.append(str(Path(os.environ["LOCALAPPDATA"]) / "Android" / "Sdk"))
    for root in roots:
        if root and (path := Path(root) / "platform-tools" / name).is_file():
            return str(path)
    found = shutil.which("adb")
    if found:
        return found
    raise UsbError("adb was not found; install Android SDK Platform-Tools to use TwinCam over USB")


def _adb(*args: str, timeout_s: float = 10.0) -> str:
    try:
        result = subprocess.run(
            [find_adb(), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise UsbError(f"adb {args[0]} did not answer") from exc
    if result.returncode != 0:
        raise UsbError((result.stderr or result.stdout).strip() or f"adb {args[0]} failed")
    return result.stdout


def parse_devices(output: str) -> list[tuple[str, str, str]]:
    """(serial, state, model) of every phone in the output of `adb devices -l`."""
    devices = []
    for line in output.splitlines()[1:]:
        fields = line.split()
        if len(fields) >= 2 and not line.startswith("*"):
            model = next((f[6:] for f in fields[2:] if f.startswith("model:")), fields[0])
            devices.append((fields[0], fields[1], model.replace("_", " ")))
    return devices


def list_devices() -> list[tuple[str, str, str]]:
    return parse_devices(_adb("devices", "-l"))


def select_device(serial: str = "") -> str:
    devices = list_devices()
    if serial:
        devices = [d for d in devices if d[0] == serial]
    if not devices:
        raise UsbError(f"phone {serial} is not connected" if serial else "no phone is connected by USB")
    ready = [d[0] for d in devices if d[1] == "device"]
    if not ready:
        raise UsbError("allow USB debugging on the phone's screen")
    if len(ready) > 1:
        raise UsbError(f"several phones are connected; use twincam://usb/SERIAL with one of: {', '.join(ready)}")
    return ready[0]


def forward(serial: str, phone_port: int) -> int:
    """Local TCP port that leads to the phone. An existing tunnel is reused, so several programs can share it."""
    remote = f"tcp:{phone_port}"
    for line in _adb("forward", "--list").splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0] == serial and fields[2] == remote and fields[1].startswith("tcp:"):
            return int(fields[1][4:])
    return int(_adb("-s", serial, "forward", "tcp:0", remote).strip())


def start_app(serial: str) -> None:
    _adb("-s", serial, "shell", "am", "start", "-n", APP_COMPONENT)


__all__ = ["UsbError", "find_adb", "forward", "list_devices", "parse_devices", "select_device", "start_app"]
