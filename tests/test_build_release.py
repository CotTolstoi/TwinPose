"""build_release.ps1 on a throwaway git repository with the same file names as the project."""

from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "build_release.ps1"
APK = "android/twincam/build/TwinCam.apk"
TOP = "TwinPose-1.2.3/"
# Joined here so that this file does not contain what the script looks for.
PHONE_IP = ".".join(("192", "168", "7", "9"))
USER_PATH = "\\".join(("C:", "Users", "somebody", "project"))

pytestmark = pytest.mark.skipif(sys.platform != "win32" or not shutil.which("git"), reason="needs Windows and git")


def git(cwd: Path, *args: str) -> str:
    command = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.autocrlf=false", *args]
    return subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8").stdout


def write(repo: Path, name: str, data: str | bytes) -> None:
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    folder = tmp_path / "мій проєкт"
    for name in git(ROOT, "ls-files").splitlines():
        write(folder, name, f"content of {Path(name).name}\n")
    write(folder, "twinpose_launcher.py", 'APP_VERSION = "1.2.3"\n')
    write(folder, "calibration.toml", f'source = "http://{PHONE_IP}:8080/video"\n')
    write(folder, "camera_settings.json", "{}")
    shutil.copy(SCRIPT, folder)
    git(folder, "init", "-q")
    commit(folder)
    return folder


def commit(repo: Path) -> None:
    git(repo, "add", "--all", "--force", ".")
    git(repo, "commit", "-q", "-m", "x")


def build(repo: Path) -> tuple[int, str, Path]:
    out = repo.parent / "out put"
    command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(repo / SCRIPT.name), "-OutDir", str(out)]
    result = subprocess.run(command, capture_output=True, timeout=120)
    # The console wraps long lines, so the text is compared without white space.
    text = "".join((result.stdout + result.stderr).decode("ascii", "replace").split())
    return result.returncode, text, out


def apk_with(name: str, data: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as apk:
        apk.writestr(name, data)
    return buffer.getvalue()


def test_release_has_only_listed_files_and_matching_hashes(repo: Path) -> None:
    write(repo, APK, apk_with("classes.dex", b"dex"))
    write(repo, "tracker_stage1/capture.py", "not committed\n")
    code, text, out = build(repo)
    assert code == 0, text
    assert "UncommittedchangesareNOTinthezip" in text
    assert sorted(p.name for p in out.iterdir()) == ["TwinPose-1.2.3.files.txt", "TwinPose-1.2.3.zip", "TwinPose-1.2.3.zip.sha256"]

    data = (out / "TwinPose-1.2.3.zip").read_bytes()
    assert (out / "TwinPose-1.2.3.zip.sha256").read_text() == f"{hashlib.sha256(data).hexdigest()} *TwinPose-1.2.3.zip\n"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        files = {i.filename: archive.read(i) for i in archive.infolist() if not i.is_dir()}
    listed = [line.split(maxsplit=2) for line in (out / "TwinPose-1.2.3.files.txt").read_text().splitlines()[1:]]
    assert {name: (digest, int(size)) for digest, size, name in listed} == {
        name: (hashlib.sha256(content).hexdigest(), len(content)) for name, content in files.items()
    }

    assert all(name.startswith(TOP) for name in files)
    names = {name.removeprefix(TOP) for name in files}
    assert {"TwinCam.apk", "LICENSE", "install.ps1", "run_stage2_fbt.py", "tracker_stage2/rig.py", "tools/blender_fbt_viewer.py"} <= names
    assert not [n for n in names if n.endswith((".toml", ".bak")) or n.startswith((".", "tests/", "test_", "CLAUDE"))]
    assert not names & {"intrinsics.json", "intrinsics.golden.json", "tpose_alignment.json", "camera_settings.json", "docs/PROJECT_STATE.md"}
    assert files[TOP + "tracker_stage1/capture.py"].strip() == b"content of capture.py"


def test_release_without_apk_warns(repo: Path) -> None:
    code, text, out = build(repo)
    assert code == 0, text
    assert "TwinCam.apkhasnotbeenbuilt" in text
    with zipfile.ZipFile(out / "TwinPose-1.2.3.zip") as archive:
        assert TOP + "TwinCam.apk" not in archive.namelist()


def test_private_data_stops_the_build(repo: Path) -> None:
    code, text, out = build(repo)
    assert code == 0, text
    write(repo, "README.md", f"ok\nOpen http://{PHONE_IP}:8080.\n")
    write(repo, "tracker_stage1/capture.py", f"p = r'{USER_PATH}'\n")
    write(repo, "tracker_stage2/rig.py", f"u = 'file:///{USER_PATH.replace(chr(92), '/')}'\n")
    write(repo, "gestures_config.json", f"http://{PHONE_IP}".encode("utf-16"))
    write(repo, "android/twincam/src/release.jks", b"\0")
    write(repo, "android/twincam/res/raw/k.txt", "-----BEGIN " + "RSA PRIVATE KEY-----\n")
    commit(repo)
    write(repo, APK, apk_with("assets/a.txt", PHONE_IP.encode()))
    code, text, out = build(repo)
    assert code != 0
    for problem in (
        "README.md:2:privateIPaddress",
        "tracker_stage1/capture.py:1:userfolderpath",
        "tracker_stage2/rig.py:1:userfolderpath",
        "gestures_config.json:1:privateIPaddress",
        "android/twincam/src/release.jks:forbiddenfile",
        "android/twincam/res/raw/k.txt:1:privatekey",
        "TwinCam.apk!assets/a.txt:1:privateIPaddress",
    ):
        assert problem in text
    assert list(out.iterdir()) == []  # the good zip of the previous build is gone as well


def test_harmless_addresses_and_paths_pass(repo: Path) -> None:
    write(repo, "README.md", "127.0.0.1 192.0.2.5 0.0.0.0 onnxruntime 10.0.26300.1 1.10.0.2.3 C:\\Program Files (x86)\\Steam C:\\Users\\<you>\n")
    commit(repo)
    code, text, _ = build(repo)
    assert code == 0, text
