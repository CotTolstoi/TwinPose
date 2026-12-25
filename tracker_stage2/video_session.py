"""Synchronized dual-camera video recording and deterministic offline playback."""

from __future__ import annotations

import csv
import json
import queue
import shutil
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from tracker_stage1.capture import SyncedPair, TimestampedFrame

SESSION_FORMAT_VERSION = 1
TIMESTAMPS_HEADER = ("pair_idx", "frame_id_a", "frame_id_b", "ts_a", "ts_b", "sync_err_ms")
CALIBRATION_FILENAME = "calibration.toml"
ALIGNMENT_FILENAME = "tpose_alignment.json"
META_FILENAME = "meta.json"
TIMESTAMPS_FILENAME = "timestamps.csv"

_CORE_META_KEYS = frozenset(
    {
        "format_version",
        "codec",
        "cam_a_file",
        "cam_b_file",
        "width_a",
        "height_a",
        "width_b",
        "height_b",
        "fps",
        "frames_written",
        "frames_dropped",
        "created_at",
    }
)


def _copy_if_exists(src: str | Path | None, dst: Path) -> bool:
    """Copy a file into dst if it exists and is not already the same path."""
    if src is None:
        return False
    src_path = Path(src)
    if not src_path.is_file():
        return False
    if src_path.resolve() == dst.resolve():
        return True
    shutil.copy2(src_path, dst)
    return True


def _open_pair_writers(
    output_dir: Path,
    fps: float,
    size_a: tuple[int, int],
    size_b: tuple[int, int],
) -> tuple[cv2.VideoWriter, cv2.VideoWriter, str, str, str]:
    """Open dual cv2.VideoWriter instances using mp4v with automatic MJPG fallback.

    AVI rather than MP4: an MP4 is unreadable until it is closed, an AVI keeps what was written before a crash.
    """
    candidates = (
        ("mp4v", "cam_a.avi", "cam_b.avi"),
        ("MJPG", "cam_a.avi", "cam_b.avi"),
    )
    errors: list[str] = []
    for codec, name_a, name_b in candidates:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        path_a = output_dir / name_a
        path_b = output_dir / name_b
        writer_a = cv2.VideoWriter(str(path_a), fourcc, float(fps), size_a)
        writer_b = cv2.VideoWriter(str(path_b), fourcc, float(fps), size_b)
        if writer_a.isOpened() and writer_b.isOpened():
            return writer_a, writer_b, codec, name_a, name_b

        writer_a.release()
        writer_b.release()
        for partial in (path_a, path_b):
            if partial.is_file():
                try:
                    partial.unlink()
                except OSError:
                    pass
        errors.append(f"{codec} ({name_a}/{name_b})")

    raise RuntimeError(
        f"Failed to open cv2.VideoWriter in {output_dir} with any supported codec: {', '.join(errors)}"
    )


class DualVideoRecorder:
    """Non-blocking background recorder for synchronized dual-camera SyncedPair streams."""

    def __init__(
        self,
        output_dir: str | Path,
        fps: float = 30.0,
        max_queue: int = 120,
        calibration_path: str | Path | None = None,
        alignment_path: str | Path | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        if float(fps) <= 0.0:
            raise ValueError(f"fps must be > 0, got {fps}")
        if int(max_queue) < 1:
            raise ValueError(f"max_queue must be >= 1, got {max_queue}")

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.max_queue = int(max_queue)
        self.meta_path = self.output_dir / META_FILENAME
        self.timestamps_path = self.output_dir / TIMESTAMPS_FILENAME
        self._user_meta: dict[str, Any] = dict(meta) if meta is not None else {}
        self._created_at = datetime.now(timezone.utc).isoformat()

        self._copied_calibration = _copy_if_exists(
            calibration_path, self.output_dir / CALIBRATION_FILENAME
        )
        self._copied_alignment = _copy_if_exists(
            alignment_path, self.output_dir / ALIGNMENT_FILENAME
        )

        self._queue: queue.Queue[
            tuple[int, int, float, float, float, np.ndarray, np.ndarray]
        ] = queue.Queue(maxsize=self.max_queue)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._closed = False

        self._frames_written = 0
        self._frames_dropped = 0
        self._codec: str | None = None
        self._cam_a_file: str | None = None
        self._cam_b_file: str | None = None
        self._width_a = 0
        self._height_a = 0
        self._width_b = 0
        self._height_b = 0
        self._writer_error: str | None = None

        self._thread = threading.Thread(
            target=self._writer_loop,
            name="dual-video-recorder",
            daemon=True,
        )
        self._thread.start()

    @property
    def frames_written(self) -> int:
        with self._lock:
            return self._frames_written

    @property
    def frames_dropped(self) -> int:
        with self._lock:
            return self._frames_dropped

    @property
    def codec(self) -> str | None:
        with self._lock:
            return self._codec

    def update_alignment(self, alignment_path: str | Path) -> None:
        """Replace the session's copy after a T-pose captured while recording, because replay picks that copy up."""
        self._copied_alignment = _copy_if_exists(alignment_path, self.output_dir / ALIGNMENT_FILENAME)

    def record(self, pair: SyncedPair) -> bool:
        """Enqueue a SyncedPair without blocking the tracking loop.

        Returns True if enqueued, False if dropped due to full queue or closed recorder.
        """
        with self._lock:
            if self._closed:
                return False
            if self._queue.full():
                self._frames_dropped += 1
                return False

        frame_a = pair.frame_a
        frame_b = pair.frame_b
        item = (
            int(frame_a.frame_id),
            int(frame_b.frame_id),
            float(frame_a.ts),
            float(frame_b.ts),
            float(pair.sync_err_ms),
            np.asarray(frame_a.image).copy(),
            np.asarray(frame_b.image).copy(),
        )
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            with self._lock:
                self._frames_dropped += 1
            return False

    def _writer_loop(self) -> None:
        writer_a: cv2.VideoWriter | None = None
        writer_b: cv2.VideoWriter | None = None
        pair_idx = 0

        try:
            with self.timestamps_path.open("w", newline="", encoding="utf-8") as csv_file:
                csv_writer = csv.writer(csv_file)
                csv_writer.writerow(TIMESTAMPS_HEADER)

                while True:
                    try:
                        item = self._queue.get(timeout=0.05)
                    except queue.Empty:
                        if self._stop_event.is_set():
                            break
                        continue

                    try:
                        fid_a, fid_b, ts_a, ts_b, sync_err_ms, img_a, img_b = item
                        h_a, w_a = int(img_a.shape[0]), int(img_a.shape[1])
                        h_b, w_b = int(img_b.shape[0]), int(img_b.shape[1])

                        if writer_a is None or writer_b is None:
                            writer_a, writer_b, codec, name_a, name_b = _open_pair_writers(
                                self.output_dir,
                                self.fps,
                                (w_a, h_a),
                                (w_b, h_b),
                            )
                            with self._lock:
                                self._codec = codec
                                self._cam_a_file = name_a
                                self._cam_b_file = name_b
                                self._width_a = w_a
                                self._height_a = h_a
                                self._width_b = w_b
                                self._height_b = h_b
                            self._write_meta()  # a killed process never reaches close()
                        elif (
                            w_a != self._width_a
                            or h_a != self._height_a
                            or w_b != self._width_b
                            or h_b != self._height_b
                        ):
                            with self._lock:
                                self._frames_dropped += 1
                            continue

                        writer_a.write(img_a)
                        writer_b.write(img_b)
                        csv_writer.writerow(
                            [
                                pair_idx,
                                fid_a,
                                fid_b,
                                repr(ts_a),
                                repr(ts_b),
                                repr(sync_err_ms),
                            ]
                        )
                        csv_file.flush()
                        pair_idx += 1
                        with self._lock:
                            self._frames_written += 1
                    finally:
                        self._queue.task_done()
        except Exception as exc:  # pragma: no cover - surfaced in meta.json/stderr
            with self._lock:
                self._writer_error = str(exc)
            print(f"[rec-video] ERROR in writer thread: {exc}", file=sys.stderr)
        finally:
            if writer_a is not None:
                writer_a.release()
            if writer_b is not None:
                writer_b.release()

    def build_meta(self) -> dict[str, Any]:
        """Build the session metadata dictionary written to meta.json."""
        with self._lock:
            core: dict[str, Any] = {
                "format_version": SESSION_FORMAT_VERSION,
                "codec": self._codec,
                "cam_a_file": self._cam_a_file,
                "cam_b_file": self._cam_b_file,
                "width_a": self._width_a,
                "height_a": self._height_a,
                "width_b": self._width_b,
                "height_b": self._height_b,
                "fps": self.fps,
                "frames_written": self._frames_written,
                "frames_dropped": self._frames_dropped,
                "created_at": self._created_at,
            }
            writer_error = self._writer_error

        payload: dict[str, Any] = {}
        for key, value in self._user_meta.items():
            if key not in _CORE_META_KEYS:
                payload[key] = value
        payload.update(core)
        if writer_error is not None:
            payload["error"] = writer_error
        return payload

    def _write_meta(self) -> None:
        temporary = self.meta_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self.build_meta(), indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        temporary.replace(self.meta_path)

    def summary(self) -> dict[str, Any]:
        """Return compact recorder stats for stage2_summary.json and logs."""
        meta = self.build_meta()
        return {
            "output_dir": str(self.output_dir),
            "meta_path": str(self.meta_path),
            "codec": meta["codec"],
            "cam_a_file": meta["cam_a_file"],
            "cam_b_file": meta["cam_b_file"],
            "fps": meta["fps"],
            "frames_written": meta["frames_written"],
            "frames_dropped": meta["frames_dropped"],
            "has_calibration": self._copied_calibration,
            "has_alignment": self._copied_alignment,
            **({"error": meta["error"]} if "error" in meta else {}),
        }

    def close(self) -> dict[str, Any]:
        """Flush queued frames, release video writers, and write meta.json."""
        with self._lock:
            if self._closed:
                return self.summary()
            self._closed = True

        self._stop_event.set()
        self._thread.join(timeout=30.0)
        if self._thread.is_alive():
            print(
                f"[rec-video] WARNING: writer thread did not finish cleanly for {self.output_dir}",
                file=sys.stderr,
            )

        self._write_meta()
        return self.summary()

    def __enter__(self) -> "DualVideoRecorder":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


class DualVideoReader:
    """Deterministic offline reader for DualVideoRecorder session directories."""

    def __init__(self, session_dir: str | Path) -> None:
        self.session_dir = Path(session_dir)
        if not self.session_dir.is_dir():
            raise FileNotFoundError(f"Video session directory not found: {self.session_dir}")

        self.meta_path = self.session_dir / META_FILENAME
        self.timestamps_path = self.session_dir / TIMESTAMPS_FILENAME
        if not self.meta_path.is_file():
            raise FileNotFoundError(f"Session metadata not found: {self.meta_path}")
        if not self.timestamps_path.is_file():
            raise FileNotFoundError(f"Session timestamps CSV not found: {self.timestamps_path}")

        self.meta: dict[str, Any] = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.fps = float(self.meta.get("fps", 30.0))

        self._rows: list[tuple[int, int, int, float, float, float]] = []
        with self.timestamps_path.open("r", newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                try:
                    values = (
                        int(row["pair_idx"]),
                        int(row["frame_id_a"]),
                        int(row["frame_id_b"]),
                        float(row["ts_a"]),
                        float(row["ts_b"]),
                        float(row["sync_err_ms"]),
                    )
                except (TypeError, ValueError):
                    if next(reader, None) is not None:
                        raise
                    break  # power was lost while the last row was written
                self._rows.append(values)

        cam_a_file = self.meta.get("cam_a_file")
        cam_b_file = self.meta.get("cam_b_file")
        self._cap_a: cv2.VideoCapture | None = None
        self._cap_b: cv2.VideoCapture | None = None
        self._pos = 0
        self._closed = False

        if self._rows:
            if not cam_a_file or not cam_b_file:
                raise ValueError(
                    f"Session {self.session_dir} lists {len(self._rows)} frames but lacks video filenames in meta.json."
                )
            path_a = self.session_dir / str(cam_a_file)
            path_b = self.session_dir / str(cam_b_file)
            if not path_a.is_file():
                raise FileNotFoundError(f"Recorded Cam A video not found: {path_a}")
            if not path_b.is_file():
                raise FileNotFoundError(f"Recorded Cam B video not found: {path_b}")

            cap_a = cv2.VideoCapture(str(path_a))
            cap_b = cv2.VideoCapture(str(path_b))
            if not cap_a.isOpened() or not cap_b.isOpened():
                cap_a.release()
                cap_b.release()
                raise RuntimeError(f"Failed to open recorded video files in {self.session_dir}")
            self._cap_a = cap_a
            self._cap_b = cap_b

    @property
    def calibration_path(self) -> Path | None:
        candidate = self.session_dir / CALIBRATION_FILENAME
        return candidate if candidate.is_file() else None

    @property
    def alignment_path(self) -> Path | None:
        candidate = self.session_dir / ALIGNMENT_FILENAME
        return candidate if candidate.is_file() else None

    def __len__(self) -> int:
        return len(self._rows)

    def iter_pairs(self, realtime: bool = False) -> Iterator[SyncedPair]:
        """Yield recorded SyncedPair frames deterministically.

        When realtime=False (default), yields at maximum decoding speed.
        When realtime=True, paces frame emission to original ts_a intervals.
        """
        if self._closed or not self._rows or self._cap_a is None or self._cap_b is None:
            return

        if self._pos != 0:  # reopen: a recording that was cut off has no index to seek with
            self._cap_a.open(str(self.session_dir / str(self.meta["cam_a_file"])))
            self._cap_b.open(str(self.session_dir / str(self.meta["cam_b_file"])))
            self._pos = 0

        anchor_wall = 0.0
        anchor_ts_a = 0.0
        for idx, (_pair_idx, fid_a, fid_b, ts_a, ts_b, sync_err_ms) in enumerate(self._rows):
            ok_a, img_a = self._cap_a.read()
            ok_b, img_b = self._cap_b.read()
            if not ok_a or not ok_b or img_a is None or img_b is None:
                print(
                    f"[replay-video] WARNING: video ended early at pair {idx}/{len(self._rows)} in {self.session_dir}",
                    file=sys.stderr,
                )
                break

            self._pos += 1
            if realtime:
                if idx == 0:
                    anchor_wall = time.perf_counter()
                    anchor_ts_a = ts_a
                else:
                    target_elapsed = ts_a - anchor_ts_a
                    if target_elapsed > 0.0:
                        sleep_s = (anchor_wall + target_elapsed) - time.perf_counter()
                        if sleep_s > 0.0:
                            time.sleep(sleep_s)

            yield SyncedPair(
                frame_a=TimestampedFrame(frame_id=fid_a, ts=ts_a, image=img_a),
                frame_b=TimestampedFrame(frame_id=fid_b, ts=ts_b, image=img_b),
                sync_err_ms=sync_err_ms,
                sync_lookup_ms=0.0,
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._cap_a is not None:
            self._cap_a.release()
            self._cap_a = None
        if self._cap_b is not None:
            self._cap_b.release()
            self._cap_b = None

    def __enter__(self) -> "DualVideoReader":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()
