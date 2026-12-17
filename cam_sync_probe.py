from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from tracker_stage1.calibration import is_stream_url, parse_camera_source
from tracker_stage1.capture import LatestFrameCapture, TimestampedFrame


BACKENDS = {
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "any": cv2.CAP_ANY,
}


class CameraReader:
    """Reads frames continuously in a dedicated thread to avoid sequential capture skew."""

    def __init__(
        self,
        source: int | str,
        width: int,
        height: int,
        fps: int,
        backend: int,
        label: str,
        startup_timeout_s: float = 5.0,
    ) -> None:
        self.source: int | str = parse_camera_source(source)
        self.is_url: bool = is_stream_url(self.source)
        self.index: int | None = self.source if isinstance(self.source, int) else None
        self.label = label

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest_frame: np.ndarray | None = None
        self._latest_ts: float = 0.0
        self._luma_samples: deque[tuple[float, float]] = deque(maxlen=4000)
        self._frame_timestamps: deque[float] = deque(maxlen=4000)
        self._read_failures = 0
        self.cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._url_capture: LatestFrameCapture | None = None

        if self.is_url:
            self._url_capture = LatestFrameCapture(
                source=self.source,
                width=None,
                height=None,
                target_fps=fps,
                label=label,
                startup_timeout_s=startup_timeout_s,
                on_frame=self._on_url_frame,
            )
            self.actual_width = self._url_capture.actual_width
            self.actual_height = self._url_capture.actual_height
            self.reported_fps = self._url_capture.reported_fps
        else:
            assert self.index is not None
            self.cap = cv2.VideoCapture(self.index, backend)
            if not self.cap.isOpened():
                raise RuntimeError(f"Не вдалося відкрити камеру {label} (index={self.index})")

            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if width > 0 and height > 0:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps > 0:
                self.cap.set(cv2.CAP_PROP_FPS, fps)

            self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.reported_fps = float(self.cap.get(cv2.CAP_PROP_FPS))

            self._thread = threading.Thread(
                target=self._loop,
                name=f"cam-{label}-{self.index}",
                daemon=True,
            )
            self._thread.start()

    def _record_frame(self, frame: np.ndarray, ts: float) -> None:
        h, w = frame.shape[:2]
        y1, y2 = int(h * 0.30), int(h * 0.70)
        x1, x2 = int(w * 0.30), int(w * 0.70)
        roi = frame[y1:y2, x1:x2]
        luma = float(roi.mean())

        with self._lock:
            self.actual_width = w
            self.actual_height = h
            self._latest_frame = frame
            self._latest_ts = ts
            self._luma_samples.append((ts, luma))
            self._frame_timestamps.append(ts)

    def _on_url_frame(self, item: TimestampedFrame) -> None:
        self._record_frame(item.image, item.ts)

    def _loop(self) -> None:
        assert self.cap is not None
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            ts = time.perf_counter()
            if not ok or frame is None:
                self._read_failures += 1
                time.sleep(0.002)
                continue
            self._record_frame(frame, ts)

    def get_latest(self) -> tuple[np.ndarray | None, float]:
        with self._lock:
            if self._latest_frame is None:
                return None, 0.0
            return self._latest_frame.copy(), self._latest_ts

    def get_luma_window(self, t_start: float, t_end: float) -> list[tuple[float, float]]:
        with self._lock:
            return [(t, l) for (t, l) in self._luma_samples if t_start <= t <= t_end]

    def get_fps_stats(self, window_sec: float = 15.0) -> dict:
        now = time.perf_counter()
        with self._lock:
            ts_list = [t for t in self._frame_timestamps if t >= now - window_sec]

        read_failures = (
            self._url_capture.read_failures
            if self._url_capture is not None
            else self._read_failures
        )
        if len(ts_list) < 2:
            return {
                "frames": len(ts_list),
                "effective_fps": 0.0,
                "read_failures": read_failures,
            }

        deltas_ms = [(ts_list[i] - ts_list[i - 1]) * 1000.0 for i in range(1, len(ts_list))]
        span = ts_list[-1] - ts_list[0]
        return {
            "frames": len(ts_list),
            "effective_fps": round((len(ts_list) - 1) / span, 2) if span > 0 else 0.0,
            "delta_ms": summarize_series(deltas_ms),
            "stalls_gt_100ms": sum(1 for d in deltas_ms if d > 100.0),
            "read_failures": read_failures,
        }

    def close(self) -> None:
        if self._url_capture is not None:
            self._url_capture.close()
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self.cap is not None:
            self.cap.release()


def summarize_series(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 2),
        "p05": round(float(np.percentile(arr, 5)), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "mean": round(float(np.mean(arr)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": round(float(np.max(arr)), 2),
        "std": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 2),
        "spread_p95_p05": round(float(np.percentile(arr, 95) - np.percentile(arr, 5)), 2),
    }


def list_cameras(max_index: int, backend_name: str) -> None:
    backend = BACKENDS[backend_name]
    print(f"Пошук камер (indices 0..{max_index}, backend={backend_name}):")
    found = 0
    for idx in range(max_index + 1):
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = cap.read()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if ok and frame is not None:
            found += 1
            print(f"  index={idx} -> OK ({w}x{h}, reported_fps={fps:.1f})")
    if found == 0:
        print("  Камер не знайдено. Спробуйте --backend msmf або перевірте підключення.")


def render_stopwatch(width: int, height: int, t0: float, tick: int) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    elapsed_ms = int((time.perf_counter() - t0) * 1000.0)
    sec = elapsed_ms // 1000
    ms = elapsed_ms % 1000
    text = f"{sec:03d}.{ms:03d}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = min(width / 460.0, height / 220.0)
    thickness = max(3, int(scale * 4))
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    org = ((width - tw) // 2, (height + th) // 2 - 20)
    cv2.putText(img, text, org, font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    bar_x = int(((elapsed_ms % 1000) / 1000.0) * (width - 40)) + 20
    cv2.rectangle(img, (bar_x - 10, height - 70), (bar_x + 10, height - 25), (255, 255, 255), -1)
    cv2.putText(
        img,
        f"tick={tick} | [F] Flash test  [S] Save pair  [Q/ESC] Quit",
        (20, 32),
        font,
        0.65,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )
    return img


def annotate_preview(frame: np.ndarray | None, label: str, ts: float, target_h: int = 360) -> np.ndarray:
    if frame is None:
        blank = np.zeros((target_h, int(target_h * 4 / 3), 3), dtype=np.uint8)
        cv2.putText(blank, f"{label}: NO FRAME", (20, target_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return blank

    h, w = frame.shape[:2]
    scale = target_h / float(h)
    resized = cv2.resize(frame, (int(w * scale), target_h), interpolation=cv2.INTER_AREA)

    rh, rw = resized.shape[:2]
    y1, y2 = int(rh * 0.30), int(rh * 0.70)
    x1, x2 = int(rw * 0.30), int(rw * 0.70)
    cv2.rectangle(resized, (x1, y1), (x2, y2), (0, 255, 0), 2)

    age_ms = (time.perf_counter() - ts) * 1000.0 if ts > 0 else -1.0
    cv2.putText(
        resized,
        f"{label} ({w}x{h}) age={age_ms:.1f}ms",
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return resized


def pump_wait(duration_sec: float) -> bool:
    """Returns False if user requested abort via Q or ESC."""
    end = time.perf_counter() + duration_sec
    while time.perf_counter() < end:
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            return False
    return True


def detect_flash_edge_ms(cam: CameraReader, t_flip: float) -> float | None:
    """Return display-to-OpenCV latency in ms for a black->white transition at t_flip."""
    pre = [l for _, l in cam.get_luma_window(t_flip - 0.18, t_flip)]
    post = cam.get_luma_window(t_flip + 0.001, t_flip + 0.44)
    if len(pre) < 2 or len(post) < 2:
        return None
    pre_dark = statistics.median(pre)
    post_bright = max(l for _, l in post)
    if post_bright - pre_dark < 12.0:
        return None
    thr = pre_dark + 0.45 * (post_bright - pre_dark)
    for ts, luma in post:
        if luma >= thr:
            return (ts - t_flip) * 1000.0
    return None


def run_flash_test(
    cam_a: CameraReader,
    cam_b: CameraReader,
    win_name: str,
    width: int,
    height: int,
    flashes: int,
    out_dir: Path,
) -> dict | None:
    black = np.zeros((height, width, 3), dtype=np.uint8)
    white = np.full((height, width, 3), 255, dtype=np.uint8)

    print(f"\n[Flash Test] Калібрування рівнів чорного/білого (не рухайте камери)...")
    cv2.imshow(win_name, black)
    cv2.waitKey(1)
    if not pump_wait(0.7):
        return None
    t_now = time.perf_counter()
    dark_a_vals = [l for _, l in cam_a.get_luma_window(t_now - 0.35, t_now)]
    dark_b_vals = [l for _, l in cam_b.get_luma_window(t_now - 0.35, t_now)]

    cv2.imshow(win_name, white)
    cv2.waitKey(1)
    if not pump_wait(0.7):
        return None
    t_now = time.perf_counter()
    bright_a_vals = [l for _, l in cam_a.get_luma_window(t_now - 0.35, t_now)]
    bright_b_vals = [l for _, l in cam_b.get_luma_window(t_now - 0.35, t_now)]

    if not dark_a_vals or not dark_b_vals or not bright_a_vals or not bright_b_vals:
        print("[Flash Test] ПОМИЛКА: недостатньо кадрів з однієї з камер.")
        return None

    contrast_a = statistics.median(bright_a_vals) - statistics.median(dark_a_vals)
    contrast_b = statistics.median(bright_b_vals) - statistics.median(dark_b_vals)
    print(f"  Контраст у зеленій зоні ROI: Cam A = {contrast_a:.1f}, Cam B = {contrast_b:.1f}")
    if contrast_a < 15.0 or contrast_b < 15.0:
        print("  ПОМИЛКА: замалий контраст (< 15). Наведіть зелені рамки обох камер прямо на вікно 'Sync Target'.")
        return None

    lat_a_list: list[float] = []
    lat_b_list: list[float] = []
    diff_list: list[float] = []
    cycles: list[dict] = []
    missed = 0

    print(f"[Flash Test] Запуск {flashes} спалахів (~{flashes} с)...")
    for i in range(1, flashes + 1):
        cv2.imshow(win_name, black)
        cv2.waitKey(1)
        if not pump_wait(random.uniform(0.45, 0.65)):
            print("[Flash Test] Перервано користувачем.")
            return None

        cv2.imshow(win_name, white)
        cv2.waitKey(1)
        t_flip = time.perf_counter()

        if not pump_wait(0.45):
            print("[Flash Test] Перервано користувачем.")
            return None

        la = detect_flash_edge_ms(cam_a, t_flip)
        lb = detect_flash_edge_ms(cam_b, t_flip)
        if la is None or lb is None:
            missed += 1
            print(f"  [{i:02d}/{flashes}] пропущено (слабкий перепад або затримка > 440 ms)")
            continue

        diff = lb - la
        lat_a_list.append(la)
        lat_b_list.append(lb)
        diff_list.append(diff)
        cycles.append({"cycle": i, "cam_a_ms": round(la, 2), "cam_b_ms": round(lb, 2), "b_minus_a_ms": round(diff, 2)})
        print(f"  [{i:02d}/{flashes}] Cam A: {la:6.1f} ms | Cam B: {lb:6.1f} ms | B - A: {diff:+6.1f} ms")

    if not diff_list:
        print("[Flash Test] ПОМИЛКА: жодного валідного циклу не зафіксовано.")
        return None

    report = {
        "cam_a": {
            "source": cam_a.source,
            "index": cam_a.index,
            "is_url": cam_a.is_url,
            "resolution": [cam_a.actual_width, cam_a.actual_height],
            "reported_fps": cam_a.reported_fps,
            "capture_stats": cam_a.get_fps_stats(window_sec=max(10.0, flashes * 1.1)),
            "display_to_opencv_latency_ms": summarize_series(lat_a_list),
        },
        "cam_b": {
            "source": cam_b.source,
            "index": cam_b.index,
            "is_url": cam_b.is_url,
            "resolution": [cam_b.actual_width, cam_b.actual_height],
            "reported_fps": cam_b.reported_fps,
            "capture_stats": cam_b.get_fps_stats(window_sec=max(10.0, flashes * 1.1)),
            "display_to_opencv_latency_ms": summarize_series(lat_b_list),
        },
        "relative_offset_b_minus_a_ms": summarize_series(diff_list),
        "valid_cycles": len(diff_list),
        "missed_cycles": missed,
        "cycles": cycles,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "sync_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    rel = report["relative_offset_b_minus_a_ms"]
    a_lat = report["cam_a"]["display_to_opencv_latency_ms"]
    b_lat = report["cam_b"]["display_to_opencv_latency_ms"]
    print("\n=== ПІДСУМОК СИНХРОННОСТІ КАМЕР ===")
    print(f"Валідних спалахів : {len(diff_list)} / {flashes} (пропущено: {missed})")
    print(f"Cam A ({cam_a.source}) : FPS={report['cam_a']['capture_stats']['effective_fps']} | lat p50={a_lat['p50']} ms (std={a_lat['std']} ms)")
    print(f"Cam B ({cam_b.source}) : FPS={report['cam_b']['capture_stats']['effective_fps']} | lat p50={b_lat['p50']} ms (std={b_lat['std']} ms)")
    print(f"Зсув (Cam B - A)  : p50={rel['p50']:+} ms | mean={rel['mean']:+} ms | std={rel['std']} ms | p95-p05={rel['spread_p95_p05']} ms | range=[{rel['min']}, {rel['max']}] ms")
    print(f"Звіт збережено    : {report_path.resolve()}")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Вимірювання затримки та розсинхрону між двома камерами через OpenCV (індекси або HTTP/RTSP URL).")
    p.add_argument("--list", action="store_true", help="Показати доступні індекси камер і вийти.")
    p.add_argument("--max-index", type=int, default=7, help="Максимальний індекс для --list (default: 7).")
    p.add_argument("--cam-a", "--cam0", dest="cam_a", type=parse_camera_source, default=0, help="Джерело камери A: індекс OpenCV (0, 1) або URL потоку (http://..., rtsp://...) (default: 0).")
    p.add_argument("--cam-b", "--cam1", dest="cam_b", type=parse_camera_source, default=1, help="Джерело камери B: індекс OpenCV (0, 1) або URL потоку (http://..., rtsp://...) (default: 1).")
    p.add_argument("--width", type=int, default=640, help="Бажана ширина кадру для індексних камер (для URL ігнорується, default: 640).")
    p.add_argument("--height", type=int, default=480, help="Бажана висота кадру для індексних камер (для URL ігнорується, default: 480).")
    p.add_argument("--fps", type=int, default=30, help="Бажаний FPS для індексних камер (для URL ігнорується, default: 30).")
    p.add_argument("--backend", choices=list(BACKENDS.keys()), default="dshow", help="OpenCV backend для індексних камер; URL завжди використовують FFmpeg (default: dshow).")
    p.add_argument("--flashes", type=int, default=25, help="Кількість спалахів у тесті [F] (default: 25).")
    p.add_argument("--fullscreen", action="store_true", help="Відкрити Sync Target на весь екран.")
    p.add_argument("--out-dir", type=Path, default=Path("./cam_sync_out"), help="Папка для звіту й скріншотів.")
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.list:
        list_cameras(args.max_index, args.backend)
        return

    if args.cam_a == args.cam_b:
        raise SystemExit("Помилка: --cam-a і --cam-b мають бути різними джерелами.")

    backend = BACKENDS[args.backend]
    cam_a = CameraReader(args.cam_a, args.width, args.height, args.fps, backend, "CamA")
    cam_b = CameraReader(args.cam_b, args.width, args.height, args.fps, backend, "CamB")

    target_win = "Sync Target"
    preview_win = "Cameras Preview (Align green ROI boxes to Sync Target)"
    target_w, target_h = 1000, 600

    cv2.namedWindow(target_win, cv2.WINDOW_NORMAL)
    if args.fullscreen:
        cv2.setWindowProperty(target_win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        cv2.resizeWindow(target_win, target_w, target_h)
    cv2.namedWindow(preview_win, cv2.WINDOW_NORMAL)

    t0 = time.perf_counter()
    tick = 0
    saved_pairs = 0

    print("Керування у вікнах OpenCV:")
    print("  1. Наведіть обидві камери так, щоб зелені рамки (ROI) у 'Cameras Preview' дивились на 'Sync Target'.")
    print("  2. Натисніть [F] для автоматичного тесту спалахами (25 циклів).")
    print("  3. Натисніть [S] для збереження парного кадру секундоміра (візуальна перевірка).")
    print("  4. Натисніть [Q] або [ESC] для виходу.")

    try:
        while True:
            tick += 1
            cv2.imshow(target_win, render_stopwatch(target_w, target_h, t0, tick))

            fa, ta = cam_a.get_latest()
            fb, tb = cam_b.get_latest()
            pa = annotate_preview(fa, f"CamA[{args.cam_a}]", ta)
            pb = annotate_preview(fb, f"CamB[{args.cam_b}]", tb)
            composite = np.hstack([pa, pb])
            cv2.imshow(preview_win, composite)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("s"), ord("S")):
                args.out_dir.mkdir(parents=True, exist_ok=True)
                saved_pairs += 1
                host_diff_ms = (tb - ta) * 1000.0
                cv2.putText(
                    composite,
                    f"Host capture diff (B - A): {host_diff_ms:+.1f} ms",
                    (10, composite.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                out_path = args.out_dir / f"pair_{saved_pairs:03d}.png"
                cv2.imwrite(str(out_path), composite)
                print(f"[Snapshot] Збережено {out_path} (різниця часу захоплення B - A = {host_diff_ms:+.1f} ms)")
            elif key in (ord("f"), ord("F")):
                run_flash_test(cam_a, cam_b, target_win, target_w, target_h, args.flashes, args.out_dir)
    finally:
        cam_a.close()
        cam_b.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()