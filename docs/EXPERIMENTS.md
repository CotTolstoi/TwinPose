# VRchattracker — Experiments & Benchmark Log

Журнал контрольних замірів, калібрувань і A/B-тестів. Додавайте **1 компактний рядок** після кожного контрольного прогону замість того, щоб роздувати `PROJECT_STATE.md`.

## 1. Стереокалібрування та синхронізація камер
| Дата | Тест / Артефакт | Конфігурація | Ключові метрики | Вердикт |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-17 | Стерео 26.08° (`calibration.toml.20261217_191112.bak`) | 2 Android (IP Webcam Wi-Fi), ChArUco 5×3 | `sep=1397.1 мм`, `conv=26.08°`, `RMS=0.3544 px`; Stage 2 outliers `1.95%` | **REPLACED** (слабша стереогеометрія по глибині) |
| 2026-12-17 | Стерео 43.10° (`calibration.toml`) | `opencv_fix_intrinsic`, 20/20 пар, `--cam-a-delay-ms 8.0`, `--min-common-corners 4` | `sep=1337.35 мм`, `conv=43.10°`, `RMS=0.4350 px` (`A=0.289`, `B=0.294`) | **KEEP** (менше викидів: `1.20%`, чистіша 3D-геометрія) |
| 2026-12-17 | Синхронізація (`sync_report_2.json`) | Wi-Fi IP Webcam, `cam_b` `quality` ~50–65%, `manual_sensor=on`, `exposure=18 ms`, `iso=1600` | `cam_a`: 30.04 FPS, jitter `8.91 ms`; `cam_b`: 29.99 FPS, jitter `29.06 ms`; offset `b-a` p50 `+7.25 ms` (mean `+8.76 ms`) | **KEEP** (`--cam-a-delay-ms 8.0`; зниження quality <50% не прибирає джитер) |

## 2. Прогони Stage 2 (Blender / SteamVR / VRChat)
| Дата | Прогін / Що змінено | `eff_3d_hz` | `reproj med/p95` | `cam_a / cam_b ROI%` | `Valid: hip / L-foot / R-foot` | `stalls >100ms` | Вердикт і висновок |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-17 | Baseline 43.10° (`stage2_summary_2.json`, 232 с, `--dry-run`, `redetect=0`, `roi_pad=0.45`, `min_joints=6`) | `25.55 Hz` | `1.75 / 6.83 px` (`1.20%` outliers) | `99.02%` (58) / `75.18%` (1465 YOLOX) | `80.37%` / `48.48%` / `48.35%` | `15` (max `161 ms`) | **BASELINE** — рівна підлога, 360° без плутанини ніг, але виявлено залипання стоп при піднятті рук через ROI |
| *TBD* | Патч ROI (`roi_pose_tracker.py`: контроль ніг `13..16` + `redetect=45`), 60 с Blender | *target ~28–29 Hz* | *target <2.0 px* | *target cam_b >95%* | *target стопи >85–90%* | *TBD* | **NEXT** |
| *TBD* | Живий тест 3pt у SteamVR (Display VR View) без `--dry-run` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | **PLANNED** (`connected=true`, `packets_dropped=0`) |
| *TBD* | 5-хв стрес-тест у VRChat + `nvidia-smi` (RTX 3090) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | **PLANNED** |
