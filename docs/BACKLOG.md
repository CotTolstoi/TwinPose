# TwinPose (VRchattracker) — Backlog & Roadmap

## Дорожня карта релізів
- **`v0.1.1` (поточний — NVIDIA CUDA + стабільність + фікс ROI):**
  - *Пакет 1 (завершено 2026-12-20):* `onnxruntime-gpu[cuda,cudnn]>=1.32.0`, `install.ps1` зі smoke-check, `PATH` для `nvidia/**/bin`, зрозумілі помилки SSL/URLError для `huggingface.co` і CPU fallback, preflight та чекбокс `Allow CPU (slow fallback)` у `twinpose_launcher.py` (`0.1.1`), видалено дублікат `READ64ME.md`.
  - *Пакет 2 (завершено 2026-12-20):* реалізовано захист нижньої частини тіла (`13..16`), перевірку стискання висоти bbox, cooldown (`15` кадрів) і дефолт `redetect_interval = 45` у `tracker_stage2/roi_pose_tracker.py`, `run_stage2_fbt.py`, `twinpose_launcher.py` (+ юніт-тести `test_14`..`test_17` і тест у `tests/test_twinpose_launcher.py`). Наступний крок — контрольний 60-секундний тест у Blender.
  - *Пакет 3 (завершено 2026-12-24):* реалізовано запис синхронізованого двокамерного відео та детерміноване офлайн-відтворення (`tracker_stage2/video_session.py`, прапори `--record-video-dir` / `--replay-video-dir` / `--replay-realtime` у `run_stage2_fbt.py`, метадані `video_recording` / `video_replay` у `tracker_stage2/telemetry_stage2.py`, `Record Video Session` і `Replay Session Dir` + preflight у `twinpose_launcher.py`, `recordings/` у `.gitignore`, юніт-тести `test_18`..`test_20` і 3 тести лаунчера).
- **`v0.1.2`:** підтримка AMD/Intel **DirectML** (`onnxruntime-directml`), скрипт пакування релізу `build_release.ps1` та попередження про високий `reproj > 10 px` на старті.
- **`v0.1.3`:** оптимізація за записом рухів під слабкі ПК (профілювання RTX 3090 @ 30% TDP під CUDA та Ryzen 3 2200G під DirectML).

## Пріоритетні наступні кроки (`v0.1.1` верифікація й тестування)
1. **[DONE 2026-12-20] Виправити залипання ніг у `tracker_stage2/roi_pose_tracker.py` (Пакет 2):**
   - Додано `LOWER_BODY_JOINT_INDICES = (13, 14, 15, 16)`, `lower_missing_frames = 3`, `height_shrink_ratio = 0.60`, `lower_redetect_cooldown = 15`, утримання нижнього краю `next_bbox[3]` під час короткого мерехтіння, лічильник `forced_lower_redetects` у `get_stats()` та скидання per-camera стану в `reset_camera()`.
   - Дефолт `redetect_interval` оновлено з `0` на `45` у `RoiPoseTracker`, `run_stage2_fbt.py` і `twinpose_launcher.py` (явне `0` підтримується).
   - Покрито юніт-тестами (`40 passed in 8.61s`).
2. **[DONE 2026-12-24] Запис двокамерного відео та офлайн-відтворення (Пакет 3):**
   - Додано `tracker_stage2/video_session.py` (`DualVideoRecorder` з `mp4v`→`MJPG` fallback, bounded non-blocking `queue.Queue`, `timestamps.csv`, `meta.json`, автокопіюванням `calibration.toml`/`tpose_alignment.json`; `DualVideoReader` з `iter_pairs(realtime=False)`).
   - Інтегровано `--record-video-dir`, `--replay-video-dir`, `--replay-realtime` у `run_stage2_fbt.py`, опційні поля `video_recording`/`video_replay` у `tracker_stage2/telemetry_stage2.py`, `Record Video Session` і `Replay Session Dir` + preflight у `twinpose_launcher.py`, та `recordings/` у `.gitignore`.
   - Покрито юніт-тестами (`46 passed in 31.41s`; швидкий ізольований прогін 21 нового/лаунчерного тесту: `exit code 0`).
3. **Контрольний 60-секундний тест у Blender (`--dry-run`) — НАСТУПНИЙ КРОК:**
   - Цільові орієнтири: валідність стоп (`tracker 2`, `tracker 3`) `> 85–90%`, `cam_b` ROI hit rate `> 95%`, `effective_3d_hz ~28–29 Hz`.
4. **Перший живий запуск 3 трекерів у SteamVR (Display VR View) без `--dry-run`:**
   - Перевірити `"connected": true`, `"packets_dropped": 0` та відповідність осей.
5. **5-хвилинний стрес-тест у реальному VRChat:**
   - Моніторинг `nvidia-smi` + `stage2_summary.json`, щоб перевірити запас RTX 3090 при паралельній роботі `yolox_m + rtmpose-m` (~18–22 мс/кадр) разом із VRChat.

## Відкриті питання та ідеї на потім
- **Mono-калібрування приймає нефізичні intrinsics (2026-12-25):** збережено `fx=615` (`111f`) і `fx=2036` (`0002`) при попередніх `985`/`907`; стерео після цього відкинуло 10/20 пар і дало `separation=3192 мм`. Ідея: відмовляти або вимагати підтвердження, якщо `fx` різко відрізняється від попереднього, та вимагати різноманіття нахилів і відстаней дошки.
- **Причина втрат `cam_b` 2026-12-17 не встановлена:** 1465 викликів YOLOX при `redetect=0` означають, що рамки людини не було зовсім; на записі 2026-12-25 не відтворюється ні зі старим, ні з новим ROI.
- **[DONE 2026-12-25] Мікрострибки від `redetect_interval=45`, дефолт повернуто на `0`:** кожні 45 кадрів рамка YOLOX замінює ROI і зсуває суглоби ніг у медіані на `17.5 мм`. На жодному з записів `45` не дало виграшу проти `0`. Захист ніг `13..16` лишається.
- **TwinCam, наступні кроки (2026-12-25):** встановити на `cam_a`, перевірити FOV проти IP Webcam (моно), стерео + T-поза, живий запис обох камер; порівняти затримку з IP Webcam спалахами. Якість H.264 і бітрейт на освітленій сцені ще не перевірено (телефон лежав у темряві).
- **Межа затримки `cam_b`:** `~57 ms` конвеєр камери (зчитування сенсора `31 ms`) + `~14 ms` кодування. Режим `120 FPS` прошивка відхиляє.
- **`--predict-ms` (30–50):** зменшує видиме відставання на швидких рухах приблизно на третину, у спокої не діє; можливе перельотання при зупинці, потрібна оцінка на око перед увімкненням за замовчуванням.
- **[DONE 2026-12-25] Запізнення різких рухів ніг:** `beta≈0.1` у `balanced` майже не відкривав One Euro під час удару (лаг `~70 ms`). Підібрано нові параметри на двох живих записах і синтетиці, додано `test_21`.
- **Залишкова похибка найрізкіших ударів (2026-12-25):** p90 `9–13 см` на живих записах при `>1.5 м/с`; ймовірні причини: розмиття та `30 FPS`. Програмна інтерполяція `cam_b` за `sync_err` майже не допомогла (reproj `3.40 → 3.38 px`).
- **Стрибки стопи після втрати (2026-12-25, `test_hard`):** `24` кроки `>7 м/с`, здебільшого стопа наздоганяє правильне місце після закриття. Перевірено й відхилено: `beta` за впевненістю моделі та ліміт швидкості `6–10 м/с` (майже без ефекту).
- **[DONE 2026-12-25] Запізнення повороту в `balanced`:** `quat` `1.8/0.08/1.0` → `1.5/1.5/3.0`, додано `test_22`.
- **Пресети `snappy` / `smooth`:** `beta` там лишився малим. Після зміни `balanced` швидший за `snappy` на різких рухах, назви пресетів варто переглянути.
- **Джитер `cam_b` (`29–33 мс`):** перевірити після фіксу ROI, чи достатньо поточної якості по Wi-Fi, чи варто протестувати світло/кадрування або переведення `cam_b` на USB (`adb forward`).
- **Обгортка `launch_vrchat_fbt.ps1`:** за потреби додати параметри `-Cam0`, `-Cam1`, `-CamADelayMs`, щоб не запускати `run_stage2_fbt.py` вручну.
- **Продуктове рішення (для сторонніх ПК):** standalone-пакування та легкі моделі (`rtmpose-s/t`) після впровадження DirectML (`v0.1.2`) і профілювання (`v0.1.3`).
