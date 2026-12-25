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
- **Джитер `cam_b` (`29–33 мс`):** перевірити після фіксу ROI, чи достатньо поточної якості по Wi-Fi, чи варто протестувати світло/кадрування або переведення `cam_b` на USB (`adb forward`).
- **Обгортка `launch_vrchat_fbt.ps1`:** за потреби додати параметри `-Cam0`, `-Cam1`, `-CamADelayMs`, щоб не запускати `run_stage2_fbt.py` вручну.
- **Продуктове рішення (для сторонніх ПК):** standalone-пакування та легкі моделі (`rtmpose-s/t`) після впровадження DirectML (`v0.1.2`) і профілювання (`v0.1.3`).
