# TwinPose (`VRchattracker`) — Claude Code Guide

## 1. Профіль проєкту
- **Назва / репо:** **TwinPose** (`VRchattracker`), поточна версія **`v0.1.1`** (Пакети 1–3 завершено; наступний крок — 60-секундний тест у Blender).
- **Мета:** оптичний Full-Body Tracking (**3pt / 6pt / 8pt**; дефолт `3pt` — таз + обидві стопи) для **SteamVR / VRChat** та **Blender** з двох синхронізованих камер (Android IP Webcam по Wi-Fi або USB-вебкамери).
- **Стек:**
  - OS / Runtime: Windows, Python 3.12, PySide6 (`twinpose_launcher.py`).
  - ML / GPU: ONNX Runtime NVIDIA CUDA (`onnxruntime-gpu[cuda,cudnn]>=1.32.0`, CUDA 13; опційний fallback `--allow-cpu`), `YOLOX-m` + `RTMPose-m Halpe-26` (`rtmlib`).
  - Геометрія / 3D: OpenCV ChArUco calibration + DLT triangulation, One Euro + кінематична фільтрація.
  - Вивід: SteamVR Named Pipe `\\.\pipe\SlimeVRDriver`, VRChat OSC `127.0.0.1:9000` (макро-жести та `/chatbox/input`), Blender UDP `127.0.0.1:9870`.

## 2. Ключові точки входу та середовище
- `twinpose_launcher.py` — PySide6 UI-лаунчер (`APP_VERSION="0.1.1"`, preflight, запис/реплей відео, запуск трекінгу й Blender).
- `run_stage2_fbt.py` — основний runtime Stage 2 (стерео FBT, `--record-video-dir`, `--replay-video-dir`, `--replay-realtime`).
- `calibrate_stereo.py` / `cam_sync_probe.py` — ChArUco mono/stereo калібрування та замір синхронізації камер.
- `tracker_stage1/` — захоплення камер, завантаження калібрування, ініціалізація CUDA/ONNX (`pose_estimator.py`).
- `tracker_stage2/` — `roi_pose_tracker.py`, `video_session.py`, `sync_engine.py`, `alignment.py`, `filtering.py`, `rig.py`, `steamvr_sender.py`, `osc_sender.py`, `blender_sender.py`, `telemetry_stage2.py`.
- `tools/blender_fbt_viewer.py` — 3D-прев'ю у Blender (Blender не в системному `PATH`; шлях зберігається в локальному `twinpose_config.json`).
- **Середовище:** Windows PowerShell, Python через `py` або `.venv\Scripts\python.exe`. Особисті файли Claude Code (`CLAUDE.local.md`, `.claude/settings.local.json`) ігноруються в `.gitignore`; проєктні (`CLAUDE.md`, `.claude/settings.json`, `.claude/commands/`) зберігаються в Git.

## 3. Карта джерел правди (`docs/`)
Не дублюй деталі з пам'яті — читай відповідний файл перед роботою:
- `docs/PROJECT_STATE.md` — **читати першим**: поточна версія, стенд камер і синхронізації, калібрування, карта модулів, baseline-метрики Stage 2.
- `docs/ARCHITECTURE.md` — потік даних Stage 2, системи координат (OpenCV / Unity / OpenVR / Blender), індекси Halpe-26, ролі трекерів і контракти pipe/OSC/UDP/`video_session`.
- `docs/DECISIONS.md` — ухвалені архітектурні рішення та список відхилених підходів.
- `docs/BACKLOG.md` — roadmap версій, закриті пакети, пріоритетні наступні кроки й відкриті питання.
- `docs/EXPERIMENTS.md` — компактний журнал калібрувань, sync-замірів і прогонів Stage 2.
- `docs/ANTIGRAVITY_RULES.md` — спільні правила підтримки `docs/` і сумісність з Antigravity (не видаляти).

## 4. Команди перевірки та запуску
- **Перевірка синтаксису:**
  ```powershell
  py -m py_compile <змінені_файли.py>
  ```
- **Юніт-тести:**
  ```powershell
  py -m pytest tests/test_twinpose_launcher.py test_stage1_tracker.py test_stage2_fbt.py -v
  ```
- **Встановлення середовища (CUDA + smoke-check):**
  ```powershell
  .\install.ps1
  ```
- **Запуск UI-лаунчера:** `py twinpose_launcher.py`
- **Slash-команда верифікації та docs:** `/verify-and-docs`

## 5. Жорсткі правила роботи
1. **Спочатку read-only аудит і короткий план:** прочитай цільові файли, коротко підтвердь план змін, і лише потім редагуй код. Не змінюй файли поза межами задачі.
2. **Заборонені Git-операції:** ніколи не виконуй `git push`, `git tag`, `git add -A`, `git reset --hard`.
3. **Захист локального стану стенду:** ніколи не комітити, не редагувати й не перезаписувати локальні файли `calibration.toml`, `tpose_alignment.json`, `intrinsics.json`, `twinpose_config.json`, `recordings/` (а також `capamo0_2/`, `*.bak`).
4. **Не пропонувати відхилені підходи** (деталі в `docs/DECISIONS.md`):
   - перехід на **CapAMo 0.2** або встановлення `driver_capamo.dll` / `\\.\pipe\CapAMo`;
   - встановлення CPU-пакета `onnxruntime` поруч із `onnxruntime-gpu` (або замість нього у `v0.1.1`);
   - важкі 3D-моделі типу **`RTMW3D-X`** поруч із VRChat;
   - зниження MJPEG `quality` нижче 50%, старі дефолти стереокалібрування (`--cam-a-delay-ms 79.0`, `--min-common-corners 6`), жорсткий антропометричний фільтр `--user-height-m`.
5. **Обов'язкова верифікація:** після будь-яких правок коду запускай `py_compile` на змінених `.py` файлах і `pytest`, повертай фактичний результат.

## 6. Definition of Done — матриця оновлення `docs/`
Задача **не завершена**, доки відповідні файли в `docs/` не оновлено фактичними, перевіреними змінами (без води й вигадок). У підсумковому звіті окремим рядком вказуй, які файли `docs/` оновлено (або чому оновлення не знадобилось).

| Що змінилося | Файл `docs/` для оновлення |
| :--- | :--- |
| Нові файли/модулі, CLI-прапори, калібрування, параметри камер, поточний статус | `docs/PROJECT_STATE.md` |
| Пайплайн Stage 2, системи координат, індекси Halpe-26, ролі трекерів, pipe/OSC/UDP/відео-контракти | `docs/ARCHITECTURE.md` |
| Архітектурне рішення, жорстке обмеження, відхилений підхід або аудит чужого репо | `docs/DECISIONS.md` |
| Новий баг, ідея, завершена задача або зміна пріоритетів / roadmap | `docs/BACKLOG.md` |
| Контрольний прогін Stage 2, перекалібрування, A/B-тест, стрес-тест у VRChat | `docs/EXPERIMENTS.md` (+ `PROJECT_STATE.md`, якщо `KEEP`) |
| Правила роботи агентів або структура `docs/` | `docs/ANTIGRAVITY_RULES.md` (+ `CLAUDE.md` за потреби) |

## 7. Поточний Roadmap версій
- **`v0.1.1` (поточний):** NVIDIA CUDA + preflight (Пакет 1), захист нижньої частини тіла `13..16` + `redetect_interval=45` у ROI-трекері (Пакет 2), запис і детермінований реплей двокамерного відео (Пакет 3) → **наступне:** 60-секундний тест у Blender (`--dry-run`), живий запуск `3pt` у SteamVR, 5-хв стрес-тест у VRChat.
- **`v0.1.2`:** підтримка AMD/Intel **DirectML** (`onnxruntime-directml`), скрипт пакування релізу **`build_release.ps1`**, попередження про високу помилку репроєкції (`reproj > 10 px`) на старті.
- **`v0.1.3`:** оптимізація під слабкі ПК на записаних сесіях рухів (профілювання RTX 3090 @ 30% TDP CUDA та Ryzen 3 2200G DirectML).
- **Ліцензійна примітка (на майбутнє):** для потенційного комерційного релізу ваги `RTMPose (body7-halpe26)` потребують заміни, а торгову марку `VRChat` не використовувати в назві.
