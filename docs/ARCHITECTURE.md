# VRchattracker — Architecture & Data Contracts

Документ звірено з кодом `tracker_stage2/` (`math_unity.py`, `rig.py`, `sync_engine.py`, `video_session.py`, `steamvr_sender.py`, `osc_sender.py`, `blender_sender.py`). Оновлюється при зміні пайплайна, систем координат або протоколів.

## 1. Потік даних (Stage 2 Pipeline)
1. **Захоплення (`tracker_stage1/capture.py`) або офлайн відео-реплей (`tracker_stage2/video_session.py`):** два асинхронні потоки IP Webcam (`cam_a`, `cam_b`, `1280×720`) із локальними timestamp-ами; альтернативно (`--replay-video-dir`) `DualVideoReader` детерміновано віддає `SyncedPair` зі збереженими `ts_a`, `ts_b`, `sync_err_ms` (за замовчуванням max-speed, `--replay-realtime` — оригінальний темп `dt`) і автопідхоплює `calibration.toml` / `tpose_alignment.json` із папки сесії, якщо прапори не задано явно. У режимі `--replay-video-dir` для фільтрації, hold, жестів і телеметрії використовується `frame_ts = pair.frame_a.ts`.
2. **Синхронізація (`tracker_stage2/sync_engine.py` — `FreshASyncBuffer`):** кожен свіжий кадр `cam_a` видається не більше одного разу (`_last_emitted_a_id`) і спарюється з найближчим `cam_b` біля `target_b_ts = cam_a.ts + delay_s` у межах `max_sync_err_ms` (зараз `delay_ms=8.0`, `max_sync_err_ms=40.0`). З двома джерелами `twincam://` (`exact_timestamps=True`) пара видається, щойно останній кадр `cam_b` ближче за пів його інтервалу, а з черги береться найновіший готовий кадр `cam_a`; старіші пропускаються (`dropped_stale_a`), тому в записі можливі невеликі пропуски. YUV→BGR виконується лише при першому зверненні до `TimestampedFrame.image`. При `--record-video-dir` синхронізовані пари неблокуюче передаються в `DualVideoRecorder` (ігнорується в `Git` через `recordings/`).
3. **2D-детекція (`tracker_stage2/roi_pose_tracker.py`):** `RoiPoseTracker` запускає `RTMPose (Halpe-26)` по ROI-кропу з попереднього кадру; `infer_batch()` обробляє обидві камери одним викликом мережі (`pose_batch.py`: параболічне уточнення піків SimCC, усереднення з віддзеркаленим і тіснішим кропом). `infer_a_ms` / `infer_b_ms` у телеметрії тепер є частками спільного часу. При падінні ROI, періодично (`redetect_interval`, дефолт `0` = вимкнено) або через захист нижньої частини тіла (втрата всіх суглобів `13..16` протягом `lower_missing_frames=3` кадрів чи стискання висоти `< 0.60 * ref_height` із cooldown `15` кадрів) викликається `YOLOX`. Під час 1–2 кадрового мерехтіння нижній край `next_bbox[3]` не підтягується вище попереднього `bbox[3]`.
4. **3D-триангуляція (`tracker_stage1/calibration.py`):** DLT-триангуляція 26 точок із фільтрацією за `min_score` та `max_reproj_px` (`calibration.toml`, `opencv_fix_intrinsic`).
5. **Вирівнювання у простір Unity (`tracker_stage2/alignment.py`):** переведення з OpenCV (мм) у Unity (м) через `M_cv_to_unity`, `origin_cv_mm`, `scale_factor`, `sole_offset_mm` (`tpose_alignment.json`).
6. **Фільтрація (`tracker_stage2/filtering.py`):** One Euro (позиції + кватерніони; у `balanced` `beta=5–8.4` для позицій і `1.5` для поворотів, щоб зріз зростав зі швидкістю кінцівки й різкі рухи не запізнювалися), інваріанти довжин кісток (`bone_length_tol=0.08`), `ankle swap guard`, parent-relative occlusion hold (`<= 150 ms`), `ray-sphere` fallback (clamp `6.0 m/s`).
7. **Синтез 6-DoF трекерів (`tracker_stage2/rig.py` — `VRChatRigSynthesizer`):** обчислення позицій і орієнтацій трекерів для профілю `3pt` / `6pt` / `8pt` + `head`, `floor_clamp_m=0.02`, guard проти `NaN`/`Inf`.
8. **Вивід:**
   - Пози трекерів → `tracker_stage2/steamvr_sender.py` (SteamVR Named Pipe).
   - Макро-жести й `/chatbox/input` → `tracker_stage2/gestures.py` + `tracker_stage2/osc_sender.py` (UDP OSC).
   - 3D-прев'ю → `tracker_stage2/blender_sender.py` (UDP JSON у Blender).

## 2. Системи координат і перетворення
| Простір | Орієнтація | Осі | Одиниці | Формат обертання |
| :--- | :--- | :--- | :--- | :--- |
| **OpenCV** (`calibration.toml`) | Правостор. | `+X` право, `+Y` вниз, `+Z` вперед (від `cam_a`) | мм | Матриця 3×3 / Rodrigues |
| **Unity** (`math_unity.py`, `rig.py`) | Лівостор. | `+X` право, `+Y` вгору, `+Z` вперед | м | ZXY Euler (`Ry @ Rx @ Rz`), кватерніон `[x, y, z, w]` |
| **OpenVR / SteamVR** (`steamvr_sender.py`) | Правостор. | `+X` право, `+Y` вгору, `-Z` вперед | м | Конвертація з Unity через `diag(1, 1, -1)` |
| **Blender** (`blender_sender.py`) | Правостор. | `+X` право, `+Y` вперед, `+Z` вгору | м | `[x, z, y]`, `C @ R_u @ C`, кватерніон `[w, x, y, z]` |

## 3. Індекси суглобів Halpe-26 (критичні для ROI та Rig)
- **Голова / верх:** `0` nose, `3/4` L/R ear, `5/6` L/R shoulder, `7/8` L/R elbow, `9/10` L/R wrist, `17` head, `18` neck.
- **Таз і ноги (критично для `3pt` і фіксу ROI):** `11/12` L/R hip, `19` hip center, `13/14` L/R knee, `15/16` L/R ankle, `20/21` L/R big toe, `22/23` L/R small toe, `24/25` L/R heel.

## 4. Профілі трекерів і контракти виводу

### Мапінг трекерів (`rig.py` ↔ `steamvr_sender.py` ↔ `blender_sender.py`)
- `3pt`: `"1"` Waist (`VRCT_Waist`, role `1`), `"2"` Left Foot (`VRCT_LeftFoot`, role `2`), `"3"` Right Foot (`VRCT_RightFoot`, role `3`).
- `6pt`: `3pt` + `"4"` Chest (role `4`), `"5"` Left Knee (role `5`), `"6"` Right Knee (role `6`).
- `8pt`: `6pt` + `"7"` Left Elbow (role `7`), `"8"` Right Elbow (role `8`).
- Додатково: `"head"` (вирівнювання голови).

### Зовнішні протоколи
- **SteamVR (`steamvr_sender.py`):** Windows Named Pipe `\\.\pipe\SlimeVRDriver`, pure-Python Protobuf3 wire encoder (`SLIMEVR_PROTOCOL_VERSION=2`, `VRBRIDGE_MAX_MESSAGE_SIZE=1024`, поля `1` Position, `2` UserAction, `3` TrackerAdded, `4` TrackerStatus, `5` Battery, `6` Version).
- **VRChat OSC (`osc_sender.py`):** UDP `127.0.0.1:9000`, OSC 1.0 `#bundle` без зовнішніх залежностей; `/chatbox/input` (`encode_osc_chatbox`) і неблокуючий `OscInputPulser` (`1 -> 80 ms -> 0`) для `/input/*`.
- **Blender 3D Viewer (`blender_sender.py`):** неблокуючий fire-and-forget UDP `127.0.0.1:9870`, компактний UTF-8 JSON (`<= 4096 B`, поля `v=1`, `ts`, `frame_id`, `valid_mask`, `joints`, `trackers`).
- **Сесії двокамерного відео (`video_session.py`):** папка сесії містить `cam_a.avi`/`cam_b.avi` (`mp4v`, старі сесії — `.mp4`) або fallback `cam_a.avi`/`cam_b.avi` (`MJPG`), `timestamps.csv` (`pair_idx,frame_id_a,frame_id_b,ts_a,ts_b,sync_err_ms`), `meta.json` (`format_version`, `codec`, `cam_a_file`, `cam_b_file`, `width_a`, `height_a`, `width_b`, `height_b`, `fps`, `frames_written`, `frames_dropped`, `created_at`, додаткові метадані), а також автономні копії `calibration.toml` і `tpose_alignment.json` (якщо існували на старті запису). Запис виконується у daemon-потоці через bounded `queue.Queue(maxsize=120)` без блокування трекінгу.
- **Лаунчер (`twinpose_launcher.py`):** у секції `3. Output & Tracking` чекбокс `Record Video Session` (`LauncherConfig.record_video`) передає `--record-video-dir recordings/session_YYYYMMDD_HHMMSS` (коли не задано реплей), а поле `Replay Session Dir` (`LauncherConfig.replay_video_dir`) + `Browse...` передає `--replay-video-dir <dir>` (без `--calibration`/`--alignment`/`--cam0`/`--cam1`/`--record-video-dir`) і дозволяє preflight-старт за наявності `calibration.toml` у папці сесії.
- **Телеметрія (`telemetry_stage2.py`):** `stage2_summary.json` додатково фіксує опційні секції `video_recording` та `video_replay`, коли відповідний режим активний.

## TwinCam: точний час кадрів
- **Протокол:** TCP `8090` (JSON-рядок налаштувань, далі пакети H.264 із 40-байтним заголовком), UDP `8090` для звірки годинників. Деталі: `android/twincam/README.md`.
- **Час:** `TimestampedFrame.ts` дорівнює середині витримки середнього рядка кадру в годиннику `time.perf_counter()` (для інших камер це час надходження). Якщо обидва джерела `twincam://`, `--cam-a-delay-ms` не використовується, `frame_ts` береться з кадру `cam_a`, а `KeypointTimeAligner` зсуває 2D-суглоби `cam_b` на момент зйомки `cam_a`.
- **Запис:** `meta.json` містить `exact_timestamps`, тож реплей повторює те саме вирівнювання; `cam_a_source` / `cam_b_source` дають повторити перерахунок калібрування (`calibration.toml` сесії лишається вихідним).
- **Частіша відправка (`--output-hz`, `pose_upsampler.py`, дефолт `0`):** окремий потік надсилає пози між результатами, продовжуючи рух не довше ніж на `35 ms`; новий вимір вливається за `~15 ms`. Лічильник пакетів тоді залежить від часу й не детермінований у реплеї.
- **Фаза:** `sync_period_us` зсуває зйомку на спільну сітку одним кадром із довгою витримкою (такий кадр клієнт відкидає), бо `SENSOR_FRAME_DURATION` телефон `cam_b` ігнорує.
- **Понад 30 FPS (`?fps=`):** застосунок обирає спосіб сам: MediaTek `smvrMode` у звичайній сесії → `CONTROL_AE_TARGET_FPS_RANGE` → constrained high-speed; якщо жоден не підходить, повертає помилку. Зсув фази (`sync_period_us`) тоді вимкнено.
- **60 FPS на MediaTek:** сенсор працює на 120, кодувальник із `vendor.mtk.ext.venc.smvr.feature-on` робить кожен другий кадр незалежним (`nal_ref_idc = 0`), і телефон його не надсилає. Цей режим кодувальника підмінює мітки часу, тому `BatchClock` бере їх із `SENSOR_TIMESTAMP` пачки кадрів.
- **Ролі TCP-з'єднань:** відео (одне, нове витісняє старе), `control` (зміна параметрів і стан телефона, працює паралельно з відео), `clock` (звірка годинника через USB, де немає UDP).

## Доповнення 2026-12-26
- **Одна камера бачить ногу:** `solve_ray_depth` шукає глибину на промені камери, зважуючи довжину кістки (`4 cm`) і передбачений рух (`3–15 cm`). Так само працюють носок і п'ята; їхня відстань до щиколотки вивчається з кадрів, де видно обидві камери. Якщо не видно жодною, кінцівка коротко рухається за інерцією.
- **TwinCam, `client_id`:** перший рядок відеопотоку містить випадковий `client_id` (порожній у вікна керування). Перед автоматичним перепідключенням ПК питає через роль `control`, чий потік іде, і не відбирає чужий.
- **TwinCam, 60 FPS на MediaTek:** кодер надсилає зайвий пакет перед першим ключовим кадром, тому `BatchClock` рахує від ключового. Час `SENSOR_TIMESTAMP` переводиться в monotonic, якщо джерело `REALTIME` (OnePlus).
- **Стереокалібрування і Stage 1:** з двома `twincam://` використовують `FreshASyncBuffer(exact_timestamps=True)`; звичайні камери — `SyncBuffer.match`, як раніше.
- **SteamVR pipe:** канал створює TwinPose, драйвер підключається сам раз на `1 s`. Порожній список трекерів (пауза) і `close()` надсилають `DISCONNECTED`; після нього нічого не можна надсилати, бо будь-яка позиція знову вмикає трекер. `packets_dropped` рахує і пози, замінені новішими.
- **`stage2_summary.json`:** `frame_age_ms` (`measured_from`: `capture`, якщо `cam_a` — TwinCam, інакше `arrival`) і `cam_a_frames_skipped`.
