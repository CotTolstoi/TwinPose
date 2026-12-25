# VRchattracker — Architectural Decisions & Rejections

## Ухвалені рішення (не змінювати без явної причини)
1. **Власний пайплайн замість переходу на CapAMo 0.2:** продовжуємо розвивати `VRchattracker` (CUDA + гнучка підтримка IP-камер по Wi-Fi + відкритий код). Детальний аудит збережено в `capamo_comparison_report.md`.
2. **Геометрія стереокалібрування `43.10°` (`1337.35 мм`):** залишаємо поточний `calibration.toml` і не відкочуємося на бекап `26.08°` (`1397.1 мм`) — на `43.10°` чистіша 3D-геометрія й менше викидів (`1.20%` проти `1.95%`).
3. **Гібридний вивід у VRChat:** пози трекерів (`3pt`/`6pt`/`8pt`) ідуть у нативний OpenVR-драйвер (`\\.\pipe\SlimeVRDriver`), а VRChat OSC (`127.0.0.1:9000`) залишається для макро-жестів та `/chatbox/input`.
4. **Точковий фікс ROI без важких 3D-моделей:** залипання ніг вирішуємо в `tracker_stage2/roi_pose_tracker.py` (контроль суглобів нижньої частини тіла / різкого стискання висоти bbox + опційний `redetect_interval`, з 2026-12-25 дефолт `0`: періодичний YOLOX зсував ноги на `~17 мм` без виграшу у валідності), не навантажуючи VRAM важкими 3D-мережами.
5. **Якість MJPEG на `cam_b`:** не опускати нижче 50% (мережевий джитер не зникає, а точність RTMPose падає).
6. **Гігієна Git:** не комітити сторонні бінарники (`capamo0_2/` та подібні) і бекапи `*.bak` (вже в `.gitignore`).
7. **Юридичні обмеження для потенційного релізу в Steam:** якщо проєкт колись піде в комерційний реліз, потрібно замінити ваги `RTMPose (body7-halpe26)` (неясна комерційна ліцензія) та прибрати торгову марку `VRChat` із назви.
8. **Не комітити локальні калібрування (`calibration.toml`, `tpose_alignment.json`):** через часту перестановку камер ці файли є локальним станом стенду; їх заборонено комітити в Git і включати до релізних архівів (аналогічно до `intrinsics.json` і `twinpose_config.json`).
9. **TwinPose `v0.1.1` — строго NVIDIA CUDA:** у цьому релізі підтримується лише `onnxruntime-gpu[cuda,cudnn]>=1.32.0` (Windows + NVIDIA CUDA 13). Підтримку AMD/Intel DirectML перенесено у `v0.1.2`.
10. **Перехід щоденної розробки на Claude Code CLI зі збереженням спільної структури `docs/`:** у репозиторії додано `CLAUDE.md`, проєктний конфіг безпеки `.claude/settings.json` (блокує `git push`/`git tag`/`git add -A`/`git reset --hard` та перезапис локальних `calibration.toml`, `tpose_alignment.json`, `intrinsics.json`, `twinpose_config.json`) і slash-команду `.claude/commands/verify-and-docs.md` (`/verify-and-docs`). `docs/ANTIGRAVITY_RULES.md` і всі 6 файлів `docs/` збережено без видалення як єдине джерело правди; локальні файли `CLAUDE.local.md` та `.claude/settings.local.json` виключено через `.gitignore`.
11. **Власний застосунок TwinCam замість IP Webcam (2026-12-25):** IP Webcam не передає часу зйомки, а на `cam_b` надсилає багато майже однакових сусідніх кадрів (`116` із `699` у `test_hard`), бо сенсор дає `29.6`, а не `30 FPS`. Кодек H.264: апаратне кодування `~14 ms` проти `16–19 ms` для JPEG. IP Webcam лишається підтримуваним.

## Відхилені варіанти (не пропонувати повторно)
- **Перехід на CapAMo 0.2 (`capamo0_2/`):** немає нативної підтримки HTTP/RTSP IP-камер (лише USB-вебкамери / Android 14+ USB Webcam; віртуальні вебкамери додають буферизацію й джитер), інференс через DirectML замість CUDA, закритий C++ GDExtension (`libshallowriver`). Не ставити драйвер CapAMo (`driver_capamo.dll`), щоб не конфліктувати з `Driver4VR`.
- **Однокамерний Driver4VR FBT:** слабка глибина по осі Z.
- **FreeMoCap:** проблеми з OBS/OpenCV та камерами.
- **VR-Emulator-Driver V1:** баги правого контролера та засинання HMD.
- **`-replication-fbt-` Demo:** не підійшов за якістю/поведінкою.
- **Старі дефолти стереокалібрування (`--cam-a-delay-ms 79.0`, `--min-common-corners 6`):** актуально для старого сетапу з C270, на двох телефонах пари не захоплювалися; робочі параметри — `--cam-a-delay-ms 7.0/8.0`, `--min-common-corners 4`, `--max-sync-err-ms 50.0`.
- **Тюнінг MJPEG `quality` нижче 65% для боротьби з джитером `cam_b`:** зменшує загальну латентність, але джитер лишається на плато `29–33 мс`.
- **Перенесення з CapAMo 0.2 моделі `RTMW3D-X` (369 МБ), окремого форку драйвера `\\.\pipe\CapAMo` та жорсткого фільтра `--user-height-m`:** відхилено/відкладено — `RTMW3D-X` заважка поруч із VRChat, зі `SlimeVRDriver` конфліктів немає, а жорсткі антропометричні пропорції можуть відкидати валідні пози.

## Короткий висновок аудиту CapAMo 0.2 (довідково)
- Стек: Godot 4.7.2 + C++ GDExtension (`libshallowriver`) + ONNX Runtime DirectML + OpenCV 4.12.0 (без `opencv_videoio_ffmpeg*.dll`).
- Моделі: `resnet34_peoplenet`, `rtmpose_{m,s,t}_halpe26_256x192`, `rtmw3d_x_384x288`, `bodypose3dnet_performance`.
- SteamVR: форк `SlimeVR-OpenVR-Driver` (`driver_capamo.dll`, `\\.\pipe\CapAMo`, 15 ролей, `emulateVives`) + `driver_handskeletonsimulation.dll`.
- Повний звіт у репозиторії: `capamo_comparison_report.md`.
