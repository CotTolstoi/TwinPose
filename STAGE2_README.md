# Stage 2 VRChat OSC FBT — Інструкція оператора

## 1. Підготовка SteamVR та перемикання віртуального VR (`steamvr_mode.ps1`)
Для роботи без фізичного шолома створено безпечний перемикач режимів SteamVR (`steamvr_mode.ps1`), який перед змінами робить свіжу резервну копію у `.\steamvr_backup\pre_switch_<timestamp>\`, перевіряє цілісність JSON (`steamvr.vrsettings`) і ніколи не завершує примусово `VRChat.exe`.

> **Важливо (Windows PowerShell):** через стандартну політику `Restricted` запускайте `.ps1`-скрипти з `-ExecutionPolicy Bypass`.

### Доступні режими `steamvr_mode.ps1`
- **Аудит стану SteamVR, драйверів і порту 9000:**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\steamvr_mode.ps1 -Mode audit
  ```
- **Перемикання на `Driver4VR` (розблоковує Safe Mode, відновлює штатний `drivers\null`, вмикає `driver_driver4vr`, вимикає паузу при standby):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\steamvr_mode.ps1 -Mode driver4vr
  ```
- **Перемикання на `VR-Emulator-Driver V1` (із пом'якшенням режиму очікування `turnOffScreensTimeout: 3600.0`):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\steamvr_mode.ps1 -Mode emulator
  ```
- **Повний відкат до початкової резервної копії (`steamvr_backup\20261212_043741`):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\steamvr_mode.ps1 -Mode restore
  ```

### Особливості `VR-Emulator-Driver V1`
- **Лівий контролер (`CTRL1`):** `W` (App/QuickMenu), `Q` (System), `S` (Trigger Click), `X` (Trigger Hold), `E` (Grip).
- **Правий контролер (`CTRL2`):** `J` (App/QuickMenu), `H` (System), верхній ряд цифр **`1`** (Trigger Click) та **`4`** (Trigger Hold), `K` (Grip). *Numpad не працює — драйвер опитує коди верхнього ряду `0x31`/`0x34`.*
- Через відсутність `{null}/input/mycontroller_profile.json`, конфлікт реєстрації `/input/trigger/value` та перетин клавіш `X`/`2`/`3` у V1, якщо подвійний курок `Calibrate FBT` (`S+X` і `1+4`) не спрацьовує, перемикайтеся на `-Mode driver4vr`.

---

## 2. Підготовка у VRChat
1. Відкрийте **Action Menu** (`R` на ПК або кнопка меню у VR) → **Options** → **OSC** → **Enabled**.
2. За замовчуванням VRChat слухає UDP-порт `9000` на `127.0.0.1`. У `launch_vrchat_fbt.ps1` доступний прапорець `-AutoPort` (автоматично підхоплює порт, якщо VRChat відкрив рівно один UDP-сокет; при кількох сокетах виводить перелік без сліпого вгадування).
3. У меню VRChat **Tracking & IK**:
   - Вимкніть **Auto-center OSC Trackers**, якщо вирівнюєтеся жестом піднятих рук або клавішею **`H`/`F2`**.
   - Для перевірки точок увімкніть **Show Tracker Visuals: System** → **Calibrate FBT**.

---

## 3. Покращена кінематична фільтрація (`filtering.py`) і бенчмарк пресетів
У `tracker_stage2/filtering.py` усунено деградацію довжин кісток:
- Автоматична санітизація занижених `T-pose` пріорів гомілок відносно стегна (без зміни еталонного `tpose_alignment.json`).
- Кінематичний інваріант: 3-кадрове скидання більше ніколи не приймає дочірній суглоб із порушенням довжини кістки `> ±30%` або ліво-правим свапом щиколоток/колін.
- **Parent-relative hold:** при короткому перекритті або відкиданні викиду дитина утримується у системі координат рухомого батьківського суглоба, а не заморожується у світових координатах.
- Узгоджені параметри One Euro уздовж ланцюжка `hip → knee → ankle` + м'яка радіальна регуляризація кісток у межах `±20%`.

### Результати офлайн-бенчмарку на `stage2_out/live_raw_30s.npz` (877 кадрів, 29.8 Hz)
Запуск бенчмарку: `python benchmark_stage2_replay.py` (звіт у `stage2_out/replay_benchmark_report.md`).

|Кістка / Метрика|Raw|Старий `balanced`|Новий `snappy`|Новий `balanced`|Новий `smooth`|
|---|---|---|---|---|---|
|`left_femur` std (мм)|26.48|26.94|17.57|16.95|16.64|
|`right_femur` std (мм)|27.29|30.07|18.28|17.61|17.69|
|`left_tibia` std (мм)|46.16|48.32|21.82|20.57|21.39|
|`right_tibia` std (мм)|61.64|70.22|26.21|24.65|24.91|
|`rejected_outliers_total`|-|723|341|457|754|
|`held_joints_total`|-|1352|968|1070|1313|
|Валідність `3pt` (`1`/`2`/`3`/`head`)|-|100/95.8/93.2/100%|100/95.9/94.2/100%|100/95.9/94.1/100%|100/95.7/94.3/100%|

---

## 4. 3D макро-жести без дотику до клавіатури (`gestures_config.json`)
Модуль `tracker_stage2/gestures.py` працює чисто геометрично в координатах Unity (без додаткових ML-моделей), контролює швидкість зап'ясть (`<= 0.22 m/s`), утримання (`hold_s`) та cooldown, а `OscInputPulser` безпечно надсилає OSC int32 імпульси `1 → 80 ms → 0` і гарантовано скидає всі активні `/input/*` у `0` при виході або `Ctrl+C`.

|Жест|Увімкнено|Утримання|Cooldown|Дія|
|---|---|---|---|---|
|`both_hands_above_head`|Так|0.90 с|2.5 с|Локально: `head_pulse` (центрування голови)|
|`crossed_wrists_chest`|Так|0.90 с|2.5 с|Локально: `toggle_osc_pause` (пауза/відновлення OSC)|
|`right_hand_to_ear`|Так|0.75 с|2.0 с|VRChat OSC: `/input/Voice` (мікрофон)|
|`left_hand_to_ear`|Так|0.75 с|2.0 с|VRChat OSC: `/input/QuickMenuToggleLeft` (Quick Menu)|
|`both_hands_on_hips`|Ні (opt-in)|1.00 с|3.0 с|VRChat OSC: `/input/ToggleSitStand`|

Налаштовувати пороги, тривалість утримання та `enabled: true/false` можна безпосередньо у `gestures_config.json`. Для керування з CLI доступні `--gestures` / `--no-gestures`, `--gestures-config <path>`, `--no-beep` (вимикає звуковий сигнал `winsound.Beep`, який також автоматично вимкнений у `--no-gui` та `--replay-raw`).

---

## 5. Гарячі клавіші GUI та режим `--safe-hotkeys`
Оскільки `VR-Emulator-Driver` глобально перехоплює літери `T, H, P, F, O, Q`, використовуйте `--safe-hotkeys` (або `-SafeHotkeys` у лаунчері), щоб перевести керування вікном на функціональні клавіші `F1`–`F6`:

|Дія|Звичайний режим|Режим `--safe-hotkeys`|
|---|---|---|
|T-pose калібрування (3с)|`T` або `F1`|`F1`|
|Імпульс голови (`/tracking/trackers/head`)|`H` або `F2`|`F2`|
|Профіль трекерів (`3pt`/`6pt`/`8pt`)|`P` або `F3`|`F3`|
|Пресет згладжування (`snappy`/`balanced`/`smooth`)|`F` або `F4`|`F4`|
|Пауза / відновлення OSC|`O` або `F5`|`F5`|
|Підлаштування затримки Cam A (`±2 ms`)|`[` / `]`|`[` / `]`|
|Завершення і збереження звіту|`Q`, `ESC` або `F6`|`F6` або `ESC`|

---

## 6. Готові команди запуску (PowerShell)
1. **Перевірка перед стартом (без запуску камер):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\launch_vrchat_fbt.ps1 -CheckOnly
   ```
2. **Перемикання на `Driver4VR` (за закритих SteamVR і VRChat):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\steamvr_mode.ps1 -Mode driver4vr
   ```
3. **Бойовий запуск FBT із жестами, безпечними гарячими клавішами та автопортом:**
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\launch_vrchat_fbt.ps1 -Profile 3pt -SafeHotkeys -AutoPort
   ```
4. **Прямий діагностичний запуск із GUI (`--dry-run`):**
   ```powershell
   python run_stage2_fbt.py --dry-run --safe-hotkeys
   ```
5. **Офлайн-тест на реальному записі без камер:**
   ```powershell
   python run_stage2_fbt.py --replay-raw stage2_out/live_raw_30s.npz --alignment tpose_alignment.json --gestures --no-gui --dry-run --out-dir stage2_out_gesture_fp
   ```
