Виконай стандартну верифікацію змін і синхронізацію `docs/` для TwinPose:

1. **Перевір стан репозиторію:**
   - Запусти `git status --short`.
   - Переконайся, що не змінено й не додано заборонені локальні файли (`calibration.toml`, `tpose_alignment.json`, `intrinsics.json`, `twinpose_config.json`, `recordings/`) і що зміни не виходять за межі поточної задачі.

2. **Перевір синтаксис і тести:**
   - Якщо серед змінених або нових файлів є `.py`, запусти `py -m py_compile <список змінених .py файлів>`.
   - Запусти юніт-тести:
     ```powershell
     py -m pytest tests/test_twinpose_launcher.py test_stage1_tracker.py test_stage2_fbt.py -v
     ```

3. **Онови `docs/` за матрицею Definition of Done (`CLAUDE.md` / `docs/ANTIGRAVITY_RULES.md`):**
   - Звір фактичні зміни з таблицею відповідності для `docs/PROJECT_STATE.md`, `docs/ARCHITECTURE.md`, `docs/DECISIONS.md`, `docs/BACKLOG.md`, `docs/EXPERIMENTS.md`, `docs/ANTIGRAVITY_RULES.md`.
   - Онови **лише** релевантні файли фактичними, перевіреними результатами (без води, припущень і невиконаних тестів).

4. **Поверни короткий звіт:**
   - Фактичні результати `py_compile` та `pytest` (кількість тестів / exit code).
   - Підсумок `git status --short`.
   - Окремим рядком: які файли в `docs/` оновлено (або чому оновлення не знадобилось).
