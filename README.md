# DatsEscape bot (`mishi`)

Autonomous multi-agent squad AI for the **DatsEscape** hackathon (`datsteam.dev`).

## Режим heist

`bot.py` и `START_BOT.bat` по умолчанию запускают `heist`. В нём все семь мышей собирают добычу и ищут путь к центру. Вызов `SquadBrain()` в стороннем коде сохранил прежнее поведение. Для новой стратегии передайте `SquadBrain("heist")`.

- Мыши делят монеты и мешки между собой. Бот выбирает набор целей с максимальной суммарной оценкой, учитывает пояс, здоровье, расстояние, противников и время до конца раунда. Подбор требует остановки на клетке.
- Свободные мыши могут перехватить соперника с монетами. Если расчётного урона хватает, другая мышь пытается забрать мешок в тот же ход. Соперник может повернуться, лечиться или сам сделать рывок. Фактический результат виден на следующем ходу.
- Найденные выходы и карта проходов общие. Бот разводит конечные клетки, меняет длину шага при заторе, проверяет время повторной активации ловушек. Если безопасные пути исчерпаны, он может рискнуть и пройти через телепорт или пережить люк.
- В журнале `LOOT_FARM` обозначает подбор, `DASH_HEIST` и `INTERCEPT` — перехват, `LOOT_STEAL` — попытку забрать выпавший мешок, `EVAC_EXIT` — движение к выходу. Роль описывает намерение бота. В симуляторе `stolen_evacuated` учитывает только доставленные монеты из чужих мешков, включая мешки, оставленные после гибели от ловушки.

### Обновление рабочего компьютера

При переносе в существующий проект сохраните его `.env` и `.venv`. Обновите вместе `brain.py`, `heist.py`, `bot.py` и `START_BOT.bat`. Перед запуском завершите старый экземпляр вместе с циклом перезапуска. Команда с явным `--mode wolfpack` по-прежнему запускает старую тактику.

`--env auto` сохраняет автоматический переход на основной сервер. Для игры только на тестовом сервере укажите `--env test`. Запускайте один экземпляр на токен.

Для запуска только на финальном сервере под Windows используйте `START_FINAL.cmd` вместе с `finals.py`. Этот запуск использует HTTPS, режим `heist` и блокировку повторного запуска из той же папки. Токен берётся из переменной `DATS_TOKEN` или локального файла `.env`. Путь к другому файлу можно задать в `DATS_ENV_FILE`. Команда `.\START_FINAL.cmd --check` проверяет загрузку настроек без запросов к серверу. После первого подтверждённого хода раунда появляется строка `[PROD MOVE OK]`.

[Сравнение heist и wolfpack на 16 картах](benchmark.md)

## Architecture
- `bot.py` — Turn loop, per-round JSONL telemetry, and `--env auto` switch from test to production when a final round starts.
- `api.py` — Persistent HTTP/1.1 keep-alive client with strict `<= 3 req/s` sliding-window rate limiter.
- `world.py` — Persistent fog-of-war world state, map-size-aware center, circle-fit geometry, trap tracker, and rolling-ball trajectory simulator.
- `pathfinding.py` — Integer-packed full known-graph BFS & dash pathfinder.
- `brain.py` — Squad tactics with four modes.
  - `heist` (CLI default) uses the coordinated loot planner in `heist.py`.
  - `wolfpack` moves hunters together and seeks kills.
  - `hybrid`: hunters and center divers.
  - `adaptive`: keeps a hunting group, sends a safe scout toward the exit, and routes loaded couriers to evacuation. This mode is experimental until compared over complete test rounds.
- `escort.py` — In adaptive mode, one healthy empty mouse covers a courier carrying at least two coins when a visible enemy can approach the known route. The guard follows the courier's planned position and returns to hunting when the approach clears.
- `visualizer.py` — Real-time HTML5 Canvas radar (`http://127.0.0.1:8765`).

## Quick Start
```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# Put your team X-Auth-Token in .env
if (-not (Test-Path .venv)) { uv venv .venv --python 3.12 }
uv pip install --python .venv\Scripts\python.exe httpx orjson numpy

# Play test rounds and switch to production when finals start
.\.venv\Scripts\python.exe bot.py --env auto --mode heist --port 8765

# Try the scouting and courier strategy on the test server
.\.venv\Scripts\python.exe bot.py --env test --mode adaptive --port 8765

# Local checks
.\.venv\Scripts\python.exe -m unittest discover -q
```

### Проверка стратегий без подключения к игре

Для симулятора достаточно Python 3.12 и NumPy. Тесты с архивными снимками используют папку `logs` или путь из `DATS_SNAPSHOT_DIR`. Оба режима можно сравнить на одинаковых начальных картах.

```powershell
$env:PYTHONHASHSEED = '0'
foreach ($mode in 'wolfpack', 'heist') {
    .\.venv\Scripts\python.exe -m sim.run_benchmark --mode $mode --maps 10 --turns 900 --workers 5 --tag $mode
    .\.venv\Scripts\python.exe -m sim.run_benchmark --mode $mode --size 911 --seed 3456 --maps 3 --turns 900 --workers 3 --tag "large_$mode"
}
```

Сводки сохраняются в `sim_logs/<tag>/summary.json`. Для второй серии больших карт замените начальное значение на `--seed 7211` и используйте другой тег. Симулятор приближённо моделирует обзор и поведение соперников, генерирует карты и не пополняет ресурсы во время раунда. Результаты помогают сравнивать версии и не предсказывают место на сервере.

Проект создали Новиков и ювелирный магазин.
