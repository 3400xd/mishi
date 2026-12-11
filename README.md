# DatsEscape bot (`mishi`)

Autonomous multi-agent squad AI for the **DatsEscape** hackathon (`datsteam.dev`).

## Architecture
- `bot.py` — Turn loop, per-round JSONL telemetry, and `--env auto` switch from test to production when a final round starts.
- `api.py` — Persistent HTTP/1.1 keep-alive client with strict `<= 3 req/s` sliding-window rate limiter.
- `world.py` — Persistent fog-of-war world state, map-size-aware center, circle-fit geometry, trap tracker, and rolling-ball trajectory simulator.
- `pathfinding.py` — Integer-packed full known-graph BFS & dash pathfinder.
- `brain.py` — Squad tactics with three modes:
  - `wolfpack` (default): five hunters move together and seek kills.
  - `hybrid`: hunters and center divers.
  - `adaptive`: keeps a hunting group, sends a safe scout toward the exit, and routes loaded couriers to evacuation. This mode is experimental until compared over complete test rounds.
- `escort.py` — In adaptive mode, one healthy empty mouse covers a courier carrying at least five coins when a visible enemy can approach the known route. The guard follows the courier's planned position and returns to hunting when the approach clears.
- `visualizer.py` — Real-time HTML5 Canvas radar (`http://127.0.0.1:8765`).

## Quick Start
```powershell
cp .env.example .env
# Put your team X-Auth-Token in .env
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe httpx orjson numpy scipy aiohttp

# Play test rounds and switch to production when finals start
.\.venv\Scripts\python.exe bot.py --env auto --mode wolfpack --port 8765

# Try the scouting and courier strategy on the test server
.\.venv\Scripts\python.exe bot.py --env test --mode adaptive --port 8765

# Local checks
.\.venv\Scripts\python.exe -m unittest test_strategy -q
```

Проект создали Новиков и ювелирный магазин.
