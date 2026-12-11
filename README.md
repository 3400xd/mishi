# DatsEscape Top-1 Bot (`mishi`)

Autonomous multi-agent squad AI for the **DatsEscape** hackathon (`datsteam.dev`).

## Architecture
- `bot.py` — High-precision turn loop (`nextTurnIn` sync, automatic round transitions via `/api/rounds`, `<15 ms` decision latency).
- `api.py` — Persistent HTTP/1.1 keep-alive client with strict `<= 3 req/s` sliding-window rate limiter.
- `world.py` — Persistent `1200x1200` Fog-of-War world state, circle-fit maze geometry, hidden-bag & `N+6` trap tracker, 6-cell rolling ball trajectory simulator.
- `pathfinding.py` — Integer-packed full known-graph BFS & dash pathfinder.
- `brain.py` — **v10 Wolf-Pack & Hybrid Squad AI**:
  - `wolfpack` mode: 5-mouse outer-ring phalanx (`0` trap deaths, 4-way `130 dmg` simultaneous focus-fire executions, lethal-phase unique-max-damage kill-stealing, low-HP kiting, pre-dash cheese healing & defensive facing).
  - `hybrid` mode: 3 outer-ring hunters + 2 deep center divers with 2-cell corridor pinhole filtering.
- `visualizer.py` — Real-time HTML5 Canvas radar (`http://127.0.0.1:8765`).

## Quick Start
```powershell
cp .env.example .env
# Put your team X-Auth-Token in .env
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe httpx orjson numpy scipy aiohttp

# Test server
.\.venv\Scripts\python.exe bot.py --env test --mode wolfpack --port 8765

# Production finals
.\.venv\Scripts\python.exe bot.py --env prod --mode wolfpack --port 8765
```
