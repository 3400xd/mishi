# DatsEscape Top-1 Bot (`mishi`)

Autonomous multi-agent squad AI for the **DatsEscape** hackathon (`datsteam.dev`).

## Architecture
- `bot.py` — High-precision turn loop (`nextTurnIn` sync, `--env auto` seamless switch from `test` to `prod` the instant final rounds start, `<15 ms` decision latency).
- `api.py` — Persistent HTTP/1.1 keep-alive client with strict `<= 3 req/s` sliding-window rate limiter.
- `world.py` — Persistent `1200x1200` Fog-of-War world state, circle-fit maze geometry, hidden-bag & `N+6` trap tracker, 6-cell rolling ball trajectory simulator.
- `pathfinding.py` — Integer-packed full known-graph BFS & dash pathfinder.
- `brain.py` — **v13 Unified 5-Lane Abreast Wolf-Pack & Hybrid Squad AI**:
  - `wolfpack` mode: All 5 mice sweep together as one overwhelming 5-lane abreast phalanx (`5^2` Lanchester firepower, zero isolated 2v5 losses, zero teammate LOS `seenBy` occlusion, zero `reserved_ends` traffic jams), direct `1..speed` aiming-while-moving with enemy velocity prediction (`e.walked`), wounded-first cheese/armor distribution, lethal-phase unique-max-damage kill-stealing, low-HP kiting, and crippled-squad recall.
  - `hybrid` mode: 3 outer-ring hunters + 2 deep center divers with 2-cell corridor pinhole filtering.
- `visualizer.py` — Real-time HTML5 Canvas radar (`http://127.0.0.1:8765`).

## Quick Start
```powershell
cp .env.example .env
# Put your team X-Auth-Token in .env
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe httpx orjson numpy scipy aiohttp

# Auto mode (plays test rounds and automatically switches to prod finals on start!)
.\.venv\Scripts\python.exe bot.py --env auto --mode wolfpack --port 8765
```

Проект создали Новиков и ювелирный магазин.
