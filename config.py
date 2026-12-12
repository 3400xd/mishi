from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DIRS = {
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}
DIR_LIST = [("up", 0, -1), ("down", 0, 1), ("left", -1, 0), ("right", 1, 0)]
DELTA_TO_DIR = {(0, -1): "up", (0, 1): "down", (-1, 0): "left", (1, 0): "right"}
OPPOSITE_DIR = {"up": "down", "down": "up", "left": "right", "right": "left"}

# Grid cell states
UNKNOWN = 0
WALL = 1
CELL = 2
SPAWN = 3
EXIT = 4

# Game rule constants
BASE_HP = 100
BASE_SPEED = 8
BOOTS_SPEED_BONUS = 2
BASE_COIN_CAP = 5
BASE_CHEESE_CAP = 2
BELT_CAP_BONUS = 2
BASE_DASH_RANGE = 11
BOOST_DASH_RANGE = 14
DASH_COOLDOWN = 4
CHEESE_HEAL_HP = 50
BALL_SPEED = 6  # Verified live on games-test.datsteam.dev (T569->T570: 641->635)
BALL_DAMAGE = 75
HATCH_DAMAGE = 50
TRAP_DISABLE_TURNS = 6  # triggered on N -> active again on N + 6
SPAWN_SAFE_TURNS = 10
COIN_POINTS = 15
EVAC_MOUSE_POINTS = 1

SERVERS = {
    "test": "http://games-test.datsteam.dev",
    "prod": "http://games.datsteam.dev",
}


def load_dotenv(path: Path | None = None) -> None:
    p = path or Path(__file__).parent / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


@dataclass
class BotConfig:
    token: str
    env: str = "test"
    base_url: str = SERVERS["test"]
    min_req_interval: float = 0.345  # <= 3 req/sec safely
    viz_port: int = 8765
    enable_viz: bool = True
    save_snapshots: bool = True
    log_dir: Path = Path(__file__).parent / "logs"

    @classmethod
    def from_env(cls, env_override: str | None = None) -> "BotConfig":
        load_dotenv()
        env = env_override or os.environ.get("DATS_ENV", "test")
        token = os.environ.get("DATS_TOKEN", "")
        if not token:
            raise RuntimeError("DATS_TOKEN is not set in .env or environment")
        base_url = SERVERS.get(env, env)
        return cls(token=token, env=env, base_url=base_url)
