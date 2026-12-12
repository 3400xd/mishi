from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from config import (
    BALL_SPEED,
    CELL,
    DIRS,
    EXIT,
    OPPOSITE_DIR,
    SPAWN,
    TRAP_DISABLE_TURNS,
    UNKNOWN,
    WALL,
)

GRID_SIZE = 1200  # Supports coordinates 0..1199 cleanly
STRIDE = GRID_SIZE


@dataclass
class MouseState:
    id: str
    x: int
    y: int
    facing: str
    hp: int
    speed: int
    immunity_turns: int
    dash_cooldown: int
    coins: int
    cheese: int
    boots: int
    belt: int
    armor: int
    cap: int

    @property
    def pos(self) -> tuple[int, int]:
        return (self.x, self.y)

    @property
    def max_coins(self) -> int:
        return 5 + 2 * self.belt

    @property
    def max_cheese(self) -> int:
        return 2 + 2 * self.belt

    @property
    def max_dash_range(self) -> int:
        # Official rule: dash range = speed + 3 (speed already includes +2 boots on live server;
        # max(self.speed, 5 + 2*boots) preserves compatibility with synthetic unit tests).
        return max(self.speed, 5 + 2 * self.boots) + 3

    @property
    def boosted_dash_range(self) -> int:
        return max(self.speed, 5 + 2 * self.boots) + 6


@dataclass
class EnemyState:
    id: str
    team_id: str
    x: int
    y: int
    facing: str
    hp: int
    speed: int
    immunity_turns: int
    dash_cooldown: int
    coins: int
    cheese: int
    boots: int
    belt: int
    armor: int
    cap: int
    seen_by: set[str]
    walked: list[tuple[int, int]]
    last_seen_turn: int

    @property
    def pos(self) -> tuple[int, int]:
        return (self.x, self.y)

    @property
    def max_dash_range(self) -> int:
        # Official rule: dash range = speed + 3 (speed already includes +2 boots on live server;
        # max(self.speed, 5 + 2*boots) preserves compatibility with synthetic unit tests).
        return max(self.speed, 5 + 2 * self.boots) + 3

    @property
    def boosted_dash_range(self) -> int:
        return max(self.speed, 5 + 2 * self.boots) + 6


@dataclass
class BallState:
    x: int
    y: int
    facing: str
    active: bool


@dataclass
class KnownTrap:
    x: int
    y: int
    trap_type: str  # "hatch" | "teleport"
    disabled_until: int  # active again at turn >= disabled_until


@dataclass
class LootItem:
    x: int
    y: int
    kind: str  # "coin" | "cheese" | "boots" | "belt" | "armor" | "cap" | "bag"
    amount: int = 1
    bag_contents: dict[str, int] | None = None
    last_seen_turn: int = 0
    speculative: bool = False  # remembered from a previous round, not seen yet


class WorldState:
    """Persistent Fog-of-War world model for a single round."""

    def __init__(self, round_id: str = ""):
        self.round_id: str = round_id
        self.turn_no: int = -1
        self.next_turn_in: float = 1.5

        # Flat bytearray grid for ultra-fast pathfinding: idx = y * STRIDE + x
        self.grid = bytearray(GRID_SIZE * GRID_SIZE)
        # Visit count per cell (for frontier/exploration dispersion)
        self.visited = bytearray(GRID_SIZE * GRID_SIZE)
        # Cleared frontier mask: cells within radius 4 of where our mice physically walked
        self.cleared = bytearray(GRID_SIZE * GRID_SIZE)

        self.known_cells: set[tuple[int, int]] = set()
        self.known_walls: set[tuple[int, int]] = set()
        self.spawn_cells: set[tuple[int, int]] = set()
        self.exit_cells: set[tuple[int, int]] = set()

        # Visible this turn
        self.visible_cells: set[tuple[int, int]] = set()
        self.mice: dict[str, MouseState] = {}
        self.prev_mice: dict[str, MouseState] = {}
        self.enemies: dict[str, EnemyState] = {}  # currently visible
        self.enemy_memory: dict[str, EnemyState] = {}  # visible + recent
        self.balls: list[BallState] = []
        self.ball_danger_cells: set[tuple[int, int]] = set()
        self.ball_danger_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        self.ball_corridor_cells: set[tuple[int, int]] = set()
        self.prev_ball_danger_cells: set[tuple[int, int]] = set()

        # Persistent loot & traps
        # Keyed by (x, y, kind) so a cell can hold multiple item types if needed
        self.loot: dict[tuple[int, int, str], LootItem] = {}
        self.known_traps: dict[tuple[int, int], KnownTrap] = {}

        # Cross-round map memory bookkeeping (see mapmem.py)
        self.mem_origin: Any = None  # numpy bool grid: cells filled from memory and not yet re-observed
        self.mem_confirms: int = 0
        self.mem_conflicts: int = 0
        self.mem_id: str | None = None
        self.mem_valid: bool = False

        # Expedition & score tracking
        self.expedition_id: int = 0
        self.expedition_start_turn: int = 0
        self.expedition_initial_mice: set[str] = set()
        self.expedition_evacuated: int = 0
        self.expedition_lost: int = 0
        self.estimated_kills: int = 0
        self.estimated_score: int = 0
        self.mouse_left_spawn: dict[str, bool] = {}
        self.own_spawn_center: tuple[float, float] | None = None
        self.own_spawn_cells: set[tuple[int, int]] = set()

        # Map geometry estimation (circular maze)
        self.center_x: float = 456.0
        self.center_y: float = 456.0
        self.radius_est: float = 443.0
        self.center_confidence: float = 0.0
        self.arena_size: tuple[int, int] | None = None
        self.observed_outer_r: float = 0.0
        self._outer_points: list[tuple[int, int]] = []
        self._last_circle_fit_cells: int = 0
        self.min_x: int = GRID_SIZE
        self.max_x: int = 0
        self.min_y: int = GRID_SIZE
        self.max_y: int = 0

        # Round timing
        self.round_end_ts: float | None = None
        self.turn_duration_est: float = 1.5
        self._prev_turn_ts: float | None = None
        self._prev_turn_no: int = -1

        # Last turn results
        self.last_moves: list[dict[str, Any]] = []
        self.last_trap_events: list[dict[str, Any]] = []
        self.had_invalid_move: bool = False

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE

    def cell_type(self, x: int, y: int) -> int:
        if 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE:
            return self.grid[y * STRIDE + x]
        return WALL

    def turns_left(self, now_ts: float) -> int:
        if self.round_end_ts is None:
            return max(1, 900 - self.turn_no)
        rem = self.round_end_ts - now_ts
        if rem <= 0:
            return 0
        return max(0, int(rem / max(0.5, self.turn_duration_est)))

    def _set_cell(self, x: int, y: int, val: int) -> None:
        if not (0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE):
            return
        idx = y * STRIDE + x
        cur = self.grid[idx]
        if self.mem_origin is not None and self.mem_origin[idx]:
            # First live look at a cell that came from memory: confirm or contradict it.
            if (cur != WALL) == (val != WALL):
                self.mem_confirms += 1
            else:
                self.mem_conflicts += 1
            self.mem_origin[idx] = False
        # Preserve SPAWN and EXIT designations once discovered
        if val == CELL and cur in (SPAWN, EXIT):
            return
        if val == WALL:
            self.grid[idx] = WALL
            self.known_walls.add((x, y))
            self.known_cells.discard((x, y))
        elif val == SPAWN:
            self.grid[idx] = SPAWN
            self.spawn_cells.add((x, y))
            self.known_cells.add((x, y))
        elif val == EXIT:
            self.grid[idx] = EXIT
            self.exit_cells.add((x, y))
            self.known_cells.add((x, y))
        else:
            self.grid[idx] = CELL
            self.known_cells.add((x, y))

        if x < self.min_x:
            self.min_x = x
        if x > self.max_x:
            self.max_x = x
        if y < self.min_y:
            self.min_y = y
        if y > self.max_y:
            self.max_y = y

    def update(self, data: dict[str, Any], now_ts: float) -> None:
        size = data.get("size")
        if self.arena_size is None and isinstance(size, (list, tuple)) and len(size) == 2:
            width, height = size
            if all(isinstance(n, int) and 1 < n <= GRID_SIZE for n in (width, height)):
                self.arena_size = (width, height)
                if self.center_confidence == 0:
                    self.center_x, self.center_y = (width - 1) / 2, (height - 1) / 2
                    self.radius_est = min(width, height) / 2
        turn_no = int(data.get("turnNo", 0))
        if self._prev_turn_ts is not None and turn_no > self._prev_turn_no:
            dt = now_ts - self._prev_turn_ts
            dturn = turn_no - self._prev_turn_no
            if 0.3 <= dt / dturn <= 5.0:
                self.turn_duration_est = 0.8 * self.turn_duration_est + 0.2 * (dt / dturn)
        if turn_no != self._prev_turn_no:
            self._prev_turn_ts = now_ts
            self._prev_turn_no = turn_no

        consecutive = turn_no == self.turn_no + 1
        self.turn_no = turn_no
        self.next_turn_in = float(data.get("nextTurnIn", 1.0))
        self.prev_mice = self.mice
        self.had_invalid_move = False

        # 1. Parse own mice
        new_mice: dict[str, MouseState] = {}
        for m in data.get("mice") or []:
            pos = m["position"]
            pkt = m.get("pocket") or {}
            eq = m.get("equipment") or {}
            ms = MouseState(
                id=m["id"],
                x=int(pos[0]),
                y=int(pos[1]),
                facing=m.get("facing", "up"),
                hp=int(m.get("hp", 100)),
                speed=int(m.get("speed", 5)),
                immunity_turns=int(m.get("immunityTurns", 0)),
                dash_cooldown=int(m.get("dashCooldown", 0)),
                coins=int(pkt.get("coins", 0)),
                cheese=int(pkt.get("cheese", 0)),
                boots=int(eq.get("boots", 0)),
                belt=int(eq.get("belt", 0)),
                armor=int(eq.get("armor", 0)),
                cap=int(eq.get("cap", 0)),
            )
            new_mice[ms.id] = ms
            if self.in_bounds(ms.x, ms.y):
                idx = ms.y * STRIDE + ms.x
                if self.visited[idx] < 250:
                    self.visited[idx] += 1
                self.mark_cleared(ms.x, ms.y, radius=1)
        self.mice = new_mice

        # Detect new expedition (new mouse IDs appearing when previously empty or completely replaced)
        cur_ids = set(self.mice.keys())
        prev_ids = set(self.prev_mice.keys())
        if cur_ids and (not prev_ids or not (cur_ids & prev_ids)):
            self.expedition_id += 1
            self.expedition_start_turn = turn_no
            self.expedition_initial_mice = set(cur_ids)
            self.expedition_evacuated = 0
            self.expedition_lost = 0
            ms_list = list(self.mice.values())
            xs = [m.x for m in ms_list]
            ys = [m.y for m in ms_list]
            clustered = (max(xs) - min(xs) <= 6) and (max(ys) - min(ys) <= 6)
            fresh_stats = all(
                m.hp == 100 and m.coins == 0 and m.cheese == 0 and m.facing == "up"
                and (m.boots + m.belt + m.armor + m.cap) == 0
                for m in ms_list
            )
            if len(ms_list) >= 4 and clustered and fresh_stats:
                self.mouse_left_spawn = {mid: False for mid in cur_ids}
                self.own_spawn_center = (sum(xs) / len(xs), sum(ys) / len(ys))
                self.own_spawn_cells = {(m.x, m.y) for m in ms_list}
                for ms in ms_list:
                    self._set_cell(ms.x, ms.y, SPAWN)
            else:
                self.mouse_left_spawn = {mid: True for mid in cur_ids}
                self.own_spawn_center = None
                self.own_spawn_cells = set()
        else:
            for mid, ms in self.mice.items():
                if not self.mouse_left_spawn.get(mid, True):
                    if ms.immunity_turns > 0:
                        self.mouse_left_spawn[mid] = True
                    elif self.own_spawn_center is not None:
                        if math.hypot(ms.x - self.own_spawn_center[0], ms.y - self.own_spawn_center[1]) > 7.5:
                            self.mouse_left_spawn[mid] = True
                        else:
                            # Still inside spawn room before immunity: mark cell as SPAWN so we never
                            # try to cut back through our own spawn wall after leaving!
                            self.own_spawn_cells.add((ms.x, ms.y))
                            self._set_cell(ms.x, ms.y, SPAWN)

        # 2. Parse last turn moves (detect spawn walls, evacuations, deaths, invalids)
        self.last_moves = data.get("moves") or []
        moves_by_id = {mv.get("mouseId"): mv for mv in self.last_moves}
        for mv in self.last_moves:
            reason = mv.get("reason", "")
            if reason == "invalid":
                self.had_invalid_move = True
            elif reason == "spawn":
                # The next cell in the path after mv["position"] was an enemy/own spawn entrance!
                # We also handle this when we store last commanded paths.
                pass

        # Detect disappeared mice (evacuated vs died!)
        for old_id, old_m in self.prev_mice.items():
            if old_id not in self.mice:
                mv = moves_by_id.get(old_id)
                if not consecutive or not mv:
                    continue
                evacuated = mv.get("evacuated") is True or mv.get("reason") in ("exit", "evacuated")
                if evacuated:
                    self.expedition_evacuated += 1
                    self.estimated_score += 1 + 15 * old_m.coins
                    if mv.get("position"):
                        ex, ey = int(mv["position"][0]), int(mv["position"][1])
                        # Only trust exit coordinates near the arena center (never corrupt center from outer ring!)
                        if self.arena_size is None or math.hypot(ex - (self.arena_size[0] - 1) / 2.0, ey - (self.arena_size[1] - 1) / 2.0) <= 40.0:
                            self._set_cell(ex, ey, EXIT)
                            self.center_x = float(ex)
                            self.center_y = float(ey)
                            self.center_confidence = 100.0
                else:
                    self.expedition_lost += 1
        # If squad just wiped/finished expedition, apply penalty estimate
        if prev_ids and not cur_ids and self.expedition_lost > 0:
            pen = math.ceil(self.estimated_score * 0.005 * self.expedition_lost)
            self.estimated_score = max(0, self.estimated_score - pen)

        # 3. Parse trapEvents (hidden hatches & teleports!)
        self.last_trap_events = data.get("trapEvents") or []
        for te in self.last_trap_events:
            ttype = te.get("type", "")
            pos = te.get("position")
            if pos and ttype in ("hatch", "teleport"):
                tx, ty = int(pos[0]), int(pos[1])
                self.known_traps[(tx, ty)] = KnownTrap(
                    x=tx,
                    y=ty,
                    trap_type=ttype,
                    disabled_until=turn_no - 1 + TRAP_DISABLE_TURNS,
                )

        # 4. Update cells & walls
        self.visible_cells = set()
        for c in data.get("cells") or []:
            cx, cy = int(c[0]), int(c[1])
            self.visible_cells.add((cx, cy))
            self._set_cell(cx, cy, CELL)
            if self.arena_size is not None and (cx, cy) not in self.spawn_cells and (cx, cy) not in self.own_spawn_cells:
                r_c = math.hypot(cx - self.center_x, cy - self.center_y)
                if r_c > self.observed_outer_r:
                    self.observed_outer_r = r_c
        if self.arena_size is not None and len(self.known_cells) >= 80 and self.observed_outer_r > 0.0:
            min_half = min(self.arena_size) / 2.0
            # Live arenas often have a 10-20 cell outer wall border inside `size`!
            # Calibrate radius_est to observed_outer_r + 1.5 when border >= 6 cells so
            # highway lanes (R-5..R-8.2), loot (R-18), and combat cutoffs (R-26) stay exact!
            if 6.0 <= (min_half - self.observed_outer_r) <= 32.0:
                self.radius_est = self.observed_outer_r
        for w in data.get("walls") or []:
            wx, wy = int(w[0]), int(w[1])
            self._set_cell(wx, wy, WALL)
        for ex, ey in data.get("evacuationCells") or []:
            self._set_cell(ex, ey, EXIT)
            self.visible_cells.add((ex, ey))
        if self.exit_cells and self.center_confidence < 100:
            self.center_x = sum(x for x, _ in self.exit_cells) / len(self.exit_cells)
            self.center_y = sum(y for _, y in self.exit_cells) / len(self.exit_cells)
            self.center_confidence = 100

        # 5. Update persistent loot: clear old remembered loot on currently visible cells, then add current
        if self.visible_cells:
            to_del = [k for k in self.loot if (k[0], k[1]) in self.visible_cells]
            for k in to_del:
                del self.loot[k]

        self._ingest_loot_list(data.get("coins"), "coin", turn_no)
        self._ingest_loot_list(data.get("cheese"), "cheese", turn_no)
        self._ingest_loot_list(data.get("boots"), "boots", turn_no)
        self._ingest_loot_list(data.get("belts"), "belt", turn_no)
        self._ingest_loot_list(data.get("armors"), "armor", turn_no)
        self._ingest_loot_list(data.get("caps"), "cap", turn_no)

        own_positions = {m.pos for m in self.mice.values()}
        for bag in data.get("bags") or []:
            pos = bag.get("position")
            if not pos:
                continue
            bx, by = int(pos[0]), int(pos[1])
            contents: dict[str, int] = {}
            for field_name in ("coins", "cheese", "boots", "belt", "armor", "cap"):
                val = bag.get(field_name)
                if val is not None:
                    contents[field_name] = int(val)
            has_nonzero = any(v > 0 for v in contents.values())
            standing_on = (bx, by) in own_positions
            # Distant bags return all zeros to hide contents! Treat as uninspected (None) unless standing on it or nonzero
            if has_nonzero or standing_on:
                known_contents = contents
            else:
                known_contents = None
            if standing_on and not has_nonzero:
                # Confirmed empty bag -> skip!
                continue
            self.loot[(bx, by, "bag")] = LootItem(
                x=bx,
                y=by,
                kind="bag",
                amount=1,
                bag_contents=known_contents,
                last_seen_turn=turn_no,
            )

        # Prune stale loot (> 200 turns old)
        if turn_no % 20 == 0:
            stale = [k for k, v in self.loot.items() if turn_no - v.last_seen_turn > 200]
            for k in stale:
                del self.loot[k]

        # 6. Update enemies
        self.enemies = {}
        for e in data.get("enemy") or []:
            pos = e["position"]
            pkt = e.get("pocket") or {}
            eq = e.get("equipment") or {}
            walked = [(int(p[0]), int(p[1])) for p in (e.get("walked") or [])]
            es = EnemyState(
                id=e["id"],
                team_id=e.get("teamId", ""),
                x=int(pos[0]),
                y=int(pos[1]),
                facing=e.get("facing", "up"),
                hp=int(e.get("hp", 100)),
                speed=int(e.get("speed", 5)),
                immunity_turns=int(e.get("immunityTurns", 0)),
                dash_cooldown=int(e.get("dashCooldown", 0)),
                coins=int(pkt.get("coins", 0)),
                cheese=int(pkt.get("cheese", 0)),
                boots=int(eq.get("boots", 0)),
                belt=int(eq.get("belt", 0)),
                armor=int(eq.get("armor", 0)),
                cap=int(eq.get("cap", 0)),
                seen_by=set(e.get("seenBy") or []),
                walked=walked,
                last_seen_turn=turn_no,
            )
            self.enemies[es.id] = es
            self.enemy_memory[es.id] = es

        # Prune old enemy memory (> 5 turns)
        old_enemies = [eid for eid, es in self.enemy_memory.items() if turn_no - es.last_seen_turn > 5]
        for eid in old_enemies:
            del self.enemy_memory[eid]

        # 7. Parse visible rolling balls & simulate their exact next-turn sweep
        self.prev_ball_danger_cells = self.ball_danger_cells
        self.balls = []
        self.ball_danger_cells = set()
        self.ball_danger_edges = set()
        self.ball_corridor_cells = set()
        for t in data.get("traps") or []:
            if t.get("type") != "ball":
                continue
            pos = t.get("position")
            if not pos:
                continue
            b = BallState(
                x=int(pos[0]),
                y=int(pos[1]),
                facing=t.get("facing", "up"),
                active=bool(t.get("active", True)),
            )
            self.balls.append(b)
            if b.active:
                self._mark_ball_trajectory(b)

        # 8. Refine circular maze center estimate if exit not yet found
        if self.center_confidence < 100.0 and len(self.known_cells) >= self._last_circle_fit_cells + 150:
            self._refine_circle_center()

    def _ingest_loot_list(self, items: list[Any] | None, kind: str, turn_no: int) -> None:
        if not items:
            return
        for entry in items:
            if not entry or len(entry) < 2:
                continue
            x, y = int(entry[0]), int(entry[1])
            amt = int(entry[2]) if len(entry) >= 3 else 1
            key = (x, y, kind)
            if key in self.loot:
                self.loot[key].amount += amt
                self.loot[key].last_seen_turn = turn_no
            else:
                self.loot[key] = LootItem(x=x, y=y, kind=kind, amount=amt, last_seen_turn=turn_no)

    def _mark_ball_trajectory(self, b: BallState) -> None:
        """Simulate rolling ball for 1 turn (exact danger) + 2nd turn (corridor lookahead)."""
        cx, cy = b.x, b.y
        facing = b.facing
        self.ball_danger_cells.add((cx, cy))
        for step in range(BALL_SPEED * 2):
            dx, dy = DIRS.get(facing, (0, 0))
            nx, ny = cx + dx, cy + dy
            if self.cell_type(nx, ny) == WALL:
                facing = OPPOSITE_DIR.get(facing, facing)
                dx, dy = DIRS.get(facing, (0, 0))
                nx, ny = cx + dx, cy + dy
                if self.cell_type(nx, ny) == WALL:
                    break
            if step < BALL_SPEED:
                self.ball_danger_cells.add((nx, ny))
                self.ball_danger_edges.add(((cx, cy), (nx, ny)))
                self.ball_danger_edges.add(((nx, ny), (cx, cy)))
            else:
                self.ball_corridor_cells.add((nx, ny))
            cx, cy = nx, ny

    def _refine_circle_center(self) -> None:
        """Fit a circle strictly to outermost boundary cells of the outer ring."""
        self._last_circle_fit_cells = len(self.known_cells)
        if len(self.known_cells) < 150:
            return

        cx0, cy0 = self.center_x, self.center_y
        # Bin cells into 0.5-deg angular sectors around current center estimate
        max_by_bin: dict[int, tuple[float, int, int]] = {}
        global_max_r2 = 0.0
        for x, y in self.known_cells:
            dx = x - cx0
            dy = y - cy0
            r2 = dx * dx + dy * dy
            if r2 > global_max_r2:
                global_max_r2 = r2
            if r2 < 10000:
                continue
            ang = int((math.atan2(dy, dx) + math.pi) * 360.0 / math.pi)
            cur = max_by_bin.get(ang)
            if cur is None or r2 > cur[0]:
                max_by_bin[ang] = (r2, x, y)

        if len(max_by_bin) < 40:
            return

        # Keep ONLY points within 4.5 cells of the global outermost radius (strictly outer ring!)
        r_max = math.sqrt(global_max_r2)
        outer_pts = []
        angles = []
        for ang, (r2, x, y) in max_by_bin.items():
            if r_max - math.sqrt(r2) <= 4.5:
                outer_pts.append([x, y])
                angles.append(ang * 0.5)

        if len(outer_pts) < 35:
            return

        # Require wide angular span (>= 150 deg across the circle) so short arcs never skew (cx, cy)!
        angles.sort()
        span = angles[-1] - angles[0]
        if span < 150.0:
            return

        pts = np.array(outer_pts, dtype=np.float64)
        A = np.column_stack([2.0 * pts[:, 0], 2.0 * pts[:, 1], np.ones(len(pts))])
        b = pts[:, 0] ** 2 + pts[:, 1] ** 2
        try:
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
            cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
            R = math.sqrt(max(1.0, c + cx * cx + cy * cy))
            if 250.0 <= R <= 550.0 and 200.0 <= cx <= GRID_SIZE - 200 and 200.0 <= cy <= GRID_SIZE - 200:
                errs = np.abs(np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2) - R)
                med_err = float(np.median(errs))
                if med_err < 0.8 and len(pts) >= self.center_confidence * 2.5:
                    self.center_x = cx
                    self.center_y = cy
                    self.radius_est = R
                    self.center_confidence = min(95.0, float(len(pts)) / 2.5)
        except Exception:
            pass

    def record_trap(self, x: int, y: int, trap_type: str, triggered_turn: int) -> None:
        if not self.in_bounds(x, y):
            return
        self.known_traps[(x, y)] = KnownTrap(
            x=x,
            y=y,
            trap_type=trap_type,
            disabled_until=triggered_turn + TRAP_DISABLE_TURNS,
        )

    def mark_spawn_wall(self, x: int, y: int) -> None:
        self._set_cell(x, y, SPAWN)

    def mark_cleared(self, cx: int, cy: int, radius: int = 1) -> None:
        """Mark only walkable CELLs around (cx, cy) without bleeding through walls."""
        y0 = max(0, cy - radius)
        y1 = min(GRID_SIZE - 1, cy + radius)
        x0 = max(0, cx - radius)
        x1 = min(GRID_SIZE - 1, cx + radius)
        cleared = self.cleared
        grid = self.grid
        for y in range(y0, y1 + 1):
            row = y * STRIDE
            for x in range(x0, x1 + 1):
                if grid[row + x] == CELL:
                    cleared[row + x] = 1

    def is_trap_active(self, x: int, y: int) -> bool:
        t = self.known_traps.get((x, y))
        return t is not None and self.turn_no >= t.disabled_until

    def trap_reactivates_next_turn(self, x: int, y: int) -> bool:
        trap = self.known_traps.get((x, y))
        return trap is not None and trap.disabled_until == self.turn_no + 1

    def dist_to_center(self, x: int, y: int) -> float:
        return math.hypot(x - self.center_x, y - self.center_y)

    def spawn_age(self) -> int:
        return self.turn_no - self.expedition_start_turn
