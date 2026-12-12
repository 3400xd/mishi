"""Shared exploration, loot assignment and coordinated coin recovery for DatsEscape."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import combinations
from math import ceil, hypot
from typing import TYPE_CHECKING

from config import CELL, DELTA_TO_DIR, DIRS, EXIT, UNKNOWN, WALL
from pathfinding import NEIGHBOR_OFFSETS, full_known_bfs, reconstruct_idx_path
from world import GRID_SIZE, STRIDE, MouseState, WorldState

if TYPE_CHECKING:
    from brain import SquadBrain

Cell = tuple[int, int]


def index(p: Cell) -> int:
    return p[1] * STRIDE + p[0]


def cell(i: int) -> Cell:
    return i % STRIDE, i // STRIDE


def distance(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def exit_distances(w: WorldState, allow_traps: bool = False) -> dict[int, int]:
    """One reverse BFS for the whole squad. Local search checks timing of hazards."""
    blocked = set() if allow_traps else {index(p) for p in w.known_traps}
    dist = {index(p): 0 for p in sorted(w.exit_cells)}
    queue = deque(dist)
    grid = w.grid
    while queue:
        cur = queue.popleft()
        d = dist[cur] + 1
        for off in NEIGHBOR_OFFSETS:
            nxt = cur + off
            if nxt in dist or nxt in blocked or not 0 <= nxt < len(grid):
                continue
            if abs(off) == 1 and cur // STRIDE != nxt // STRIDE:
                continue
            if grid[nxt] in (CELL, EXIT):
                dist[nxt] = d
                queue.append(nxt)
    return dist


@dataclass
class Search:
    steps: dict[int, int]
    parents: dict[int, int]
    # Distance to a confirmed exit, via a safe local path and the shared map.
    home: int | None = None
    via: int | None = None


def assign(bids: dict[str, dict[Cell, float]]) -> dict[str, Cell]:
    """Maximum total value, at most one mouse per tile and one tile per mouse."""
    ids = sorted(bids)
    offers: dict[Cell, list[tuple[int, float]]] = {}
    for i, mid in enumerate(ids):
        # With n mice only n-1 better choices can be taken by others.
        top = sorted(bids[mid].items(), key=lambda kv: (-kv[1], kv[0]))[:len(ids)]
        for p, score in top:
            if score > 0:
                offers.setdefault(p, []).append((i, score))
    best = {0: (0.0, ())}
    for p, options in offers.items():
        for mask, (total, picked) in list(best.items()):
            for i, score in options:
                bit = 1 << i
                if mask & bit:
                    continue
                new = mask | bit
                if new not in best or total + score > best[new][0]:
                    best[new] = (total + score, picked + ((ids[i], p),))
    return dict(max(best.values(), key=lambda row: row[0])[1])


class Heist:
    def __init__(self) -> None:
        self.previous: dict[str, tuple[Cell, int]] = {}
        self.bags: dict[Cell, int] = {}
        self.round_turn = -2
        self.last_goal: dict[str, Cell] = {}
        self.recent: dict[str, deque[Cell]] = {}
        self.failures: dict[str, int] = {}
        self.scout_steps: dict[str, int] = {}
        self.stops: set[Cell] = set()
        self.ambush: dict[str, str] = {}
        self.home: dict[int, int] = {}
        self.risky: dict[int, int] = {}
        self.map_key = None

    def _remember(self, w: WorldState) -> None:
        # A bag at the former carrier's position is evidence, not proof, of its cargo.
        bags = {(x, y) for x, y, k in w.loot if k == "bag"}
        self.bags = {p: n for p, n in self.bags.items() if p in bags}
        if w.turn_no == self.round_turn + 1:
            for eid, (p, coins) in self.previous.items():
                if eid not in w.enemies and p in bags:
                    self.bags[p] = coins
            moves = {mv.get("mouseId"): mv for mv in w.last_moves}
            for mid, old in w.prev_mice.items():
                if old.coins and mid not in w.mice:
                    pos = tuple(moves.get(mid, {}).get("position") or old.pos)
                    if pos in bags:
                        self.bags[pos] = old.coins
        self.previous = {e.id: (e.pos, e.coins) for e in w.enemies.values() if e.coins}
        self.round_turn = w.turn_no
        for mid in list(self.recent):
            if mid not in w.mice:
                del self.recent[mid]
                self.failures.pop(mid, None)
                self.scout_steps.pop(mid, None)
        for m in w.mice.values():
            if w.dist_to_center(*m.pos) <= 8:
                self.stops.add(m.pos)
            history = self.recent.setdefault(m.id, deque(maxlen=12))
            self.failures[m.id] = (self.failures.get(m.id, 0) + 1
                                   if history and m.pos in list(history)[-3:] else 0)
            history.append(m.pos)
        key = (len(w.known_cells), len(w.spawn_cells), frozenset(w.exit_cells),
               frozenset((p, t.trap_type) for p, t in w.known_traps.items()))
        if key != self.map_key:
            self.map_key = key
            self.home = exit_distances(w)
            self.risky = {}

    def _search(self, w: WorldState, m: MouseState) -> Search:
        inside = not w.mouse_left_spawn.get(m.id, True)
        known_route = index(m.pos) in self.home
        # A long dead end can run for hundreds of cells on large maps.
        # Look far enough back to find the junction leading to a different arm.
        deep = not known_route and w.radius_est > 180
        steps, parents = full_known_bfs(
            w, m.pos, allow_spawn=inside, avoid_balls=True, avoid_traps=True,
            step_speed=m.speed, max_steps=48 if known_route else (650 if deep else 180),
            max_nodes=16000 if deep else 7000,
        )
        s = Search(steps, parents)
        if self.home:
            # Prefer a complete local path to an exit. A nearby link into the
            # reverse field also works from spawn or through a disabled trap.
            choices = ((d + self.home[i], -d, i) for i, d in steps.items()
                       if i in self.home and (d > 0 or self.home[i] == 0))
            best = min(choices, default=None)
            if best:
                s.home, _, s.via = best
        return s

    def _raids(self, brain: SquadBrain, w: WorldState, searches: dict[str, Search],
               commands: dict, reserved: set[Cell], turns: int) -> dict[str, Cell]:
        """Reserve attackers and, where possible, a separate same-turn collector."""
        drops = {}
        if turns < 2 or not any(e.coins for e in w.enemies.values()):
            return drops
        protected = set(commands) | {m.id for m in w.mice.values() if m.coins}
        options = brain._dash_options(w, protected, cargo_only=True)
        for eid in sorted(options, key=lambda k: (-w.enemies[k].coins, w.enemies[k].hp, k)):
            e = w.enemies[eid]
            if e.pos in reserved:
                continue
            if ceil(self.home.get(index(e.pos), w.dist_to_center(*e.pos)) / 10) >= turns:
                continue
            opts = [o for o in options[eid] if o.mouse_id not in commands and o.mouse_id not in self.ambush
                    and o.mouse_id not in drops and o.stop_cell not in reserved]
            best = None
            for n in range(1, min(len(opts), 4) + 1):
                for group in combinations(opts, n):
                    if len({o.stop_cell for o in group}) < n:
                        continue
                    # Assume armor blocks the largest hit. A target can heal before dashes.
                    hits = sorted(o.raw_damage for o in group)
                    damage = sum(hits[:max(0, n - e.armor)])
                    if damage < e.hp:
                        continue
                    attackers = {o.mouse_id for o in group}
                    pickups = []
                    for mid, s in searches.items():
                        m = w.mice[mid]
                        d = s.steps.get(index(e.pos))
                        if (mid in commands or mid in attackers or mid in drops or mid in self.ambush or d is None
                                or d > m.speed or m.coins >= m.max_coins
                                or (m.coins and (m.hp <= 50 or (s.home is not None and
                                    (s.home <= m.speed or turns <= ceil(s.home / m.speed) + 2))))
                                or w.trap_reactivates_next_turn(*e.pos)):
                            continue
                        pickups.append((min(e.coins, m.max_coins - m.coins), -m.coins,
                                        int(bool(m.immunity_turns or m.armor)), -d, mid))
                    picker = max(pickups)[-1] if pickups else None
                    reliable = damage >= min(100, e.hp + 50 * e.cheese)
                    key = (reliable, picker is not None, -n, -sum(o.boost for o in group),
                           -sum(o.steps for o in group))
                    if best is None or key > best[0]:
                        best = key, group, picker
            if best is None:
                # Set up a second hit only if a fresh teammate can follow up.
                # Nobody with coins is diverted, even against a rich target.
                for o in sorted(opts, key=lambda a: (-a.raw_damage, a.steps)):
                    if (e.coins < 2 or e.armor or e.hp - o.raw_damage > 50
                            or o.raw_damage < 30 or e.cheese):
                        continue
                    for mid, search in searches.items():
                        ally = w.mice[mid]
                        if (mid not in protected and mid not in commands and mid not in drops and mid not in self.ambush
                                and mid != o.mouse_id and ally.dash_cooldown <= 1
                                and search.steps.get(index(e.pos), 100) <= ally.speed + 3):
                            self.ambush[mid] = eid
                            best = (), (o,), None
                            break
                    if best:
                        break
                if best is None:
                    continue
            _, group, picker = best
            for o in group:
                mid = o.mouse_id
                cmd = {"id": mid, "target": eid, "path": [list(p) for p in o.path]}
                if o.boost:
                    cmd["boost"] = True
                commands[mid] = cmd
                brain.last_dash_targets[mid] = (eid, e.pos)
                brain.last_paths[mid] = o.path[:-1]
                brain.mouse_roles[mid] = "DASH_HEIST"
                reserved.add(o.stop_cell)
            if picker:
                drops[picker] = e.pos
        # A visible, valuable carrier can be just outside a legal dash angle.
        # Send at most two empty mice for a flank, without holding up delivery.
        for e in sorted(w.enemies.values(), key=lambda e: (-e.coins, e.id)):
            if (e.coins < 2 or e.immunity_turns > 1 or e.pos in drops.values()
                    or e.id in self.ambush.values() or turns < 10):
                continue
            free = []
            for mid, s in searches.items():
                m = w.mice[mid]
                d = s.steps.get(index(e.pos))
                if (d is not None and d <= m.speed + 6 and m.hp > 50 and m.dash_cooldown <= 1
                        and mid not in protected and mid not in commands and mid not in drops
                        and mid not in self.ambush and self.failures[mid] < 2):
                    free.append((d, mid))
            if len(free) >= 2 or e.hp <= 50:
                for _, mid in sorted(free)[:2]:
                    self.ambush[mid] = e.id
        return drops

    def _intercept(self, w: WorldState, m: MouseState, s: Search,
                   taken: set[Cell]) -> list[Cell]:
        """Line up a fresh mouse for the second half of a two-turn raid."""
        e = w.enemies[self.ambush[m.id]]
        ends = []
        for i, d in s.steps.items():
            if not 0 < d <= m.speed:
                continue
            p = cell(i)
            gap = distance(p, e.pos)
            if not 1 <= gap <= 6 or p in taken or p in w.exit_cells:
                continue
            if w.trap_reactivates_next_turn(*p) or p in w.ball_corridor_cells:
                continue
            prev = cell(s.parents[i])
            face = DELTA_TO_DIR[(p[0] - prev[0], p[1] - prev[1])]
            fx, fy = DIRS[face]
            if (e.x - p[0]) * fx + (e.y - p[1]) * fy <= 0:
                continue
            ends.append((10 * (face != e.facing) + abs(3 - gap) + self._risk(w, m, p), p))
        return reconstruct_idx_path(s.parents, m.pos, min(ends)[1]) if ends else []

    def _bids(self, w: WorldState, m: MouseState, s: Search, turns: int,
              blocked: set[Cell]) -> dict[Cell, float]:
        speed = m.speed
        bids = {}
        room = m.max_coins - m.coins
        needs_food = m.hp <= 50 and not m.cheese and s.home is None
        if (room <= 0 and not needs_food) or turns <= 1 or (s.home is not None and
                         (turns <= ceil(s.home / speed) + 1 or
                          (m.coins and (s.home <= speed or m.hp <= 50)))):
            return bids
        for item in w.loot.values():
            if room <= 0 and item.kind != "cheese":
                continue
            p = (item.x, item.y)
            d = s.steps.get(index(p))
            if not d or p in blocked or d > 6 * speed or w.turn_no - item.last_seen_turn > 35:
                continue
            if w.trap_reactivates_next_turn(*p) and d <= speed:
                continue
            contents = item.bag_contents
            coins = item.amount if item.kind == "coin" else 0
            if item.kind == "bag":
                coins = (contents.get("coins", 0) if contents is not None else self.bags.get(p, 0))
            if coins:
                value = 46 + 30 * (min(coins, room) - 1)
            elif item.kind == "cheese" and m.cheese < m.max_cheese:
                value = 42 if m.hp <= 50 else (13 if not m.cheese else 4)
            elif item.kind == "bag" and contents is None:
                value = 24 if m.hp > 50 or m.cheese else 11
            elif item.kind in ("boots", "armor", "cap", "belt") and not getattr(m, item.kind):
                value = 22
            else:
                continue
            if s.home is not None:
                # Pickup must be a stop. Rounding the two legs separately matters.
                back = self.home.get(index(p), s.home + d)
                needed = ceil(d / speed) + ceil(back / speed)
                if needed + 1 > turns:
                    continue
                extra = max(0, d + back - s.home)
                if m.coins >= 3 and extra > speed:
                    continue
            else:
                back = w.dist_to_center(*p)
                if turns * speed < d + back - 2:
                    continue
                extra = max(0, d + back - w.dist_to_center(*m.pos))
            risk = self._risk(w, m, p)
            value -= (0.57 * d + (0.64 + 0.21 * m.coins) * extra + risk
                      + 0.7 * (w.turn_no - item.last_seen_turn))
            if self.last_goal.get(m.id) == p:
                value += 6
            if value > 0:
                bids[p] = bids.get(p, 0) + value
        return bids

    @staticmethod
    def _risk(w: WorldState, m: MouseState, p: Cell) -> float:
        if m.immunity_turns > 1:
            return 0
        risk = 0.0
        for e in w.enemies.values():
            if e.dash_cooldown > 1:
                continue
            d = distance(p, e.pos)
            if d <= (e.boosted_dash_range if e.cheese else e.max_dash_range) + 1:
                fx, fy = DIRS[e.facing]
                ahead = (p[0] - e.x) * fx + (p[1] - e.y) * fy >= 0
                risk += 10 if ahead else 3
        return risk * (0.4 if m.armor else 1.0) * (1.7 if m.hp <= 50 else 1)

    def _frontier(self, w: WorldState, m: MouseState, s: Search,
                  claimed: list[Cell], cache: dict, banned: dict,
                  forage: bool = False) -> tuple[list[Cell], Cell]:
        """Reach a boundary of shared vision, then probe one unseen step if needed."""
        grid = w.grid
        cx, cy = w.center_x, w.center_y
        best = -float("inf")
        goal = None
        width, height = w.arena_size or (GRID_SIZE, GRID_SIZE)
        large = w.radius_est > 180
        for i, d in s.steps.items():
            if forage and (d > 3 * m.speed or i not in self.home or
                           d + self.home[i] > s.home + m.speed):
                continue
            if i not in cache:
                x, y = cell(i)
                options = []
                for off in NEIGHBOR_OFFSETS:
                    j = i + off
                    if not (0 <= j < len(grid)) or grid[j] != UNKNOWN:
                        continue
                    u, v = cell(j)
                    if u >= width or v >= height or abs(x - u) + abs(y - v) != 1:
                        continue
                    r = hypot(u - cx, v - cy)
                    if r > w.radius_est + 2:
                        continue
                    open_count = sum(0 <= j + a < len(grid) and grid[j+a] == UNKNOWN
                                     for a in NEIGHBOR_OFFSETS)
                    if (u, v) not in w.ball_danger_cells and banned.get((u, v), -1) <= w.turn_no:
                        quality = open_count * 4 - 1.8 * r
                        if large:
                            # The outline of a long curved corridor contains many
                            # single-cell gaps in vision. Prefer a new passage over
                            # checking every such gap on the way out of a cul-de-sac.
                            side = 1 if abs(off) == STRIDE else STRIDE
                            if open_count < 2:
                                quality -= 400
                            if 0 < j - side and j + side < len(grid):
                                walls = (grid[j-side] == WALL) + (grid[j+side] == WALL)
                                quality -= 60 * walls
                            if w.cleared[i]:
                                quality -= 90
                            if 0 <= j + off < len(grid) and grid[j+off] != UNKNOWN:
                                quality -= 120
                        options.append((quality, (u, v), open_count))
                cache[i] = max(options) if options else None
            if cache[i] is None:
                continue
            quality, p, openness = cache[i]
            if forage and (openness < 2 or w.visited[i]):
                continue
            score = quality - (0.55 if large else 0.9) * d - min(12, 2 * w.visited[i])
            if self.last_goal.get(m.id) == p:
                score += 5
            if score <= best:
                continue
            # Share a good trunk route but spread into different nearby branches.
            spacing = min(25, max(16, w.radius_est * 0.1))
            score -= max((max(0, spacing - distance(p, q)) for q in claimed), default=0)
            if score > best:
                best = score
                goal = i, p
        if goal:
            via, p = goal
            return reconstruct_idx_path(s.parents, m.pos, cell(via)) + [p], p
        return [], m.pos

    def _center_probe(self, w: WorldState, m: MouseState, s: Search,
                      taken: set[Cell]) -> list[Cell]:
        # Some responses omit evacuationCells. Test actual endpoints, not
        # intermediate steps that merely crossed the center of the arena.
        if w.exit_cells or not w.arena_size or w.dist_to_center(*m.pos) > 40:
            return []
        candidates = []
        for i, d in s.steps.items():
            if not d:
                continue
            p = cell(i)
            radius = w.dist_to_center(*p)
            if radius <= 5 and p not in self.stops and p not in taken:
                candidates.append((radius, d, p))
        return reconstruct_idx_path(s.parents, m.pos, min(candidates)[2]) if candidates else []

    def _return(self, w: WorldState, m: MouseState, s: Search,
                reserved: set[Cell]) -> list[Cell]:
        # A different exit tile can still be reached in the same turn.
        ready = [p for p in w.exit_cells if p not in reserved
                 and s.steps.get(index(p), m.speed + 1) <= m.speed]
        if ready:
            goal = min(ready, key=lambda p: (s.steps[index(p)], p))
            return reconstruct_idx_path(s.parents, m.pos, goal)
        if s.via is not None:
            return reconstruct_idx_path(s.parents, m.pos, cell(s.via))
        return []

    def _break_out(self, w: WorldState, m: MouseState, s: Search,
                   reserved: set[Cell]) -> list[Cell]:
        """Only enter a known trap if it cuts us off from the rest of the map."""
        if not w.known_traps:
            return []
        if not self.risky:
            self.risky = exit_distances(w, allow_traps=True)
        route = self.risky.get(index(m.pos))
        candidates = []
        for p, trap in w.known_traps.items():
            j = index(p)
            if p in reserved or p in w.ball_danger_cells or not w.is_trap_active(*p):
                continue
            if trap.trap_type == "hatch" and not m.cap and m.hp <= 50:
                continue
            neighbors = [j + off for off in NEIGHBOR_OFFSETS
                         if w.in_bounds(*cell(j + off)) and distance(p, cell(j + off)) == 1]
            if not any(w.grid[i] in (CELL, EXIT, UNKNOWN) and i not in s.steps for i in neighbors):
                continue
            if route is not None and self.risky.get(j, route) >= route:
                continue
            for i in neighbors:
                if i in s.steps:
                    cost = s.steps[i] + self.risky.get(j, w.dist_to_center(*p))
                    candidates.append((cost, i, p))
        if candidates:
            _, i, p = min(candidates)
            return reconstruct_idx_path(s.parents, m.pos, cell(i)) + [p]
        return []

    def _finish(self, w: WorldState, m: MouseState, s: Search, path: list[Cell],
                reserved: set[Cell], role: str) -> list[Cell]:
        # Only endpoints collide. Do not lose an entire turn to a crowded exit.
        stuck = self.failures[m.id]
        if stuck >= 2 and role not in ("LOOT_STEAL", "INTERCEPT"):
            # Shorter commands win ties against a pack moving at full speed.
            # Change lane as well as range to break symmetric collision loops.
            limit = max(1, m.speed - 1 - (stuck - 2) % max(1, m.speed - 1))
            aim = path[min(m.speed, len(path)) - 1] if path else m.pos
            avoid = reserved | {e.pos for e in w.enemies.values()}
            detours = []
            for i, d in s.steps.items():
                if not 0 < d <= limit:
                    continue
                p = cell(i)
                if p in avoid or w.trap_reactivates_next_turn(*p) or p in w.ball_corridor_cells:
                    continue
                cost = distance(p, aim) + 10 * self.recent[m.id].count(p)
                if p in path:
                    cost += 3
                detours.append((cost, -d, p))
            if detours and not (path and path[-1] in w.exit_cells and len(path) <= m.speed):
                return reconstruct_idx_path(s.parents, m.pos, min(detours)[2])
        best = -float("inf")
        stop = 0
        for n, p in enumerate(path[:m.speed], 1):
            if p in reserved or w.trap_reactivates_next_turn(*p):
                continue
            if p in w.exit_cells and role.startswith("EVAC"):
                return path[:n]
            score = n * 3.0
            if n == len(path):
                score += 10
            if not m.cap and p in w.ball_corridor_cells:
                score -= 20
            if role != "LOOT_STEAL":
                score -= min(18, self._risk(w, m, p) * (1 if m.coins else 0.5))
            score -= 6 * self.recent[m.id].count(p)
            if score > best:
                best, stop = score, n
        if stop:
            return path[:stop]
        if path and m.pos not in w.ball_danger_cells:
            return []
        # No reachable frontier or immediate danger. Move to a safe, fresh tile.
        fallback = [(w.visited[i] * 5 + w.dist_to_center(*cell(i)) - d * 0.4,
                     cell(i)) for i, d in s.steps.items()
                    if 0 < d <= m.speed and cell(i) not in reserved
                    and not w.trap_reactivates_next_turn(*cell(i))
                    and cell(i) not in w.ball_corridor_cells]
        if fallback:
            return reconstruct_idx_path(s.parents, m.pos, min(fallback)[1])
        return []

    def decide(self, brain: SquadBrain, w: WorldState, turns: int) -> dict:
        self._remember(w)
        brain.mouse_roles.clear()
        brain.scout_ids.clear()
        brain.scout_id = None
        brain.last_paths.clear()
        brain.courier_ids.clear()
        brain.mouse_goals.clear()
        commands = {}
        payload = {"roundId": w.round_id, "turnNo": w.turn_no, "mice": []}
        if not w.mice:
            return payload
        threats = brain._assess_enemy_threats(w)
        reserved = set()
        searches = {}
        for m in sorted(w.mice.values(), key=lambda a: a.id):
            s = searches[m.id] = self._search(w, m)
            danger = threats.get(m.id, {})
            dmg = danger.get("visible_max_dmg", 0) if not m.armor else 0
            ball = 75 if not m.cap and m.pos in w.ball_danger_cells else 0
            if m.cheese and m.hp < 100 and (m.hp <= dmg + ball or (
                    m.hp <= 50 and turns > 1 and (s.home is None or
                    (s.home > m.speed and turns > ceil(s.home / m.speed))))):
                portions = min(m.cheese, ceil((100 - m.hp) / 50))
                commands[m.id] = {"id": m.id, "heal": portions}
                brain.mouse_roles[m.id] = "HEAL"
            elif dmg >= m.hp and danger["visible_front_dmg"] < m.hp:
                commands[m.id] = {"id": m.id, "facing": danger["visible_face_dir"]}
                brain.mouse_roles[m.id] = "DEFEND_TURN"
            if m.id in commands:
                reserved.add(m.pos)

        self.ambush.clear()
        drops = self._raids(brain, w, searches, commands, reserved, turns)
        remaining = [m for m in w.mice.values() if m.id not in commands]
        occupied = {m.pos for m in remaining}
        blocked = reserved | set(drops.values()) | occupied | {e.pos for e in w.enemies.values()}
        bids = {m.id: self._bids(w, m, searches[m.id], turns, blocked)
                for m in remaining if m.id not in drops and m.id not in self.ambush}
        targets = assign(bids)
        claims = []
        cache = {}
        remaining.sort(key=lambda m: (m.id not in drops, -m.coins,
                                       searches[m.id].home or 99999, m.id))
        for m in remaining:
            mid, s = m.id, searches[m.id]
            occupied.discard(m.pos)
            taken = reserved | occupied | {e.pos for e in w.enemies.values()}
            if mid in drops:
                taken.discard(drops[mid])
            intercept = self._intercept(w, m, s, taken) if mid in self.ambush else []
            if intercept:
                path, goal, role = intercept, intercept[-1], "INTERCEPT"
            elif mid in drops or mid in targets:
                goal = drops.get(mid) or targets[mid]
                path = reconstruct_idx_path(s.parents, m.pos, goal)
                role = "LOOT_STEAL" if mid in drops else "LOOT_FARM"
            else:
                path = self._center_probe(w, m, s, taken)
                if path:
                    role = "PROBE_CENTER"
                    goal = path[-1]
                elif (not m.coins and m.hp > 50 and s.home and s.home > 2 * m.speed
                      and turns > ceil(s.home / m.speed) + 12 and len(brain.scout_ids) < 3
                      and self.scout_steps.get(mid, 0) < 10 and not w.enemies):
                    path, goal = self._frontier(w, m, s, claims, cache, brain.blacklisted_goals, True)
                    if path:
                        self.scout_steps[mid] = self.scout_steps.get(mid, 0) + 1
                        brain.scout_ids.append(mid)
                        claims.append(goal)
                        role = "SCOUT_LOOT"
                if not path:
                    path = self._return(w, m, s, taken)
                    if path:
                        role = "EVAC_EXIT"
                        goal = path[-1]
                        brain.courier_ids.add(mid)
                if not path:
                    path, goal = self._frontier(w, m, s, claims, cache, brain.blacklisted_goals)
                    role = "FIND_EXIT"
                    claims.append(goal)
                    if not path:
                        path = self._break_out(w, m, s, taken)
                        if path:
                            goal, role = path[-1], "BREAK_OUT"
            path = self._finish(w, m, s, path, taken, role)
            reserved.add(path[-1] if path else m.pos)
            brain.mouse_goals[mid] = goal
            brain.mouse_roles[mid] = role
            if path:
                commands[mid] = {"id": mid, "path": [list(p) for p in path]}
                brain.last_paths[mid] = path

        brain.scout_id = next(iter(brain.scout_ids), None)
        self.last_goal = dict(brain.mouse_goals)
        payload["mice"] = list(commands.values())
        return payload
