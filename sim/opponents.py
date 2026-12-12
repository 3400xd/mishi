from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

from brain import SquadBrain
from config import CELL, DELTA_TO_DIR, DIRS, EXIT, OPPOSITE_DIR, SPAWN, WALL
from world import WorldState

NEIGHBORS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _dash_dmg(af: str, df: str) -> int:
    if af == df:
        return 50
    if af == OPPOSITE_DIR.get(df):
        return 20
    return 30


@dataclass
class CombatProfile:
    name: str
    ring_dir: int = 1  # +1 CW, -1 CCW
    focus_fire: bool = True
    pincer: bool = False
    defend_turn: bool = True
    cd_kite: bool = True
    boost_kill: bool = True
    kite_hp: int = 45
    heal_hp: int = 55
    recall_at: int = 2
    aggression: float = 0.9
    loot_gear: bool = True


class RealSquadWrapper:
    """Wraps our real production WorldState + SquadBrain for zero-cheat simulation."""

    def __init__(self, mode: str = "wolfpack") -> None:
        self.world = WorldState()
        self.brain = SquadBrain(mode=mode)
        self.round_end_ts: float | None = None

    def __call__(self, arena: dict[str, Any], now_ts: float) -> dict[str, Any]:
        rid = str(arena.get("roundId", ""))
        if self.world.round_id != rid:
            self.world = WorldState(round_id=rid)
            self.brain.reset(rid)
        self.world.round_end_ts = self.round_end_ts
        self.world.update(arena, now_ts)
        return self.brain.decide(self.world, now_ts)


class TopCombatOpponent:
    """
    Fast, ruthless rival combat squad modeled directly after real top leaderboard teams
    (vertolet, barabashki, Unicorn, Hydra, Yozhiki, Ustritsy, Bilig, RapiraCloud, etc.).
    """

    def __init__(self, profile: CombatProfile) -> None:
        self.p = profile
        self.known: dict[tuple[int, int], int] = {}
        self.spawns: set[tuple[int, int]] = set()
        self.left_spawn: dict[str, bool] = {}
        self.last_paths: dict[str, list[tuple[int, int]]] = {}
        self.cx = 120.0
        self.cy = 120.0
        self.R = 120.5

    def _bfs(self, start: tuple[int, int], allow_spawn: bool, max_nodes: int = 140) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], tuple[int, int]]]:
        dist = {start: 0}
        parent: dict[tuple[int, int], tuple[int, int]] = {}
        q = deque([start])
        known = self.known
        spawns = self.spawns
        while q and len(dist) < max_nodes:
            x, y = q.popleft()
            nd = dist[(x, y)] + 1
            for dx, dy in NEIGHBORS:
                np = (x + dx, y + dy)
                if np in dist:
                    continue
                ct = known.get(np, WALL)
                if ct == WALL:
                    continue
                if not allow_spawn and np in spawns:
                    continue
                dist[np] = nd
                parent[np] = (x, y)
                q.append(np)
        return dist, parent

    @staticmethod
    def _reconstruct(parent: dict[tuple[int, int], tuple[int, int]], start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
        if goal == start or goal not in parent:
            return []
        out = []
        cur = goal
        while cur != start:
            out.append(cur)
            cur = parent[cur]
        out.reverse()
        return out

    def _dash_path(self, start: tuple[int, int], pre: tuple[int, int], max_r: int, allow_spawn: bool) -> list[tuple[int, int]] | None:
        if start == pre:
            return []
        if abs(start[0] - pre[0]) + abs(start[1] - pre[1]) > max_r:
            return None
        if self.known.get(pre, WALL) == WALL:
            return None
        dist = {start: 0}
        parent: dict[tuple[int, int], tuple[int, int]] = {}
        q = deque([start])
        while q:
            x, y = q.popleft()
            d = dist[(x, y)]
            if d >= max_r:
                continue
            for dx, dy in NEIGHBORS:
                np = (x + dx, y + dy)
                if np in dist:
                    continue
                if self.known.get(np, WALL) == WALL:
                    continue
                if not allow_spawn and np in self.spawns:
                    continue
                dist[np] = d + 1
                parent[np] = (x, y)
                if np == pre:
                    return self._reconstruct(parent, start, pre)
                q.append(np)
        return None

    def __call__(self, arena: dict[str, Any], now_ts: float) -> dict[str, Any]:
        sz = arena.get("size")
        if sz:
            self.cx, self.cy = (sz[0] - 1) / 2.0, (sz[1] - 1) / 2.0
            self.R = min(sz[0], sz[1]) / 2.0

        for c in arena.get("cells") or []:
            p = (int(c[0]), int(c[1]))
            if p not in self.spawns:
                self.known[p] = CELL
        for w in arena.get("walls") or []:
            self.known[(int(w[0]), int(w[1]))] = WALL

        # Learn spawn walls from moves
        for mv in arena.get("moves") or []:
            if mv.get("reason") == "spawn":
                pp = self.last_paths.get(mv.get("mouseId", ""))
                st = int(mv.get("steps", 0))
                if pp and st < len(pp):
                    self.spawns.add(pp[st])

        mice = arena.get("mice") or []
        if not mice:
            return {"roundId": arena["roundId"], "turnNo": arena["turnNo"], "mice": []}

        for m in mice:
            mid = m["id"]
            pos = (int(m["position"][0]), int(m["position"][1]))
            if mid not in self.left_spawn:
                self.left_spawn[mid] = m.get("immunityTurns", 0) > 0
                if not self.left_spawn[mid]:
                    self.spawns.add(pos)
            elif not self.left_spawn[mid]:
                if m.get("immunityTurns", 0) > 0 or math.hypot(pos[0] - self.cx, pos[1] - self.cy) < self.R - 3.5:
                    self.left_spawn[mid] = True
                else:
                    self.spawns.add(pos)

        enemies = arena.get("enemy") or []
        # Recall if down to recall_at and low hp
        if len(mice) <= self.p.recall_at and arena["turnNo"] < 520:
            if len(mice) == 1 or sum(m["hp"] for m in mice) <= 100:
                if not any(e["hp"] <= 50 and e.get("immunityTurns", 0) == 0 for e in enemies):
                    return {"roundId": arena["roundId"], "turnNo": arena["turnNo"], "recall": True, "mice": []}

        cmds: dict[str, dict[str, Any]] = {}
        new_paths: dict[str, list[tuple[int, int]]] = {}
        reserved: set[tuple[int, int]] = set()
        own_pos = {m["id"]: (int(m["position"][0]), int(m["position"][1])) for m in mice}
        enemy_pos = {(int(e["position"][0]), int(e["position"][1])) for e in enemies}

        # Threat assessment
        threats: dict[str, tuple[int, int, str]] = {}
        for m in mice:
            if m.get("immunityTurns", 0) > 0:
                continue
            mx, my = own_pos[m["id"]]
            inc = set()
            for e in enemies:
                if e.get("dashCooldown", 0) > 0:
                    continue
                efx, efy = DIRS[e["facing"]]
                ex, ey = int(e["position"][0]), int(e["position"][1])
                if (mx - ex) * efx + (my - ey) * efy < 0:
                    continue
                md = abs(ex - (mx - efx)) + abs(ey - (my - efy))
                er = (11 if e["pocket"]["cheese"] >= 1 else 8) + 2 * e["equipment"]["boots"]
                if md <= er:
                    inc.add(e["facing"])
            if inc:
                dmgs = {f: sum(_dash_dmg(d, f) for d in inc) for f in DIRS}
                best_f = min(DIRS, key=lambda f: (dmgs[f], f != m["facing"]))
                threats[m["id"]] = (dmgs[m["facing"]], dmgs[best_f], best_f)

        # 1. Heal / Defend turn
        for m in mice:
            mid = m["id"]
            ch = m["pocket"]["cheese"]
            if ch >= 1 and m["hp"] <= self.p.heal_hp:
                cmds[mid] = {"id": mid, "heal": 1}
                reserved.add(own_pos[mid])
                continue
            if self.p.defend_turn and mid in threats and m["equipment"]["armor"] == 0:
                max_d, front_d, best_f = threats[mid]
                if (max_d >= m["hp"] and front_d < m["hp"]) or (m["dashCooldown"] > 0 and max_d >= 50 and max_d - front_d >= 30):
                    if best_f != m["facing"]:
                        cmds[mid] = {"id": mid, "facing": best_f}
                        reserved.add(own_pos[mid])
                        continue

        # 2. Coordinated dashes (Pass 1 executions, Pass 2 openers)
        used_dash: set[str] = set()
        dash_stops: set[tuple[int, int]] = set(reserved)
        sorted_en = sorted(
            [e for e in enemies if e.get("immunityTurns", 0) == 0],
            key=lambda e: (1 if (e["hp"] <= 50 and e["equipment"]["armor"] == 0) else 0, -e["hp"]),
            reverse=True,
        )
        killed: set[str] = set()
        for pass_no in (1, 2):
            for e in sorted_en:
                if e["id"] in killed:
                    continue
                ex, ey = int(e["position"][0]), int(e["position"][1])
                sby = set(e.get("seenBy") or [])
                opts = []
                for m in mice:
                    mid = m["id"]
                    if mid in cmds or mid in used_dash or m["dashCooldown"] > 0 or mid not in sby:
                        continue
                    fx, fy = DIRS[m["facing"]]
                    pre = (ex - fx, ey - fy)
                    if pre in dash_stops:
                        continue
                    if any(pos == pre and oid != mid for oid, pos in own_pos.items()):
                        continue
                    if pre in enemy_pos and pre != (ex, ey):
                        continue
                    base_r = m["speed"] + 3
                    max_r = (base_r + 3) if (self.p.boost_kill and m["pocket"]["cheese"] >= 1 and pass_no == 1) else base_r
                    dp = self._dash_path(own_pos[mid], pre, max_r, not self.left_spawn.get(mid, True))
                    if dp is None:
                        continue
                    dmg = _dash_dmg(m["facing"], e["facing"])
                    opts.append((dmg, len(dp) > base_r, mid, pre, dp))
                if not opts:
                    continue
                opts.sort(key=lambda x: (-x[0], 1 if x[1] else 0))
                chosen = []
                loc_stops: set[tuple[int, int]] = set()
                armor = e["equipment"]["armor"]
                dmg_sum = 0
                for o in opts:
                    if o[3] in loc_stops:
                        continue
                    chosen.append(o)
                    loc_stops.add(o[3])
                    if len(chosen) > armor:
                        dmg_sum = sum(sorted(c[0] for c in chosen)[armor:])
                    if dmg_sum >= e["hp"]:
                        break
                if pass_no == 1:
                    if dmg_sum >= e["hp"]:
                        for dmg, boost, mid, pre, dp in chosen:
                            c_obj: dict[str, Any] = {"id": mid, "target": e["id"], "path": [list(p) for p in dp] + [[ex, ey]]}
                            if boost:
                                c_obj["boost"] = True
                            cmds[mid] = c_obj
                            new_paths[mid] = dp
                            used_dash.add(mid)
                            dash_stops.add(pre)
                        killed.add(e["id"])
                else:
                    for dmg, boost, mid, pre, dp in chosen:
                        if boost or mid in used_dash or pre in dash_stops:
                            continue
                        if dmg >= 50 or (dmg >= 30 and self.p.aggression >= 0.8):
                            cmds[mid] = {"id": mid, "target": e["id"], "path": [list(p) for p in dp] + [[ex, ey]]}
                            new_paths[mid] = dp
                            used_dash.add(mid)
                            dash_stops.add(pre)

        reserved |= dash_stops

        # Pick shared hunt target
        target_e = None
        if enemies:
            mx_avg = sum(p[0] for p in own_pos.values()) / len(own_pos)
            my_avg = sum(p[1] for p in own_pos.values()) / len(own_pos)
            cand_e = [
                e for e in enemies
                if e.get("immunityTurns", 0) <= 1
                and math.hypot(e["position"][0] - self.cx, e["position"][1] - self.cy) >= self.R - 22.0
                and abs(e["position"][0] - mx_avg) + abs(e["position"][1] - my_avg) <= 40
            ]
            if cand_e:
                target_e = min(cand_e, key=lambda e: (e["hp"], abs(e["position"][0] - mx_avg) + abs(e["position"][1] - my_avg)))

        # Loot targets on ring
        loot_cells: list[tuple[int, int, float]] = []
        if self.p.loot_gear:
            for field_name, val in (("boots", 250), ("armors", 220), ("cheese", 160), ("caps", 100), ("belts", 90)):
                for item in arena.get(field_name) or []:
                    loot_cells.append((int(item[0]), int(item[1]), float(val)))
            for bag in arena.get("bags") or []:
                p = bag["position"]
                loot_cells.append((int(p[0]), int(p[1]), 170.0))

        taken_facings: set[str] = set()
        # 3. Movement for remaining mice
        for idx_m, m in enumerate(mice):
            mid = m["id"]
            if mid in cmds:
                continue
            pos = own_pos[mid]
            in_sp = not self.left_spawn.get(mid, True)
            dist, parent = self._bfs(pos, allow_spawn=in_sp, max_nodes=120)
            spd = m["speed"]

            # Escape spawn
            if in_sp:
                outs = [p for p, d in dist.items() if 0 < d <= spd and p not in self.spawns and p not in reserved]
                if outs:
                    best_o = min(outs, key=lambda p: math.hypot(p[0] - self.cx, p[1] - self.cy))
                    path = self._reconstruct(parent, pos, best_o)[:spd]
                    cmds[mid] = {"id": mid, "path": [list(p) for p in path]}
                    new_paths[mid] = path
                    reserved.add(path[-1])
                    continue
                # Turn inward
                dx, dy = self.cx - pos[0], self.cy - pos[1]
                fd = ("right" if dx > 0 else "left") if abs(dx) >= abs(dy) else ("down" if dy > 0 else "up")
                cmds[mid] = {"id": mid, "facing": fd}
                reserved.add(pos)
                continue

            # Kite if wounded or on CD near armed enemy
            if (m["hp"] <= self.p.kite_hp and m["equipment"]["armor"] == 0) and enemies:
                close_e = [e for e in enemies if e["dashCooldown"] <= 1 and abs(e["position"][0] - pos[0]) + abs(e["position"][1] - pos[1]) <= 12]
                if close_e:
                    cands = [p for p, d in dist.items() if 0 < d <= spd and p not in reserved and math.hypot(p[0] - self.cx, p[1] - self.cy) >= self.R - 18.0]
                    if cands:
                        best_k = max(cands, key=lambda p: min(abs(e["position"][0] - p[0]) + abs(e["position"][1] - p[1]) for e in close_e))
                        path = self._reconstruct(parent, pos, best_k)[:spd]
                        cmds[mid] = {"id": mid, "path": [list(p) for p in path]}
                        new_paths[mid] = path
                        reserved.add(path[-1])
                        continue

            # Nearby high-value loot
            if loot_cells:
                best_l = None
                best_ls = 18.0
                for lx, ly, lv in loot_cells:
                    ld = dist.get((lx, ly))
                    if ld and ld <= 10 and (lx, ly) not in reserved:
                        sc = lv / (ld + 1.5)
                        if sc > best_ls:
                            best_ls = sc
                            best_l = (lx, ly)
                if best_l is not None:
                    path = self._reconstruct(parent, pos, best_l)[:spd]
                    if path and path[-1] not in reserved:
                        cmds[mid] = {"id": mid, "path": [list(p) for p in path]}
                        new_paths[mid] = path
                        reserved.add(path[-1])
                        continue

            # Hunt target_e
            if target_e is not None:
                ex, ey = int(target_e["position"][0]), int(target_e["position"][1])
                ideal_d = 9.0 if (self.p.cd_kite and m["dashCooldown"] > 0 and target_e["dashCooldown"] == 0 and m["equipment"]["armor"] == 0) else 3.5
                cands = [p for p, d in dist.items() if 0 < d <= spd and p not in reserved and math.hypot(p[0] - self.cx, p[1] - self.cy) >= self.R - 20.0]
                if cands:
                    best_p = None
                    best_sc = -1e9
                    best_f = None
                    for p in cands:
                        prev = parent[p]
                        ef = DELTA_TO_DIR.get((p[0] - prev[0], p[1] - prev[1]), m["facing"])
                        md = abs(ex - p[0]) + abs(ey - p[1])
                        fdx, fdy = DIRS[ef]
                        in_cone = ((ex - p[0]) * fdx + (ey - p[1]) * fdy) >= 0
                        p_bonus = 0.0
                        if self.p.pincer:
                            p_bonus = (35.0 if ef == target_e["facing"] else 24.0) if ef not in taken_facings else -15.0
                        elif ef == target_e["facing"]:
                            p_bonus = 20.0
                        sc = -abs(md - ideal_d) * 6.0 + (25.0 if in_cone else -25.0) + p_bonus
                        if sc > best_sc:
                            best_sc = sc
                            best_p = p
                            best_f = ef
                    if best_p is not None:
                        path = self._reconstruct(parent, pos, best_p)[:spd]
                        if path:
                            if best_f:
                                taken_facings.add(best_f)
                            cmds[mid] = {"id": mid, "path": [list(p) for p in path]}
                            new_paths[mid] = path
                            reserved.add(path[-1])
                            continue

            # Ring patrol along ring_dir
            ang = math.atan2(pos[1] - self.cy, pos[0] - self.cx) + 0.14 * self.p.ring_dir
            rl = self.R - 4.5 - (idx_m % 5) * 1.0
            wx, wy = self.cx + rl * math.cos(ang), self.cy + rl * math.sin(ang)
            cands = [p for p, d in dist.items() if 0 < d <= spd and p not in reserved]
            if cands:
                best_p = min(cands, key=lambda p: math.hypot(p[0] - wx, p[1] - wy))
                path = self._reconstruct(parent, pos, best_p)[:spd]
                if path:
                    cmds[mid] = {"id": mid, "path": [list(p) for p in path]}
                    new_paths[mid] = path
                    reserved.add(path[-1])
                    continue
            cmds[mid] = {"id": mid}
            reserved.add(pos)

        self.last_paths = new_paths
        return {"roundId": arena["roundId"], "turnNo": arena["turnNo"], "mice": list(cmds.values())}


class CoinRushOpponent:
    """
    Specialized coin-evacuator rival (modeled after AntiFixies, Shrimp Storm, Chat DJBT):
    avoids outer-ring fights, collects belt/cap/cheese/coins, dives inward to center, evacuates!
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.known: dict[tuple[int, int], int] = {}
        self.visited: dict[tuple[int, int], int] = {}
        self.spawns: set[tuple[int, int]] = set()
        self.exits: set[tuple[int, int]] = set()
        self.left_spawn: dict[str, bool] = {}
        self.cx = 120.0
        self.cy = 120.0
        self.R = 120.5

    def __call__(self, arena: dict[str, Any], now_ts: float) -> dict[str, Any]:
        sz = arena.get("size")
        if sz:
            self.cx, self.cy = (sz[0] - 1) / 2.0, (sz[1] - 1) / 2.0
            self.R = min(sz[0], sz[1]) / 2.0
        for c in arena.get("cells") or []:
            p = (int(c[0]), int(c[1]))
            if p not in self.spawns:
                self.known[p] = CELL
        for w in arena.get("walls") or []:
            self.known[(int(w[0]), int(w[1]))] = WALL
        for ex in arena.get("evacuationCells") or []:
            p = (int(ex[0]), int(ex[1]))
            self.exits.add(p)
            self.known[p] = EXIT

        mice = arena.get("mice") or []
        if not mice:
            return {"roundId": arena["roundId"], "turnNo": arena["turnNo"], "mice": []}

        coins_vis = {(int(c[0]), int(c[1])) for c in (arena.get("coins") or [])}
        gear_vis = set()
        for f in ("belts", "caps", "boots", "cheese"):
            for it in arena.get(f) or []:
                gear_vis.add((int(it[0]), int(it[1])))

        cmds = []
        reserved: set[tuple[int, int]] = set()
        for m in mice:
            mid = m["id"]
            pos = (int(m["position"][0]), int(m["position"][1]))
            self.visited[pos] = self.visited.get(pos, 0) + 1
            if mid not in self.left_spawn:
                self.left_spawn[mid] = m.get("immunityTurns", 0) > 0
                if not self.left_spawn[mid]:
                    self.spawns.add(pos)
            elif not self.left_spawn[mid]:
                if m.get("immunityTurns", 0) > 0 or math.hypot(pos[0] - self.cx, pos[1] - self.cy) < self.R - 3.5:
                    self.left_spawn[mid] = True
                else:
                    self.spawns.add(pos)

            if m["pocket"]["cheese"] >= 1 and m["hp"] <= 60:
                cmds.append({"id": mid, "heal": 1})
                reserved.add(pos)
                continue

            in_sp = not self.left_spawn.get(mid, True)
            # Local BFS
            dist = {pos: 0}
            parent: dict[tuple[int, int], tuple[int, int]] = {}
            q = deque([pos])
            while q and len(dist) < 220:
                x, y = q.popleft()
                nd = dist[(x, y)] + 1
                for dx, dy in NEIGHBORS:
                    np = (x + dx, y + dy)
                    if np in dist or self.known.get(np, WALL) == WALL:
                        continue
                    if not in_sp and np in self.spawns:
                        continue
                    dist[np] = nd
                    parent[np] = (x, y)
                    q.append(np)

            spd = m["speed"]
            goal = None
            # Evacuate if holding >= 4 coins and exit known
            if self.exits and m["pocket"]["coins"] >= 4:
                reach_ex = [p for p in self.exits if p in dist and p not in reserved]
                if reach_ex:
                    goal = min(reach_ex, key=lambda p: dist[p])
            # Pick up nearby coins / gear if not full
            if goal is None and m["pocket"]["coins"] < (5 + 2 * m["equipment"]["belt"]):
                c_reach = [p for p in coins_vis | gear_vis if p in dist and 0 < dist[p] <= 12 and p not in reserved]
                if c_reach:
                    goal = min(c_reach, key=lambda p: dist[p])
            # Dive toward center (prefer unvisited deeper cells)
            if goal is None:
                cands = [p for p, d in dist.items() if d > 0 and p not in reserved]
                if cands:
                    goal = min(
                        cands,
                        key=lambda p: math.hypot(p[0] - self.cx, p[1] - self.cy) + self.visited.get(p, 0) * 8.0,
                    )
            if goal is not None and goal in parent:
                path = []
                cur = goal
                while cur != pos:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                path = path[:spd]
                while path and path[-1] in reserved:
                    path.pop()
                if path:
                    cmds.append({"id": mid, "path": [list(p) for p in path]})
                    reserved.add(path[-1])
                    continue
            cmds.append({"id": mid})
            reserved.add(pos)

        return {"roundId": arena["roundId"], "turnNo": arena["turnNo"], "mice": cmds}


def build_realistic_lobby(our_mode: str = "wolfpack") -> dict[str, Any]:
    """
    14-team realistic tournament lobby modeled after the actual DatsEscape test leaderboard:
    - Our team: `sthudel` (real production SquadBrain!)
    - 10 combat squads matching vertolet, barabashki, Unicorn, Hydra, Yozhiki, Ustritsy, Bilig, RapiraCloud, Sreda, Kuznetsov
    - 3 coin-rush / hybrid squads matching ShrimpStorm, AntiFixies, ChatDJBT
    """
    agents: dict[str, Any] = {
        "sthudel": RealSquadWrapper(mode=our_mode),
        "vertolet": TopCombatOpponent(CombatProfile("vertolet", ring_dir=-1, pincer=True, defend_turn=True, cd_kite=True, boost_kill=True, kite_hp=50, heal_hp=60, recall_at=1, aggression=0.85)),
        "barabashki": TopCombatOpponent(CombatProfile("barabashki", ring_dir=1, pincer=True, defend_turn=True, cd_kite=True, boost_kill=True, kite_hp=45, heal_hp=55, recall_at=2, aggression=1.0)),
        "Ustritsy": TopCombatOpponent(CombatProfile("Ustritsy", ring_dir=-1, pincer=True, defend_turn=True, cd_kite=True, boost_kill=True, kite_hp=55, heal_hp=65, recall_at=1, aggression=0.70)),
        "Unicorn": TopCombatOpponent(CombatProfile("Unicorn", ring_dir=1, pincer=False, defend_turn=True, cd_kite=False, boost_kill=True, kite_hp=30, heal_hp=50, recall_at=2, aggression=1.0)),
        "Hydra": TopCombatOpponent(CombatProfile("Hydra", ring_dir=-1, pincer=False, defend_turn=True, cd_kite=False, boost_kill=True, kite_hp=35, heal_hp=50, recall_at=2, aggression=0.95)),
        "Yozhiki": TopCombatOpponent(CombatProfile("Yozhiki", ring_dir=1, pincer=True, defend_turn=True, cd_kite=False, boost_kill=True, kite_hp=40, heal_hp=55, recall_at=2, aggression=0.95)),
        "Bilig": TopCombatOpponent(CombatProfile("Bilig", ring_dir=-1, pincer=True, defend_turn=True, cd_kite=True, boost_kill=True, kite_hp=45, heal_hp=55, recall_at=2, aggression=0.90)),
        "RapiraCloud": TopCombatOpponent(CombatProfile("RapiraCloud", ring_dir=1, pincer=False, defend_turn=True, cd_kite=True, boost_kill=False, kite_hp=45, heal_hp=55, recall_at=2, aggression=0.85)),
        "Sreda": TopCombatOpponent(CombatProfile("Sreda", ring_dir=-1, pincer=False, defend_turn=False, cd_kite=False, boost_kill=False, kite_hp=30, heal_hp=50, recall_at=2, aggression=0.85)),
        "Kuznetsov": TopCombatOpponent(CombatProfile("Kuznetsov", ring_dir=1, pincer=False, defend_turn=True, cd_kite=False, boost_kill=True, kite_hp=35, heal_hp=50, recall_at=2, aggression=0.90)),
        "ShrimpStorm": CoinRushOpponent("ShrimpStorm"),
        "AntiFixies": CoinRushOpponent("AntiFixies"),
        "ChatDJBT": CoinRushOpponent("ChatDJBT"),
    }
    return agents
