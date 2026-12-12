from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable

from config import BALL_SPEED, CELL, DELTA_TO_DIR, DIRS, EXIT, OPPOSITE_DIR, SPAWN, TRAP_DISABLE_TURNS, WALL
from sim.mapgen import SimMap

TURN_SECONDS = 1.5


@dataclass
class SimMouse:
    id: str
    team: str
    x: int
    y: int
    facing: str = "up"
    hp: int = 100
    immunity_turns: int = 0
    dash_cooldown: int = 0
    in_spawn: bool = True
    spawn_turns: int = 0
    coins: int = 0
    stolen: int = 0
    cheese: int = 0
    boots: int = 0
    belt: int = 0
    armor: int = 0
    cap: int = 0
    walked: list[tuple[int, int]] = field(default_factory=list)
    alive: bool = True

    @property
    def pos(self) -> tuple[int, int]:
        return (self.x, self.y)

    @property
    def speed(self) -> int:
        return 8 + 2 * self.boots

    @property
    def max_coins(self) -> int:
        return 5 + 2 * self.belt

    @property
    def max_cheese(self) -> int:
        return 2 + 2 * self.belt

    @property
    def max_dash_range(self) -> int:
        return 11 + 2 * self.boots

    @property
    def boosted_dash_range(self) -> int:
        return 14 + 2 * self.boots


@dataclass
class SimBall:
    x: int
    y: int
    facing: str


@dataclass
class TeamStats:
    name: str
    score: int = 0
    kills: int = 0
    deaths: int = 0
    coins_evacuated: int = 0
    stolen_picked: int = 0
    stolen_evacuated: int = 0
    mice_evacuated: int = 0
    trap_hits: int = 0
    ball_deaths: int = 0
    distance: int = 0
    expedition_lost: int = 0
    respawn_timer: int = 0
    last_moves: list[dict[str, Any]] = field(default_factory=list)


def _dash_damage(attacker_facing: str, defender_facing: str) -> int:
    if attacker_facing == defender_facing:
        return 50
    if attacker_facing == OPPOSITE_DIR.get(defender_facing):
        return 20
    return 30


class DatsEscapeSimulator:
    """
    Local approximation of the eight DatsEscape resolution phases.
    1. Active stationary traps underfoot (hatch -50/cap, teleport r<=10)
    2. Spawn delay damage after 10 turns (-10 HP)
    3. Facing turns & cheese healing (+50 HP each)
    4. Attacking dashes (seenBy check, range 11+2*boots+3*boost, collision resolution, traps on path)
    5. Simultaneous dash hits (50/30/20, armor absorbs 1 hit, unique-max-damage kill credit)
    6. Recall (<= 2 alive mice)
    7. Normal moves (speed 8+2*boots, collision resolution, traps on path) + rolling balls (speed 6, -75/cap)
    8. Loot/bag pickup on end cell, center evacuation (+1 + 15*coins), expedition penalty, 5-turn respawn.
    """

    def __init__(
        self,
        sim_map: SimMap,
        agents: dict[str, Callable[[dict[str, Any], float], dict[str, Any]]],
        max_turns: int = 600,
        seed: int = 1,
    ) -> None:
        self.map = sim_map
        self.agents = agents
        self.max_turns = max_turns
        # Equivalent of the public /api/rounds schedule, independent of fog of war.
        for agent in agents.values():
            if hasattr(agent, "round_end_ts"):
                agent.round_end_ts = max_turns * TURN_SECONDS
        self.rng = random.Random(seed)
        self.turn_no = 0
        self.mouse_seq = 0

        self.teams: dict[str, TeamStats] = {name: TeamStats(name=name) for name in agents}
        self.mice: dict[str, SimMouse] = {}
        self.trap_disabled_until: dict[tuple[int, int], int] = {}
        self.balls: list[SimBall] = [SimBall(x, y, f) for x, y, f in sim_map.initial_balls]
        self.loot: dict[tuple[int, int, str], int] = dict(sim_map.initial_loot)
        self.bags: dict[tuple[int, int], dict[str, int]] = {}
        # Simulation telemetry only. Never expose ownership via build_arena_for_team.
        self.bag_owners: dict[tuple[int, int], list[str]] = {}

        # Spawn all teams at turn 0
        self._spawn_waiting_teams(initial=True)

    def _spawn_waiting_teams(self, initial: bool = False) -> None:
        occupied = {m.pos for m in self.mice.values()}
        rooms = list(self.map.spawn_rooms)
        self.rng.shuffle(rooms)
        for tname, ts in self.teams.items():
            alive = [m for m in self.mice.values() if m.team == tname]
            if alive:
                continue
            if not initial:
                if ts.respawn_timer > 0:
                    ts.respawn_timer -= 1
                    continue
            # Find an empty spawn room
            chosen_room = None
            for room in rooms:
                free = [p for p in room if p not in occupied]
                if len(free) >= 7:
                    chosen_room = free[:7]
                    break
            if chosen_room is None:
                # Fallback: any 7 free outer cells
                free_o = [p for p in self.map.outer_ring_cells if p not in occupied]
                if len(free_o) >= 7:
                    chosen_room = self.rng.sample(free_o, 7)
            if chosen_room is None:
                continue
            ts.expedition_lost = 0
            for px, py in chosen_room:
                self.mouse_seq += 1
                mid = f"{tname[:4]}_{self.mouse_seq:04d}"
                in_sp = self.map.cell(px, py) == SPAWN
                m = SimMouse(
                    id=mid, team=tname, x=px, y=py, facing="up",
                    in_spawn=in_sp, immunity_turns=0 if in_sp else 8,
                    walked=[(px, py)],
                )
                self.mice[mid] = m
                occupied.add((px, py))

    def _compute_mouse_fov(
        self,
        m: SimMouse,
        mouse_pos_map: dict[tuple[int, int], list[str]],
        max_range: int = 24,
    ) -> tuple[set[tuple[int, int]], set[tuple[int, int]], set[str]]:
        """
        Fast accurate 180-deg forward vision with wall & mouse occlusion + side-wall peek!
        Returns (visible_cells, visible_walls, seen_enemy_ids).
        """
        vis_cells: set[tuple[int, int]] = {m.pos}
        vis_walls: set[tuple[int, int]] = set()
        seen_enemies: set[str] = set()

        fx, fy = DIRS[m.facing]
        w, h = self.map.width, self.map.height
        grid = self.map.grid

        # Check origins: current cell + Fig. 2 wall-edge peek (1 step forward if adjacent side wall)
        origins = [(m.x, m.y)]
        # Side-wall peek
        nx1, ny1 = m.x + fx, m.y + fy
        if 0 <= nx1 < w and 0 <= ny1 < h and grid[ny1 * w + nx1] != WALL:
            px1, py1 = -fy, fx
            if (
                self.map.cell(m.x + px1, m.y + py1) == WALL
                or self.map.cell(m.x - px1, m.y - py1) == WALL
            ):
                origins.append((nx1, ny1))

        # Cast 37 rays across the 180-deg forward hemisphere (covers all cells cleanly up to max_range)
        base_ang = math.atan2(fy, fx)
        for ox, oy in origins:
            # Always see immediate 3-side neighbors in front/side
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx * fx + dy * fy < 0:
                        continue
                    tx, ty = ox + dx, oy + dy
                    if 0 <= tx < w and 0 <= ty < h:
                        ct = grid[ty * w + tx]
                        if ct == WALL:
                            vis_walls.add((tx, ty))
                        else:
                            vis_cells.add((tx, ty))
                            for oid in mouse_pos_map.get((tx, ty), ()):
                                if oid != m.id and self.mice[oid].team != m.team:
                                    seen_enemies.add(oid)

            for k in range(-18, 19):
                ang = base_ang + (k / 18.0) * (math.pi * 0.5)
                rx = math.cos(ang)
                ry = math.sin(ang)
                cx_f, cy_f = ox + 0.5, oy + 0.5
                last_cell = (ox, oy)
                for step in range(1, max_range + 1):
                    cx_f += rx
                    cy_f += ry
                    tx, ty = int(cx_f), int(cy_f)
                    if (tx, ty) == last_cell:
                        continue
                    last_cell = (tx, ty)
                    if not (0 <= tx < w and 0 <= ty < h):
                        break
                    if (tx - ox) * fx + (ty - oy) * fy < 0:
                        break
                    ct = grid[ty * w + tx]
                    if ct == WALL:
                        vis_walls.add((tx, ty))
                        break
                    vis_cells.add((tx, ty))
                    m_here = mouse_pos_map.get((tx, ty))
                    if m_here:
                        blocked_by_other = False
                        for oid in m_here:
                            if oid != m.id:
                                blocked_by_other = True
                                if self.mice[oid].team != m.team:
                                    seen_enemies.add(oid)
                        if blocked_by_other:
                            break
        return vis_cells, vis_walls, seen_enemies

    def build_arena_for_team(
        self,
        tname: str,
        mouse_pos_map: dict[tuple[int, int], list[str]],
    ) -> tuple[dict[str, Any], dict[str, set[str]]]:
        """Build exact GET /api/arena JSON payload for `tname` plus per-mouse seen_enemies map."""
        own_mice = [m for m in self.mice.values() if m.team == tname]
        team_cells: set[tuple[int, int]] = set()
        team_walls: set[tuple[int, int]] = set()
        enemy_seen_by: dict[str, set[str]] = {}
        mouse_sees_enemies: dict[str, set[str]] = {}

        for m in own_mice:
            vc, vw, se = self._compute_mouse_fov(m, mouse_pos_map)
            team_cells |= vc
            team_walls |= vw
            mouse_sees_enemies[m.id] = se
            for eid in sorted(se):
                enemy_seen_by.setdefault(eid, set()).add(m.id)

        evac_vis = [list(p) for p in team_cells if p in self.map.exit_cells]
        own_positions = {m.pos for m in own_mice}

        # Filter visible loot
        loot_lists: dict[str, list[list[int]]] = {
            "coins": [], "cheese": [], "boots": [], "belts": [], "armors": [], "caps": [],
        }
        kind_to_field = {
            "coin": "coins", "cheese": "cheese", "boots": "boots",
            "belt": "belts", "armor": "armors", "cap": "caps",
        }
        # Equipment is an unidentified bag until a mouse stands on it.
        bags_vis = []
        for (lx, ly, k), amt in self.loot.items():
            if amt > 0 and (lx, ly) in team_cells:
                if k in ("coin", "cheese"):
                    loot_lists[kind_to_field[k]].extend([[lx, ly]] * amt)
                else:
                    bag = {"position": [lx, ly]}
                    if (lx, ly) in own_positions:
                        bag[k] = amt
                    bags_vis.append(bag)

        for (bx, by), contents in self.bags.items():
            if (bx, by) in team_cells:
                if (bx, by) in own_positions:
                    b_entry = {"position": [bx, by], **contents}
                else:
                    b_entry = {"position": [bx, by], "coins": 0, "cheese": 0, "boots": 0, "belt": 0, "armor": 0, "cap": 0}
                bags_vis.append(b_entry)

        enemies_vis = []
        for eid, sby in enemy_seen_by.items():
            em = self.mice.get(eid)
            if em is None:
                continue
            enemies_vis.append({
                "id": em.id,
                "teamId": em.team,
                "position": [em.x, em.y],
                "facing": em.facing,
                "hp": em.hp,
                "speed": em.speed,
                "immunityTurns": em.immunity_turns,
                "dashCooldown": em.dash_cooldown,
                "pocket": {"coins": em.coins, "cheese": em.cheese},
                "equipment": {"boots": em.boots, "belt": em.belt, "armor": em.armor, "cap": em.cap},
                "seenBy": sorted(sby),
                "walked": [list(p) for p in em.walked[-4:]],
            })

        balls_vis = [
            {"type": "ball", "position": [b.x, b.y], "facing": b.facing, "active": True}
            for b in self.balls
            if (b.x, b.y) in team_cells
        ]

        mice_json = [
            {
                "id": m.id,
                "position": [m.x, m.y],
                "facing": m.facing,
                "hp": m.hp,
                "speed": m.speed,
                "immunityTurns": m.immunity_turns,
                "dashCooldown": m.dash_cooldown,
                "pocket": {"coins": m.coins, "cheese": m.cheese},
                "equipment": {"boots": m.boots, "belt": m.belt, "armor": m.armor, "cap": m.cap},
            }
            for m in own_mice
        ]

        arena: dict[str, Any] = {
            "roundId": self.map.map_id,
            "turnNo": self.turn_no,
            "nextTurnIn": TURN_SECONDS,
            "size": [self.map.width, self.map.height],
            "mice": mice_json,
            "cells": [list(p) for p in team_cells],
            "walls": [list(p) for p in team_walls],
            "enemy": enemies_vis,
            "moves": self.teams[tname].last_moves,
            "traps": balls_vis,
            "bags": bags_vis,
            **loot_lists,
        }
        if evac_vis:
            arena["evacuationCells"] = evac_vis
        return arena, mouse_sees_enemies

    def _is_trap_active(self, pos: tuple[int, int]) -> str | None:
        if pos in self.map.hatches:
            if self.turn_no >= self.trap_disabled_until.get(pos, 0):
                return "hatch"
        if pos in self.map.teleports:
            if self.turn_no >= self.trap_disabled_until.get(pos, 0):
                return "teleport"
        return None

    def _trigger_stationary_trap(self, m: SimMouse, pos: tuple[int, int], ttype: str) -> str:
        self.trap_disabled_until[pos] = self.turn_no + TRAP_DISABLE_TURNS
        self.teams[m.team].trap_hits += 1
        if ttype == "hatch":
            if m.cap > 0:
                m.cap = 0
                return "trap"
            m.hp -= 50
            if m.hp <= 0:
                m.alive = False
            return "trap"
        # teleport to random free passable cell within radius 10
        occupied = {om.pos for om in self.mice.values() if om.alive}
        cands = []
        for dy in range(-10, 11):
            for dx in range(-10, 11):
                if dx * dx + dy * dy <= 100 and (dx != 0 or dy != 0):
                    nx, ny = pos[0] + dx, pos[1] + dy
                    if self.map.cell(nx, ny) == CELL and (nx, ny) not in occupied:
                        cands.append((nx, ny))
        if cands:
            m.x, m.y = self.rng.choice(cands)
        return "teleport"

    def _drop_bag(self, m: SimMouse) -> None:
        if m.coins:
            self.bag_owners.setdefault(m.pos, []).extend([m.team] * m.coins)
        contents = {
            "coins": m.coins, "cheese": m.cheese,
            "boots": m.boots, "belt": m.belt, "armor": m.armor, "cap": m.cap,
        }
        if any(v > 0 for v in contents.values()):
            existing = self.bags.get(m.pos)
            if existing:
                for k, v in contents.items():
                    existing[k] = existing.get(k, 0) + v
            else:
                self.bags[m.pos] = contents

    def _kill_mouse(self, m: SimMouse, ball: bool = False) -> None:
        if not m.alive:
            return
        m.alive = False
        self._drop_bag(m)
        ts = self.teams[m.team]
        ts.deaths += 1
        ts.expedition_lost += 1
        if ball:
            ts.ball_deaths += 1

    def _resolve_collisions(
        self,
        moving: dict[str, list[tuple[int, int]]],
        standing: set[tuple[int, int]],
    ) -> dict[str, tuple[int, bool]]:
        """
        Official collision resolution:
        - Standing mice keep their cell.
        - Shortest remaining path wins; ties shorten all contenders by 1 step.
        Returns {mid: (final_steps, collided)}.
        """
        rem = {mid: len(path) for mid, path in moving.items()}
        collided = {mid: False for mid in moving}
        origins = {mid: self.mice[mid].pos for mid in moving}

        def end_cell(mid: str) -> tuple[int, int]:
            k = rem[mid]
            return origins[mid] if k == 0 else moving[mid][k - 1]

        for _ in range(30):
            by_cell: dict[tuple[int, int], list[str]] = {}
            for mid in moving:
                by_cell.setdefault(end_cell(mid), []).append(mid)
            changed = False
            to_shorten: set[str] = set()
            for cell, mids in by_cell.items():
                if cell in standing:
                    for mid in mids:
                        if rem[mid] > 0:
                            to_shorten.add(mid)
                elif len(mids) > 1:
                    min_r = min(rem[mid] for mid in mids)
                    shortest = [mid for mid in mids if rem[mid] == min_r]
                    if len(shortest) == 1:
                        winner = shortest[0]
                        for mid in mids:
                            if mid != winner and rem[mid] > 0:
                                to_shorten.add(mid)
                    else:
                        for mid in mids:
                            if rem[mid] > 0:
                                to_shorten.add(mid)
            if not to_shorten:
                break
            for mid in to_shorten:
                rem[mid] -= 1
                collided[mid] = True
                changed = True
            if not changed:
                break
        return {mid: (rem[mid], collided[mid]) for mid in moving}

    def step(self, record_team: str | None = None) -> dict[str, Any] | None:
        """Advance one full turn across all teams. Optionally return telemetry record for `record_team`."""
        # Build mouse position map for FOV
        mouse_pos_map: dict[tuple[int, int], list[str]] = {}
        for m in self.mice.values():
            mouse_pos_map.setdefault(m.pos, []).append(m.id)

        # Collect commands from all agents
        team_cmds: dict[str, dict[str, Any]] = {}
        team_seen_enemies: dict[str, dict[str, set[str]]] = {}
        recorded_arena: dict[str, Any] | None = None
        recorded_cmd: dict[str, Any] | None = None

        now_ts = float(self.turn_no) * TURN_SECONDS
        for tname, agent in self.agents.items():
            arena, m_sees = self.build_arena_for_team(tname, mouse_pos_map)
            team_seen_enemies[tname] = m_sees
            cmd = agent(arena, now_ts) or {}
            team_cmds[tname] = cmd
            if tname == record_team:
                recorded_arena = arena
                recorded_cmd = cmd

        # Prepare per-team move reports for next turn
        move_reports: dict[str, list[dict[str, Any]]] = {t: [] for t in self.teams}
        mouse_cmd: dict[str, dict[str, Any]] = {}
        team_recall: set[str] = set()
        for tname, cmd in team_cmds.items():
            if cmd.get("recall"):
                own_alive = [m for m in self.mice.values() if m.team == tname]
                if 1 <= len(own_alive) <= 2:
                    team_recall.add(tname)
                    continue
            for mc in cmd.get("mice") or []:
                mid = mc.get("id")
                if mid in self.mice and self.mice[mid].team == tname:
                    mouse_cmd[mid] = mc

        # STEP 1: Active stationary traps underfoot
        acted_early: set[str] = set()
        for m in list(self.mice.values()):
            if not m.alive:
                continue
            ttype = self._is_trap_active(m.pos)
            if ttype is not None:
                r = self._trigger_stationary_trap(m, m.pos, ttype)
                acted_early.add(m.id)
                if not m.alive:
                    self._drop_bag(m)
                    ts = self.teams[m.team]
                    ts.deaths += 1
                    ts.expedition_lost += 1
                move_reports[m.team].append({
                    "mouseId": m.id, "action": "move", "requested": 0, "steps": 0,
                    "completed": False, "reason": r, "alive": m.alive,
                    "position": [m.x, m.y], "facing": m.facing,
                })

        # STEP 2: Spawn delay damage after 10 turns
        for m in list(self.mice.values()):
            if not m.alive:
                continue
            if m.in_spawn:
                m.spawn_turns += 1
                if m.spawn_turns > 10:
                    m.hp -= 10
                    if m.hp <= 0:
                        self._kill_mouse(m)

        # STEP 3: Turn in place & cheese heal
        for mid, mc in mouse_cmd.items():
            m = self.mice.get(mid)
            if not m or not m.alive or mid in acted_early:
                continue
            if "heal" in mc and mc["heal"]:
                eat = min(int(mc["heal"]), m.cheese)
                if eat > 0 and m.hp < 100:
                    m.cheese -= eat
                    m.hp = min(100, m.hp + 50 * eat)
                acted_early.add(mid)
                move_reports[m.team].append({
                    "mouseId": mid, "action": "heal", "requested": eat, "steps": 0,
                    "completed": True, "alive": True, "position": [m.x, m.y], "facing": m.facing,
                })
            elif "facing" in mc and not mc.get("path") and "target" not in mc:
                f = mc["facing"]
                if f in DIRS:
                    m.facing = f
                acted_early.add(mid)
                move_reports[m.team].append({
                    "mouseId": mid, "action": "turn", "requested": 0, "steps": 0,
                    "completed": True, "alive": True, "position": [m.x, m.y], "facing": m.facing,
                })

        # STEP 4: Attacking dashes
        dash_paths: dict[str, list[tuple[int, int]]] = {}
        dash_targets: dict[str, str] = {}
        dash_meta: dict[str, tuple[int, str | None, bool]] = {}  # (req_steps, cut_reason, boost)

        for mid, mc in mouse_cmd.items():
            m = self.mice.get(mid)
            if not m or not m.alive or mid in acted_early or "target" not in mc:
                continue
            tid = mc.get("target")
            raw_path = mc.get("path") or []
            if m.dash_cooldown > 0 or not raw_path or tid not in team_seen_enemies[m.team].get(mid, set()):
                acted_early.add(mid)
                continue
            tm = self.mice.get(tid)
            if not tm or not tm.alive:
                acted_early.add(mid)
                continue
            boost = bool(mc.get("boost", False))
            if boost:
                if m.cheese < 1:
                    acted_early.add(mid)
                    move_reports[m.team].append({
                        "mouseId": mid, "action": "dash", "requested": len(raw_path) - 1, "steps": 0,
                        "completed": False, "reason": "noCheese", "alive": True,
                        "position": [m.x, m.y], "facing": m.facing,
                    })
                    continue
                m.cheese -= 1
            max_r = m.boosted_dash_range if boost else m.max_dash_range
            travel = [(int(p[0]), int(p[1])) for p in raw_path[:-1]]
            target_cell = (int(raw_path[-1][0]), int(raw_path[-1][1]))
            fx, fy = DIRS[m.facing]
            pre_expected = (target_cell[0] - fx, target_cell[1] - fy)
            end_travel = travel[-1] if travel else m.pos
            if len(travel) > max_r or target_cell != tm.pos or end_travel != pre_expected:
                acted_early.add(mid)
                move_reports[m.team].append({
                    "mouseId": mid, "action": "dash", "requested": len(travel), "steps": 0,
                    "completed": False, "reason": "invalid", "alive": True,
                    "position": [m.x, m.y], "facing": m.facing,
                })
                continue

            # Walk travel path checking walls/spawn/traps
            valid_steps: list[tuple[int, int]] = []
            cut_reason: str | None = None
            prev = m.pos
            for nxt in travel:
                if abs(nxt[0] - prev[0]) + abs(nxt[1] - prev[1]) != 1:
                    cut_reason = "invalid"
                    break
                ct = self.map.cell(*nxt)
                if ct == WALL:
                    cut_reason = "wall"
                    break
                if ct == SPAWN and not m.in_spawn:
                    cut_reason = "spawn"
                    break
                valid_steps.append(nxt)
                prev = nxt
                if self._is_trap_active(nxt) is not None:
                    cut_reason = "trap_pending"
                    break

            m.dash_cooldown = 4
            if m.immunity_turns > 0:
                m.immunity_turns = 0  # Immunity drops on first attack!
            acted_early.add(mid)
            dash_paths[mid] = valid_steps
            dash_targets[mid] = tid
            dash_meta[mid] = (len(travel), cut_reason, boost)

        # Resolve dash end-cell collisions (all non-dashing alive mice are standing on step 4!)
        standing_step4 = {m.pos for mid, m in self.mice.items() if m.alive and mid not in dash_paths}
        dash_res = self._resolve_collisions(dash_paths, standing_step4)

        pending_hits: dict[str, list[tuple[str, int]]] = {}  # target_id -> [(attacker_team, dmg)]
        for mid, (steps_done, collided) in dash_res.items():
            m = self.mice[mid]
            req_steps, cut_reason, _ = dash_meta[mid]
            path = dash_paths[mid]
            final_reason: str | None = None
            hit_ok = (not collided) and (cut_reason is None) and (steps_done == req_steps)

            # Execute steps and trigger any stationary trap reached
            for si in range(steps_done):
                nx, ny = path[si]
                m.x, m.y = nx, ny
                self.teams[m.team].distance += 1
                if m.in_spawn and self.map.cell(nx, ny) != SPAWN:
                    m.in_spawn = False
                ttype = self._is_trap_active((nx, ny))
                if ttype is not None:
                    final_reason = self._trigger_stationary_trap(m, (nx, ny), ttype)
                    hit_ok = False
                    if not m.alive:
                        self._drop_bag(m)
                        self.teams[m.team].deaths += 1
                        self.teams[m.team].expedition_lost += 1
                    break

            if final_reason is None:
                if collided:
                    final_reason = "collision"
                elif cut_reason and cut_reason != "trap_pending":
                    final_reason = cut_reason

            if hit_ok and m.alive:
                tid = dash_targets[mid]
                tm = self.mice.get(tid)
                if tm and tm.alive and tm.immunity_turns == 0:
                    dmg = _dash_damage(m.facing, tm.facing)
                    pending_hits.setdefault(tid, []).append((m.team, dmg))

            rep = {
                "mouseId": mid, "action": "dash", "requested": req_steps, "steps": steps_done,
                "completed": hit_ok, "alive": m.alive, "position": [m.x, m.y], "facing": m.facing,
            }
            if final_reason:
                rep["reason"] = final_reason
            move_reports[m.team].append(rep)

        # STEP 5: Apply simultaneous dash hits (armor absorbs 1 hit; unique max damage gets kill!)
        for tid, hits in pending_hits.items():
            tm = self.mice.get(tid)
            if not tm or not tm.alive:
                continue
            # Sort hits deterministic or shuffle for armor absorption
            team_dmg: dict[str, int] = {}
            total_dmg = 0
            for ateam, dmg in hits:
                if tm.armor > 0:
                    tm.armor = 0
                    continue
                total_dmg += dmg
                team_dmg[ateam] = team_dmg.get(ateam, 0) + dmg
            tm.hp -= total_dmg
            if tm.hp <= 0:
                self._kill_mouse(tm)
                if team_dmg:
                    max_d = max(team_dmg.values())
                    winners = [t for t, d in team_dmg.items() if d == max_d]
                    if len(winners) == 1:
                        wt = winners[0]
                        if wt != tm.team:
                            self.teams[wt].kills += 1
                            self.teams[wt].score += 1

        # STEP 6: Recall
        for tname in team_recall:
            own_alive = [m for m in list(self.mice.values()) if m.team == tname and m.alive]
            if 1 <= len(own_alive) <= 2:
                for m in own_alive:
                    m.alive = False
                    self.teams[tname].deaths += 1
                    self.teams[tname].expedition_lost += 1
                    move_reports[tname].append({
                        "mouseId": m.id, "action": "recall", "requested": 0, "steps": 0,
                        "completed": True, "reason": "recalled", "alive": False,
                        "position": [m.x, m.y], "facing": m.facing,
                    })

        # STEP 7: Normal moves + rolling balls
        move_paths: dict[str, list[tuple[int, int]]] = {}
        move_meta: dict[str, tuple[int, str | None]] = {}
        for mid, mc in mouse_cmd.items():
            m = self.mice.get(mid)
            if not m or not m.alive or mid in acted_early:
                continue
            raw_path = mc.get("path") or []
            if not raw_path:
                continue
            if len(raw_path) > m.speed:
                move_reports[m.team].append({
                    "mouseId": mid, "action": "move", "requested": len(raw_path), "steps": 0,
                    "completed": False, "reason": "invalid", "alive": True,
                    "position": [m.x, m.y], "facing": m.facing,
                })
                continue
            valid: list[tuple[int, int]] = []
            cut_reason = None
            prev = m.pos
            for p in raw_path:
                nxt = (int(p[0]), int(p[1]))
                if abs(nxt[0] - prev[0]) + abs(nxt[1] - prev[1]) != 1:
                    cut_reason = "invalid"
                    break
                ct = self.map.cell(*nxt)
                if ct == WALL:
                    cut_reason = "wall"
                    break
                if ct == SPAWN and not m.in_spawn:
                    cut_reason = "spawn"
                    break
                valid.append(nxt)
                prev = nxt
                if self._is_trap_active(nxt) is not None:
                    cut_reason = "trap_pending"
                    break
            if cut_reason == "invalid":
                move_reports[m.team].append({
                    "mouseId": mid, "action": "move", "requested": len(raw_path), "steps": 0,
                    "completed": False, "reason": "invalid", "alive": True,
                    "position": [m.x, m.y], "facing": m.facing,
                })
                continue
            move_paths[mid] = valid
            move_meta[mid] = (len(raw_path), cut_reason)

        # Report dead mice that tried to move on step 7
        for mid, mc in mouse_cmd.items():
            m = self.mice.get(mid)
            if m and (not m.alive) and mid not in acted_early and mc.get("path"):
                move_reports[m.team].append({
                    "mouseId": mid, "action": "move", "requested": len(mc["path"]), "steps": 0,
                    "completed": False, "reason": "dead", "alive": False,
                    "position": [m.x, m.y], "facing": m.facing,
                })

        standing_step7 = {m.pos for mid, m in self.mice.items() if m.alive and mid not in move_paths}
        move_res = self._resolve_collisions(move_paths, standing_step7)

        mouse_step_traces: dict[str, list[tuple[int, int]]] = {
            mid: [m.pos] for mid, m in self.mice.items() if m.alive
        }
        move_rep_by_id: dict[str, dict[str, Any]] = {}

        for mid, (steps_done, collided) in move_res.items():
            m = self.mice[mid]
            req_steps, cut_reason = move_meta[mid]
            path = move_paths[mid]
            final_reason = None
            trace = [m.pos]
            for si in range(steps_done):
                nx, ny = path[si]
                dx, dy = nx - m.x, ny - m.y
                m.facing = DELTA_TO_DIR.get((dx, dy), m.facing)
                m.x, m.y = nx, ny
                trace.append((nx, ny))
                m.walked.append((nx, ny))
                if len(m.walked) > 4:
                    m.walked.pop(0)
                self.teams[m.team].distance += 1
                if m.in_spawn and self.map.cell(nx, ny) != SPAWN:
                    m.in_spawn = False
                    m.immunity_turns = 8
                ttype = self._is_trap_active((nx, ny))
                if ttype is not None:
                    final_reason = self._trigger_stationary_trap(m, (nx, ny), ttype)
                    if not m.alive:
                        self._drop_bag(m)
                        self.teams[m.team].deaths += 1
                        self.teams[m.team].expedition_lost += 1
                    break
            mouse_step_traces[mid] = trace
            if final_reason is None:
                if collided:
                    final_reason = "collision"
                elif cut_reason and cut_reason != "trap_pending":
                    final_reason = cut_reason
            rep = {
                "mouseId": mid, "action": "move", "requested": req_steps, "steps": steps_done,
                "completed": (final_reason is None and steps_done == req_steps),
                "alive": m.alive, "position": [m.x, m.y], "facing": m.facing,
            }
            if final_reason:
                rep["reason"] = final_reason
            move_reports[m.team].append(rep)
            move_rep_by_id[mid] = rep

        # Advance rolling balls (speed 6 with wall bounce) and check path intersections
        for b in self.balls:
            b_cells = {(b.x, b.y)}
            b_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
            for _ in range(BALL_SPEED):
                dx, dy = DIRS[b.facing]
                nx, ny = b.x + dx, b.y + dy
                if self.map.cell(nx, ny) == WALL:
                    b.facing = OPPOSITE_DIR[b.facing]
                    dx, dy = DIRS[b.facing]
                    nx, ny = b.x + dx, b.y + dy
                    if self.map.cell(nx, ny) == WALL:
                        break
                b_edges.add(((b.x, b.y), (nx, ny)))
                b_edges.add(((nx, ny), (b.x, b.y)))
                b.x, b.y = nx, ny
                b_cells.add((nx, ny))
            for mid, trace in mouse_step_traces.items():
                m = self.mice.get(mid)
                if not m or not m.alive:
                    continue
                hit = any(p in b_cells for p in trace) or any(
                    (a, b2) in b_edges for a, b2 in zip(trace, trace[1:])
                )
                if hit:
                    self.teams[m.team].trap_hits += 1
                    if m.cap > 0:
                        m.cap = 0
                    else:
                        m.hp -= 75
                        if m.hp <= 0:
                            self._kill_mouse(m, ball=True)
                            if mid in move_rep_by_id:
                                move_rep_by_id[mid]["alive"] = False
                                move_rep_by_id[mid]["reason"] = "trap"

        # STEP 8: Loot/bag pickup, evacuation, expedition penalty, timers, respawn
        for m in list(self.mice.values()):
            if not m.alive:
                continue
            px, py = m.pos
            # Pick up ground loot
            for kind in ("boots", "armor", "belt", "cap", "cheese", "coin"):
                key = (px, py, kind)
                amt = self.loot.get(key, 0)
                if amt <= 0:
                    continue
                if kind == "boots" and m.boots == 0:
                    m.boots = 1; self.loot[key] = amt - 1
                elif kind == "armor" and m.armor == 0:
                    m.armor = 1; self.loot[key] = amt - 1
                elif kind == "belt" and m.belt == 0:
                    m.belt = 1; self.loot[key] = amt - 1
                elif kind == "cap" and m.cap == 0:
                    m.cap = 1; self.loot[key] = amt - 1
                elif kind == "cheese" and m.cheese < m.max_cheese:
                    take = min(amt, m.max_cheese - m.cheese)
                    m.cheese += take; self.loot[key] = amt - take
                elif kind == "coin" and m.coins < m.max_coins:
                    take = min(amt, m.max_coins - m.coins)
                    m.coins += take; self.loot[key] = amt - take
                if self.loot.get(key, 0) <= 0:
                    self.loot.pop(key, None)

            # Pick up from death bag
            bag = self.bags.get((px, py))
            if bag:
                if bag.get("boots", 0) > 0 and m.boots == 0:
                    m.boots = 1; bag["boots"] -= 1
                if bag.get("armor", 0) > 0 and m.armor == 0:
                    m.armor = 1; bag["armor"] -= 1
                if bag.get("belt", 0) > 0 and m.belt == 0:
                    m.belt = 1; bag["belt"] -= 1
                if bag.get("cap", 0) > 0 and m.cap == 0:
                    m.cap = 1; bag["cap"] -= 1
                if bag.get("cheese", 0) > 0 and m.cheese < m.max_cheese:
                    take = min(bag["cheese"], m.max_cheese - m.cheese)
                    m.cheese += take; bag["cheese"] -= take
                if bag.get("coins", 0) > 0 and m.coins < m.max_coins:
                    take = min(bag["coins"], m.max_coins - m.coins)
                    owners = self.bag_owners.get(m.pos, [])
                    stolen = sum(team != m.team for team in owners[:take])
                    self.teams[m.team].stolen_picked += stolen
                    m.stolen += stolen
                    del owners[:take]
                    if not owners:
                        self.bag_owners.pop(m.pos, None)
                    m.coins += take; bag["coins"] -= take
                if not any(v > 0 for v in bag.values()):
                    del self.bags[(px, py)]

            # Center evacuation
            if (px, py) in self.map.exit_cells:
                ts = self.teams[m.team]
                ts.score += 1 + 15 * m.coins
                ts.coins_evacuated += m.coins
                ts.stolen_evacuated += m.stolen
                ts.mice_evacuated += 1
                m.alive = False
                if m.id in move_rep_by_id:
                    move_rep_by_id[m.id]["evacuated"] = True
                    move_rep_by_id[m.id]["reason"] = "evacuated"

        # Remove dead/evacuated mice & check expedition completion penalties
        prev_team_alive = {t: False for t in self.teams}
        for m in self.mice.values():
            prev_team_alive[m.team] = True

        self.mice = {mid: m for mid, m in self.mice.items() if m.alive}

        for tname, ts in self.teams.items():
            ts.last_moves = move_reports[tname]
            alive_now = [m for m in self.mice.values() if m.team == tname]
            for m in alive_now:
                if m.dash_cooldown > 0:
                    m.dash_cooldown -= 1
                if m.immunity_turns > 0:
                    m.immunity_turns -= 1
            if prev_team_alive[tname] and not alive_now:
                if ts.expedition_lost > 0:
                    pen = math.ceil(ts.score * 0.005 * ts.expedition_lost)
                    ts.score = max(0, ts.score - pen)
                ts.expedition_lost = 0
                ts.respawn_timer = 5

        self.turn_no += 1
        self._spawn_waiting_teams(initial=False)

        if record_team and recorded_arena is not None:
            return {
                "turnNo": self.turn_no - 1,
                "score": self.teams[record_team].score,
                "kills": self.teams[record_team].kills,
                "deaths": self.teams[record_team].deaths,
                "coinsEvacuated": self.teams[record_team].coins_evacuated,
                "ownMice": recorded_arena.get("mice", []),
                "enemyCount": len(recorded_arena.get("enemy", [])),
                "moves": recorded_arena.get("moves", []),
                "command": recorded_cmd,
            }
        return None

    def finalize_end_of_round(self) -> list[TeamStats]:
        """Apply end-of-round penalty for already-lost mice in unfinished expeditions and rank teams."""
        for ts in self.teams.values():
            if ts.expedition_lost > 0:
                pen = math.ceil(ts.score * 0.005 * ts.expedition_lost)
                ts.score = max(0, ts.score - pen)
                ts.expedition_lost = 0
        return sorted(
            self.teams.values(),
            key=lambda s: (s.score, s.kills, -s.deaths, -s.distance),
            reverse=True,
        )
