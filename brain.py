from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any
from escort import Escort, choose_escort
from heist import Heist

from config import (
    CELL,
    DELTA_TO_DIR,
    DIR_LIST,
    DIRS,
    EXIT,
    OPPOSITE_DIR,
    SPAWN,
    UNKNOWN,
    WALL,
)
from pathfinding import (
    NEIGHBORS,
    find_dash_path,
    full_known_bfs,
    reconstruct_idx_path,
)
from world import EnemyState, GRID_SIZE, LootItem, MouseState, STRIDE, WorldState

ESCORT_MIN_COINS = 2

PERP_DIRS = {
    "up": ("left", "right"),
    "down": ("right", "left"),
    "left": ("down", "up"),
    "right": ("up", "down"),
}


@dataclass
class DashOption:
    mouse_id: str
    enemy_id: str
    path: list[tuple[int, int]]  # includes enemy cell at end
    stop_cell: tuple[int, int]
    boost: bool
    raw_damage: int
    steps: int


class SquadBrain:
    """
    v12 Championship Engine for DatsEscape:
    - Two-Wing Abreast Wolf Pack (Wing Alpha: 3 mice CW, Wing Beta: 2 mice CCW):
      * Covers 2x the outer ring (~10,000+ cells/round, zero empty-sector downtime, pincer ambushes!).
      * Lateral lane separation prevents teammates from blocking each other's 180-deg `seenBy` LOS
        and completely eliminates `reserved_ends` 0-step traffic jams!
      * Direct 1..speed end-cell optimizer evaluates exact `end_facing`, clear LOS, next-turn
        backstab alignment, and enemy velocity prediction (`e.walked`) so mice AIM WHILE MOVING
        at full speed (5-7 cells/turn)!
      * Lethal-phase unique-max-damage kill-stealing + safe wounded backstabs + crippled recall!
    """

    def __init__(self, mode: str = "wolfpack") -> None:
        self.mode = mode
        self.heist = Heist() if mode == "heist" else None
        self.last_paths: dict[str, list[tuple[int, int]]] = {}
        self.last_dash_targets: dict[str, tuple[str, tuple[int, int]]] = {}
        self.mouse_goals: dict[str, tuple[int, int]] = {}
        self.mouse_roles: dict[str, str] = {}
        self.mouse_pos_hist: dict[str, list[tuple[int, int]]] = {}
        self.blacklisted_goals: dict[tuple[int, int], int] = {}
        self.courier_ids: set[str] = set()
        self.scout_id: str | None = None
        self.scout_ids: list[str] = []
        self.scout_wait_turns: dict[str, int] = {}
        self.stuck_scouts: dict[str, int] = {}
        self.escort: Escort | None = None
        self.delivery_routes: dict[str, list[tuple[int, int]]] = {}
        self.patrol_dir: int = 1
        self.empty_patrol_turns: int = 0
        self.enemy_flow_cw: float = 0.0
        self.last_dir_flip_turn: int = -100
        self.round_id: str = ""

    def reset(self, round_id: str) -> None:
        self.round_id = round_id
        if self.heist is not None:
            self.heist = Heist()
        self.last_paths.clear()
        self.last_dash_targets.clear()
        self.mouse_goals.clear()
        self.mouse_roles.clear()
        self.mouse_pos_hist.clear()
        self.blacklisted_goals.clear()
        self.courier_ids.clear()
        self.scout_id = None
        self.scout_ids.clear()
        self.scout_wait_turns.clear()
        self.stuck_scouts.clear()
        self.escort = None
        self.delivery_routes.clear()
        self.patrol_dir = 1
        self.empty_patrol_turns = 0
        self.enemy_flow_cw = 0.0
        self.last_dir_flip_turn = -100

    def process_feedback(self, world: WorldState) -> None:
        if self.last_dash_targets:
            counted_enemies: set[str] = set()
            for mid, (eid, epos) in self.last_dash_targets.items():
                if eid in counted_enemies:
                    continue
                if eid not in world.enemies and epos in world.visible_cells:
                    counted_enemies.add(eid)
                    world.estimated_kills += 1
                    world.estimated_score += 1
            self.last_dash_targets.clear()

        for mv in world.last_moves:
            mid = mv.get("mouseId", "")
            reason = mv.get("reason", "")
            steps_done = int(mv.get("steps", 0))
            prev_path = self.last_paths.get(mid)
            if prev_path:
                for px, py in prev_path[:steps_done]:
                    if world.in_bounds(px, py):
                        idx = py * STRIDE + px
                        if world.visited[idx] < 250:
                            world.visited[idx] += 2
                        world.mark_cleared(px, py, radius=1)
            if reason == "spawn" and prev_path and steps_done < len(prev_path):
                bx, by = prev_path[steps_done]
                world.mark_spawn_wall(bx, by)
            elif reason == "wall" and prev_path and steps_done < len(prev_path):
                bx, by = prev_path[steps_done]
                world._set_cell(bx, by, WALL)
            elif reason == "teleport":
                # Teleport entrance is the cell stepped onto (prev_path[steps_done-1]),
                # or the previous position if steps_done == 0 (reactivated underfoot).
                tpos: tuple[int, int] | None = None
                if steps_done > 0 and prev_path and steps_done <= len(prev_path):
                    tpos = prev_path[steps_done - 1]
                elif steps_done == 0 and mid in world.prev_mice:
                    tpos = world.prev_mice[mid].pos
                if tpos is not None:
                    world.record_trap(tpos[0], tpos[1], "teleport", world.turn_no - 1)
            elif reason == "trap":
                # Hatch or rolling ball hit. Record stationary hatch if not a known ball sweep cell.
                pos_raw = mv.get("position")
                tpos = None
                if pos_raw and len(pos_raw) == 2:
                    tpos = (int(pos_raw[0]), int(pos_raw[1]))
                elif steps_done > 0 and prev_path and steps_done <= len(prev_path):
                    tpos = prev_path[steps_done - 1]
                if tpos is not None and tpos not in world.prev_ball_danger_cells:
                    world.record_trap(tpos[0], tpos[1], "hatch", world.turn_no - 1)

        for mid, m in world.mice.items():
            hist = self.mouse_pos_hist.setdefault(mid, [])
            hist.append(m.pos)
            if len(hist) > 4:
                hist.pop(0)
            if len(hist) == 4:
                xs = [p[0] for p in hist]
                ys = [p[1] for p in hist]
                if max(xs) - min(xs) <= 3 and max(ys) - min(ys) <= 3:
                    g = self.mouse_goals.pop(mid, None)
                    if g is not None:
                        self.blacklisted_goals[g] = world.turn_no + 35
                        world.mark_cleared(g[0], g[1], radius=2)
                    hist.clear()

        if world.turn_no % 15 == 0:
            expired = [g for g, t in self.blacklisted_goals.items() if world.turn_no >= t]
            for g in expired:
                del self.blacklisted_goals[g]

    def decide(self, world: WorldState, now_ts: float) -> dict[str, Any]:
        if world.round_id != self.round_id:
            self.reset(world.round_id)

        self.process_feedback(world)
        if self.heist is not None:
            return self.heist.decide(self, world, world.turns_left(now_ts))

        previous_guard = self.escort.guard.id if self.escort else None
        self.escort = None
        if not world.mice:
            return {"roundId": world.round_id, "turnNo": world.turn_no, "mice": []}

        turns_left = world.turns_left(now_ts)
        self._evac_decisions = {}

        if self._should_recall(world, turns_left):
            self.last_paths.clear()
            for mid in world.mice:
                self.mouse_roles[mid] = "RECALL"
            return {
                "roundId": world.round_id,
                "turnNo": world.turn_no,
                "recall": True,
                "mice": [],
            }

        commands: dict[str, dict[str, Any]] = {}
        reserved_dash_ends: set[tuple[int, int]] = set()
        reserved_move_ends: set[tuple[int, int]] = set()
        claimed_loot: set[tuple[int, int, str]] = set()
        claimed_frontiers: list[tuple[int, int]] = []
        new_last_paths: dict[str, list[tuple[int, int]]] = {}
        self._turn_hunt_facings: dict[str, set[str]] = {}

        all_stable = sorted(world.mice.values(), key=lambda m: m.id)
        threats = self._assess_enemy_threats(world)
        if self.mode == "adaptive":
            self.courier_ids = self._select_couriers(world, turns_left, threats)
            self.scout_ids = self._select_scouts(world, turns_left, threats)
            self.scout_id = self.scout_ids[0] if self.scout_ids else None
            self._evac_decisions.update((m.id, m.id in self.courier_ids) for m in all_stable)
        scout_set = set(self.scout_ids)
        carriers = {m.id for m in all_stable if self._should_evacuate(world, m, turns_left)}
        if self.mode == "wolfpack":
            # Keep all 5 mice in the combat phalanx; only a loaded carrier delivering
            # coins (known exit, or full pocket 5-7 coins!) peels off to cash out!
            if len(carriers) > 1 and not world.exit_cells:
                best_carrier = max(carriers, key=lambda cid: (world.mice[cid].coins, world.mice[cid].hp, cid))
                carriers = {best_carrier}
            hunter_list = [m for m in all_stable if m.id not in carriers]
            if world.exit_cells and carriers:
                self.delivery_routes.clear()
                for cid in carriers:
                    cm = world.mice[cid]
                    if cm.coins >= ESCORT_MIN_COINS:
                        dists, parents = full_known_bfs(world, cm.pos, allow_spawn=False,
                                                        avoid_balls=True, avoid_traps=True)
                        best_ex = min(
                            (pos for pos in world.exit_cells if pos[1] * STRIDE + pos[0] in dists),
                            key=lambda pos: dists[pos[1] * STRIDE + pos[0]],
                            default=None,
                        )
                        if best_ex is not None:
                            self.delivery_routes[cid] = reconstruct_idx_path(parents, cm.pos, best_ex)
        else:
            eligible = [m for m in all_stable if m.id not in carriers and m.id not in scout_set]
            hunter_list = eligible[:-1] if self.mode == "hybrid" and len(eligible) == 5 and not world.exit_cells else eligible

        # Flip patrol direction only after 24 consecutive empty turns (no 10-turn ping-pong!).
        if world.enemies:
            self.empty_patrol_turns = 0
        else:
            self.empty_patrol_turns += 1
            if (
                self.mode == "wolfpack"
                and self.empty_patrol_turns >= 24
                and world.turn_no - self.last_dir_flip_turn >= 35
            ):
                self.patrol_dir = -self.patrol_dir
                self.empty_patrol_turns = 0
                self.last_dir_flip_turn = world.turn_no

        # Keep ALL 5 hunters together in ONE unified 5-lane abreast phalanx!
        wing_of: dict[str, int] = {}
        lane_of: dict[str, int] = {}
        active_dir = self.patrol_dir if self.mode == "wolfpack" else 1
        for i, hm in enumerate(hunter_list):
            wing_of[hm.id] = active_dir
            lane_of[hm.id] = i

        hunter_ids = set(wing_of.keys())
        diver_ids = {m.id for m in all_stable if m.id not in hunter_ids}

        # 1. Threat assessment + Coordinated 1-turn executions & Wolf-Pack chain-dashes!
        # Reserve survival actions before planning offensive dashes.

        # A mouse that cannot survive the ball should leave its path if possible.
        for mid, m in world.mice.items():
            if m.cap or m.hp > 75 or m.pos not in world.ball_danger_cells:
                continue
            dodge = self._find_ball_dodge(world, m, reserved_move_ends)
            if dodge:
                commands[mid] = {"id": mid, "path": [list(pos) for pos in dodge]}
                new_last_paths[mid] = dodge
                reserved_move_ends.add(dodge[-1])
                self.mouse_roles[mid] = "DODGE_BALL"

        # 2. Pre-dash survival: Emergency HEAL or DEFEND_TURN (both execute BEFORE enemy dashes!)
        for mid, m in world.mice.items():
            if mid in commands:
                continue
            threat_info = threats.get(mid)
            exploring = mid in scout_set or mid in carriers
            if m.cheese >= 1 and (m.hp <= 55 or (exploring and not m.cap and m.hp <= 75)):
                danger_now = threat_info is not None and threat_info["max_dmg"] >= m.hp
                spare_cheese_topup = m.cheese >= 2 and m.hp <= 55
                if danger_now or m.hp <= 50 or spare_cheese_topup or (exploring and not m.cap and m.hp <= 75):
                    eat = 2 if (m.cheese >= 2 and m.hp <= 30 and danger_now) else 1
                    commands[mid] = {"id": mid, "heal": eat}
                    reserved_move_ends.add(m.pos)
                    self.mouse_roles[mid] = "HEAL"
                    continue

            if threat_info is not None and m.armor == 0 and m.immunity_turns == 0:
                lethal_save = threat_info["max_dmg"] >= m.hp and threat_info["front_dmg"] < m.hp
                # Only do non-lethal CD damage-mitigation turn against ACTUALLY VISIBLE armed enemies
                # (don't freeze healthy 100-HP mice in place for stale 1-turn-old blind-spot ghosts!).
                cd_mitigate = (
                    m.dash_cooldown > 0
                    and threat_info.get("visible_max_dmg", 0) >= 50
                    and (threat_info["visible_max_dmg"] - threat_info.get("visible_front_dmg", 0)) >= 30
                )
                if lethal_save or cd_mitigate:
                    face_dir = threat_info["face_dir"] if lethal_save else threat_info.get("visible_face_dir", threat_info["face_dir"])
                    if face_dir and face_dir != m.facing:
                        commands[mid] = {"id": mid, "facing": face_dir}
                        reserved_move_ends.add(m.pos)
                        self.mouse_roles[mid] = "DEFEND_TURN"
                        continue

        # 3. Emergency rolling-ball dodge (1st turn sweep + proactive 2nd-turn corridor exit when <=75 HP!)
        corridor_cells = getattr(world, "ball_corridor_cells", set())
        for mid, m in world.mice.items():
            if mid in commands:
                continue
            in_ball_danger = m.pos in world.ball_danger_cells or (m.hp <= 75 and m.pos in corridor_cells)
            if m.cap == 0 and in_ball_danger:
                dodge = self._find_ball_dodge(world, m, reserved_move_ends)
                if dodge:
                    commands[mid] = {"id": mid, "path": [[p[0], p[1]] for p in dodge]}
                    new_last_paths[mid] = dodge
                    reserved_move_ends.add(dodge[-1])
                    self.mouse_roles[mid] = "DODGE_BALL"

        if self.mode in ("adaptive", "wolfpack") and world.enemies and self.delivery_routes:
            occupied = {m.pos for m in all_stable}
            for mid in sorted(carriers, key=lambda i: (-world.mice[i].coins, i)):
                route = self.delivery_routes.get(mid)
                if not route:
                    continue
                mouse = world.mice[mid]
                if mid in commands:
                    path = new_last_paths.get(mid, [])
                else:
                    path = self._finalize_turn_path(world, mouse, route,
                                                    reserved_move_ends | (occupied - {mouse.pos}), False)
                end = path[-1] if path else mouse.pos
                self.escort = choose_escort(world, mouse, end, route,
                                            carriers | set(commands), previous_guard)
                if self.escort is None:
                    continue
                if mid not in commands:
                    commands[mid] = {"id": mid, "path": [list(cell) for cell in path]}
                    new_last_paths[mid] = path
                    self.mouse_roles[mid] = "EVAC_EXIT" if path else "EVAC_WAIT"
                reserved_move_ends.add(end)
                guard = self.escort.guard.id
                hunter_ids.discard(guard)
                wing_of.pop(guard, None)
                break

        protected = carriers | set(commands)
        if self.mode != "wolfpack":
            protected.update(m.id for m in world.mice.values() if m.coins >= 2)
        protected.update(scout_set)
        reserved_dash_ends.update(reserved_move_ends)
        dash_cmds = self._plan_dashes(world, threats, hunter_ids, reserved_dash_ends, protected)
        for mid, cmd in dash_cmds.items():
            commands[mid] = cmd
            # Record dash travel path (all steps before enemy target cell) so process_feedback
            # learns hidden spawn walls, walls, hatches, and teleports hit during dashes!
            raw_path = cmd.get("path") or []
            if len(raw_path) >= 2:
                new_last_paths[mid] = [(int(p[0]), int(p[1])) for p in raw_path[:-1]]
            self.mouse_roles[mid] = "ESCORT_DASH" if self.escort and mid == self.escort.guard.id else "DASH_KILL"
        reserved_move_ends.update(reserved_dash_ends)
        if self.escort and self.escort.guard.id not in commands:
            guard = self.escort.guard
            occupied = {m.pos for m in all_stable if m.id != guard.id}
            occupied.update(enemy.pos for enemy in world.enemies.values())
            cmd, path = self.escort.cover_move(world, occupied | reserved_move_ends)
            commands[guard.id] = cmd
            new_last_paths[guard.id] = path
            reserved_move_ends.add(path[-1] if path else guard.pos)
            self.mouse_roles[guard.id] = "ESCORT_COVER"

        # 4. Per-wing shared targets & anchors!
        frontiers = self._extract_frontiers(world) if diver_ids else []
        alpha_ids = {mid for mid, w in wing_of.items() if w == 1}
        beta_ids = {mid for mid, w in wing_of.items() if w == -1}
        wing_targets = {
            1: self._select_wing_hunt_target(world, alpha_ids),
            -1: self._select_wing_hunt_target(world, beta_ids),
        }
        wing_anchors = {
            1: self._compute_wing_anchor(world, alpha_ids),
            -1: self._compute_wing_anchor(world, beta_ids),
        }

        remaining = [m for mid, m in world.mice.items() if mid not in commands]
        # Wounded mice (hp <= 60) plan FIRST for life-saving cheese/armor & safe kite tiles;
        # among healthy hunters, front-most mice (closest to pack_target, or furthest along patrol_dir)
        # plan FIRST so trailing mice don't slam into them or steal front surround angles!
        alpha_t = wing_targets.get(active_dir)
        cx_s, cy_s = world.center_x, world.center_y
        anchor_s = wing_anchors.get(active_dir, (cx_s, cy_s))
        anchor_ang_s = math.atan2(anchor_s[1] - cy_s, anchor_s[0] - cx_s)

        def _front_order_key(m: MouseState) -> float:
            if alpha_t is not None:
                return float(abs(m.x - alpha_t.x) + abs(m.y - alpha_t.y))
            ang = math.atan2(m.y - cy_s, m.x - cx_s)
            da = (ang - anchor_ang_s + math.pi) % (2.0 * math.pi) - math.pi
            return -(da * active_dir)

        remaining.sort(
            key=lambda m: (
                0 if self._is_in_spawn(world, m) else 1,
                0 if self._should_evacuate(world, m, turns_left) else 1,
                0 if m.id in scout_set else 1,
                0 if m.hp <= 60 else 1,
                _front_order_key(m) if self.mode == "wolfpack" else float(m.hp),
                m.hp,
                m.id,
            )
        )

        # 5. Plan full-graph BFS movement for each remaining mouse
        pending_positions = Counter(m.pos for m in remaining) if self.mode == "adaptive" else Counter()
        for m in remaining:
            if self.mode == "adaptive":
                pending_positions[m.pos] -= 1
                if not pending_positions[m.pos]:
                    del pending_positions[m.pos]
            is_hunter = (m.id in hunter_ids) and (not self._should_evacuate(world, m, turns_left))
            w_dir = wing_of.get(m.id, 1)
            cmd, path_used, role = self._plan_mouse_move(
                world=world,
                m=m,
                turns_left=turns_left,
                is_diver=(m.id in diver_ids),
                is_hunter=is_hunter,
                wing_dir=w_dir,
                lane_idx=lane_of.get(m.id, 0),
                pack_target=wing_targets.get(w_dir),
                pack_anchor=wing_anchors.get(w_dir, (world.center_x, world.center_y)),
                frontiers=frontiers,
                reserved_ends=reserved_move_ends | pending_positions.keys(),
                claimed_loot=claimed_loot,
                claimed_frontiers=claimed_frontiers,
            )
            commands[m.id] = cmd
            self.mouse_roles[m.id] = role
            if path_used:
                new_last_paths[m.id] = path_used
                reserved_move_ends.add(path_used[-1])
            else:
                reserved_move_ends.add(m.pos)

        self.last_paths = new_last_paths

        return {
            "roundId": world.round_id,
            "turnNo": world.turn_no,
            "mice": list(commands.values()),
        }

    def _is_in_spawn(self, world: WorldState, m: MouseState) -> bool:
        return not world.mouse_left_spawn.get(m.id, True)

    def _select_scouts(self, world: WorldState, turns_left: int,
                       threats: dict[str, dict[str, Any]]) -> list[str]:
        """
        Variant 2: 3 cautious hunters + 2 coordinated divers.
        - Before exit is found: send up to 2 divers (leaving >= 3 hunters on outer ring).
        - Preserve any diver already deep inside the maze (dist < radius - 25) even after
          a hatch hit or squad losses so inward tunneling progress is never wasted!
        - Once exit is mapped: at most 1 scout only if visible coins lie near center.
        """
        if self.courier_ids or turns_left < 100:
            return []
        if world.exit_cells and not any(
            (item.kind == "coin" or (item.bag_contents or {}).get("coins", 0) > 0)
            and world.dist_to_center(item.x, item.y) <= 40
            for item in world.loot.values()
        ):
            return []

        turn_no = getattr(world, "turn_no", 0)
        radius = getattr(world, "radius_est", 0.0)
        max_scouts = 1 if world.exit_cells else 2

        # Keep eligible existing scouts (prioritizing those already deep inside the maze).
        prev_order = list(self.scout_ids)
        if self.scout_id and self.scout_id not in prev_order:
            prev_order.insert(0, self.scout_id)

        chosen: list[str] = []
        for sid in prev_order:
            if len(chosen) >= max_scouts:
                break
            cur = world.mice.get(sid)
            if cur is None or self.stuck_scouts.get(sid, 0) > turn_no:
                continue
            deep_inside = radius > 30.0 and world.dist_to_center(cur.x, cur.y) < radius - 18.0
            if deep_inside:
                chosen.append(sid)
            elif sid not in threats and (cur.hp > 75 or cur.cap or cur.cheese):
                chosen.append(sid)

        # Launch additional diver(s) while keeping at least 3 hunters together on the outer ring!
        while len(chosen) < max_scouts and len(world.mice) - len(chosen) >= 4:
            candidates = [
                m for m in world.mice.values()
                if m.id not in chosen
                and not self._is_in_spawn(world, m)
                and m.id not in threats
                and self.stuck_scouts.get(m.id, 0) <= turn_no
                and m.hp >= 75 and (m.hp > 75 or m.cap or m.cheese)
                and world.dist_to_center(m.x, m.y) * 1.8 / max(1, m.speed) + 50 < turns_left
            ]
            if not candidates:
                break
            best = max(candidates, key=lambda m: (
                bool(m.cap), bool(getattr(m, "belt", 0)), m.coins, getattr(m, "boots", 0),
                m.hp, -world.dist_to_center(m.x, m.y), m.id,
            ))
            chosen.append(best.id)
            self.scout_wait_turns.pop(best.id, None)

        return chosen

    def _select_scout(self, world: WorldState, turns_left: int,
                      threats: dict[str, dict[str, Any]]) -> str | None:
        scouts = self._select_scouts(world, turns_left, threats)
        return scouts[0] if scouts else None

    def _select_couriers(self, world: WorldState, turns_left: int,
                         threats: dict[str, dict[str, Any]]) -> set[str]:
        self.delivery_routes.clear()
        candidates = []
        late_deliveries: set[str] = set()
        for m in world.mice.values():
            if self._is_in_spawn(world, m) or not m.coins:
                continue
            committed = m.id in self.courier_ids
            last_loaded_mouse = len(world.mice) == 1 and m.coins >= 4
            if not world.exit_cells and m.coins < 4 and not committed:
                continue
            distances, parents = full_known_bfs(world, m.pos, allow_spawn=False,
                                           avoid_balls=True, avoid_traps=True)
            known_distance = min((distances.get(y * STRIDE + x, math.inf)
                                  for x, y in world.exit_cells), default=math.inf)
            speed = max(1, m.speed)
            if math.isfinite(known_distance):
                travel_turns = math.ceil(known_distance / speed)
                if travel_turns > turns_left:
                    continue
                if m.coins >= ESCORT_MIN_COINS:
                    goal = min(pos for pos in world.exit_cells
                               if distances.get(pos[1] * STRIDE + pos[0]) == known_distance)
                    self.delivery_routes[m.id] = reconstruct_idx_path(parents, m.pos, goal)
                if travel_turns + 15 >= turns_left:
                    late_deliveries.add(m.id)
                    continue
                wounded = m.hp <= 50 and not m.cheese
                # Cash a partial load if the known trip earns at least one
                # gross point per turn for this mouse alone.
                if not (committed or m.coins >= 4 or travel_turns <= 1 + 15 * m.coins or wounded):
                    continue
            else:
                if len(world.mice) < 5 and not committed and not last_loaded_mouse and (m.coins < 4 or (m.hp <= 50 and not (m.cap or m.cheese))):
                    continue
                depth = world.dist_to_center(m.x, m.y)
                travel_turns = math.ceil(depth * 1.8 / speed)
                if travel_turns + 25 >= turns_left:
                    continue
                if not (committed or last_loaded_mouse) and not any(
                    0 < d <= 4 * speed and world.dist_to_center(idx % STRIDE, idx // STRIDE) <= depth - 8
                    for idx, d in distances.items()
                ):
                    continue
            if not committed and m.id in threats and not (m.coins >= ESCORT_MIN_COINS and math.isfinite(known_distance)):
                continue
            value_per_turn = (15 * m.coins + 1) / max(1, travel_turns)
            escort_eligible = m.coins >= ESCORT_MIN_COINS and math.isfinite(known_distance)
            candidates.append((escort_eligible, committed, math.isfinite(known_distance),
                               value_per_turn, m.id))
        if late_deliveries:
            return late_deliveries
        return {max(candidates)[-1]} if candidates else set()

    def _should_evacuate(self, world: WorldState, m: MouseState, turns_left: int) -> bool:
        cache = getattr(self, "_evac_decisions", None)
        if cache is None:
            cache = self._evac_decisions = {}
        if m.id not in cache:
            cache[m.id] = self._compute_evacuation(world, m, turns_left)
        return cache[m.id]

    def _compute_evacuation(self, world: WorldState, m: MouseState, turns_left: int) -> bool:
        if self.mode == "wolfpack":
            if m.coins <= 0 or not world.exit_cells:
                return False
            if m.coins >= 4 or turns_left <= 20:
                return True
            if any(abs(m.x - x) + abs(m.y - y) <= m.speed for x, y in world.exit_cells):
                return True
            dist_idx, _ = full_known_bfs(
                world, m.pos, allow_spawn=self._is_in_spawn(world, m),
                avoid_balls=True, avoid_traps=(m.cap == 0),
            )
            dists = [dist_idx[y * STRIDE + x] for x, y in world.exit_cells if y * STRIDE + x in dist_idx]
            if dists:
                travel_turns = math.ceil(min(dists) / max(1, m.speed))
                if travel_turns + 15 >= turns_left:
                    return True
                if m.coins >= 2 and travel_turns <= 25:
                    return True
            return False
        if m.coins <= 0:
            return bool(world.exit_cells) and (len(world.mice) <= 2 or turns_left <= 35)
        if m.coins >= min(4, m.max_coins):
            return True
        dist_idx, _ = full_known_bfs(
            world, m.pos, allow_spawn=self._is_in_spawn(world, m),
            avoid_balls=True, avoid_traps=(m.cap == 0)
        )
        distances = [dist_idx[y * STRIDE + x] for x, y in world.exit_cells
                     if y * STRIDE + x in dist_idx]
        distance = min(distances) if distances else world.dist_to_center(m.x, m.y) * 1.8
        travel_turns = math.ceil(distance / max(1, m.speed))
        if travel_turns + 15 >= turns_left:
            return True
        if m.hp <= 50 and m.cheese == 0:
            return True
        if m.coins >= 3 and travel_turns <= 25:
            return True
        dist_c = world.dist_to_center(m.x, m.y)
        est_turns = (dist_c * 1.55) / max(1, m.speed)
        if est_turns + 22 >= turns_left:
            return True
        if m.coins >= m.max_coins - 1 and dist_c < 200:
            return True
        if m.coins >= 3 and dist_c < 110:
            return True
        return False

    def _should_recall(self, world: WorldState, turns_left: int) -> bool:
        n = len(world.mice)
        if n == 0 or n > 2 or turns_left < 95:
            return False
        if any(m.coins for m in world.mice.values()):
            if self.mode != "wolfpack" or world.exit_cells:
                return False
        penalty = math.ceil(world.estimated_score * 0.005 * (world.expedition_lost + n))
        if self.mode == "adaptive":
            # NEVER self-recall live divers or mice already inside the maze — let them
            # finish reaching the center uninterrupted!
            active_scouts = set(self.scout_ids)
            if self.scout_id:
                active_scouts.add(self.scout_id)
            radius = getattr(world, "radius_est", 0.0)
            for m in world.mice.values():
                in_maze = radius > 30.0 and world.dist_to_center(m.x, m.y) < radius - 22.0
                if in_maze and (m.hp >= 50 or m.cheese > 0 or m.cap > 0):
                    return False
                if m.id in active_scouts and (m.hp >= 75 or m.cheese > 0 or m.cap > 0) and not world.exit_cells:
                    return False
            on_outer_ring = all(
                world.dist_to_center(m.x, m.y) >= radius - 22.0
                for m in world.mice.values()
            ) if radius > 30.0 else True
            if on_outer_ring and penalty <= 4 and turns_left >= 150:
                return True
        # In wolfpack mode, aggressively recall crippled 1-2 mouse remnants so we don't waste
        # 30-60 turns fighting 1v5/1v7 or 2v5/2v7! Scales penalty cap up to 10 for 200+ score 7-mouse rounds.
        max_wp_pen = 10 if (world.expedition_lost + n) >= 6 else 5
        if self.mode == "wolfpack" and n <= 2 and penalty <= max_wp_pen:
            free_kill_here = any(
                e.hp <= 50 and e.armor == 0 and e.immunity_turns == 0
                and any(m.dash_cooldown == 0 and m.id in e.seen_by for m in world.mice.values())
                for e in world.enemies.values()
            )
            ms_list = list(world.mice.values())
            lone_wasted = (n == 1) and not free_kill_here
            if n == 2:
                pair_spread = abs(ms_list[0].x - ms_list[1].x) + abs(ms_list[0].y - ms_list[1].y)
                crippled_pair = (
                    (sum(m.hp for m in ms_list) <= 110 and all(m.cheese == 0 and m.armor == 0 for m in ms_list))
                    or (self.empty_patrol_turns >= 10)
                    or (pair_spread >= 22)
                )
            else:
                crippled_pair = False
            if (lone_wasted or crippled_pair) and not free_kill_here:
                return True
        healthy = sum(1 for m in world.mice.values() if m.hp >= 50 or m.cheese > 0)
        if healthy >= 1:
            return False
        return penalty <= 5

    @staticmethod
    def _dash_damage(attacker_facing: str, defender_facing: str) -> int:
        if attacker_facing == defender_facing:
            return 50
        if attacker_facing == OPPOSITE_DIR.get(defender_facing):
            return 20
        return 30

    def _assess_enemy_threats(self, world: WorldState) -> dict[str, dict[str, Any]]:
        threats: dict[str, dict[str, Any]] = {}
        # Include both currently visible enemies AND enemies seen 1 turn ago that just
        # slipped into our rear 180-deg blind spot (prevents invisible 50-HP backstabs!).
        enemy_mem = getattr(world, "enemy_memory", None) or {}
        turn_no = getattr(world, "turn_no", 0)
        recent_unseen = [
            e for eid, e in enemy_mem.items()
            if eid not in world.enemies and (turn_no - e.last_seen_turn) == 1
        ]
        for m in world.mice.values():
            if m.immunity_turns > 0:
                continue
            incoming_vis = set()
            for e in world.enemies.values():
                if e.dash_cooldown > 0:
                    continue
                efx, efy = DIRS.get(e.facing, (0, 0))
                if (m.x - e.x) * efx + (m.y - e.y) * efy < 0:
                    continue
                pre = (m.x - efx, m.y - efy)
                md = abs(e.x - pre[0]) + abs(e.y - pre[1])
                erange = e.boosted_dash_range if e.cheese >= 1 else e.max_dash_range
                if md <= erange and world.cell_type(*pre) != WALL:
                    # Two attackers facing the same way need the same final cell.
                    incoming_vis.add(e.facing)
            incoming = set(incoming_vis)
            for e in recent_unseen:
                if e.dash_cooldown > 1:
                    continue
                # An unseen enemy from 1 turn ago could have walked up to e.speed cells toward us
                # and be facing us from behind right now!
                dx_m = m.x - e.x
                dy_m = m.y - e.y
                md = abs(dx_m) + abs(dy_m)
                erange = (e.boosted_dash_range if e.cheese >= 1 else e.max_dash_range) + e.speed
                if md <= erange and md > 0:
                    if abs(dx_m) >= abs(dy_m):
                        atk_dir = "right" if dx_m > 0 else "left"
                    else:
                        atk_dir = "down" if dy_m > 0 else "up"
                    incoming.add(atk_dir)
            if incoming:
                damage = {face: sum(self._dash_damage(direction, face) for direction in incoming)
                          for face in DIRS}
                best_face = min(DIRS, key=lambda face: (damage[face], face != m.facing))
                if incoming_vis:
                    v_dmg = {face: sum(self._dash_damage(direction, face) for direction in incoming_vis)
                             for face in DIRS}
                    v_best = min(DIRS, key=lambda face: (v_dmg[face], face != m.facing))
                    vis_max = v_dmg[m.facing]
                    vis_front = v_dmg[v_best]
                else:
                    v_best = best_face
                    vis_max = 0
                    vis_front = 0
                threats[m.id] = {
                    "max_dmg": damage[m.facing],
                    "front_dmg": damage[best_face],
                    "face_dir": best_face,
                    "visible_max_dmg": vis_max,
                    "visible_front_dmg": vis_front,
                    "visible_face_dir": v_best,
                }
        return threats

    def _dash_options(self, world: WorldState, carriers: set[str],
                      cargo_only: bool = False) -> dict[str, list[DashOption]]:
        options_by_enemy: dict[str, list[DashOption]] = {}
        for m in world.mice.values():
            if m.dash_cooldown > 0 or m.id in carriers:
                continue
            # NOTE: Do NOT skip a doomed low-HP mouse! Dashes (step 4) execute BEFORE normal
            # movement (step 7), and hits are simultaneous (step 5) — a doomed mouse MUST strike
            # back or finish a kill instead of dying silently while trying to KITE_SAFE!
            fx, fy = DIRS.get(m.facing, (0, 0))
            in_spawn = self._is_in_spawn(world, m)
            max_r = m.boosted_dash_range if m.cheese >= 1 else m.max_dash_range

            for e in world.enemies.values():
                if cargo_only and not e.coins:
                    continue
                if e.immunity_turns > 0 or m.id not in e.seen_by:
                    continue
                pre = (e.x - fx, e.y - fy)
                if self.escort and m.id == self.escort.guard.id:
                    if not self.escort.permits_dash(e, pre) or pre in world.exit_cells:
                        continue
                elif self.escort and pre in (self.escort.guard.pos, self.escort.courier.pos):
                    continue
                # Step 4 (dashes) runs BEFORE step 7 (normal moves): any other ally or enemy
                # currently standing on `pre` will collide and abort this dash (0 damage, 4-turn CD wasted!).
                if any(ally.pos == pre and ally.id != m.id for ally in world.mice.values()):
                    continue
                if any(oe.pos == pre and oe.id != e.id for oe in world.enemies.values()):
                    continue
                if abs(m.x - pre[0]) + abs(m.y - pre[1]) > max_r:
                    continue
                steps_path = find_dash_path(world, m.pos, pre, max_r, allow_spawn=in_spawn)
                if steps_path is None:
                    continue
                n_steps = len(steps_path)
                needs_boost = n_steps > m.max_dash_range
                if needs_boost and m.cheese < 1:
                    continue
                route = [m.pos, *steps_path]
                if not m.cap:
                    if any(p in world.ball_danger_cells for p in route):
                        continue
                    if any((a, b) in world.ball_danger_edges for a, b in zip(route, route[1:])):
                        continue
                if any(world.is_trap_active(*p) for p in route):
                    continue
                if m.cap == 0 and world.trap_reactivates_next_turn(*pre):
                    continue
                dmg = self._dash_damage(m.facing, e.facing)
                options_by_enemy.setdefault(e.id, []).append(
                    DashOption(
                        mouse_id=m.id,
                        enemy_id=e.id,
                        path=steps_path + [e.pos],
                        stop_cell=pre,
                        boost=needs_boost,
                        raw_damage=dmg,
                        steps=n_steps,
                    )
                )

        return options_by_enemy

    def _plan_dashes(
        self,
        world: WorldState,
        threats: dict[str, dict[str, Any]],
        hunter_ids: set[str],
        reserved_dash_ends: set[tuple[int, int]],
        carriers: set[str],
    ) -> dict[str, dict[str, Any]]:
        if not world.enemies:
            return {}
        options_by_enemy = self._dash_options(world, carriers)
        dash_cmds: dict[str, dict[str, Any]] = {}
        used_mice: set[str] = set()

        def enemy_priority(e: EnemyState) -> float:
            low_hp_bonus = 220.0 if (e.hp <= 50 and e.armor == 0) else (85.0 if e.hp <= 80 else 0.0)
            return (
                low_hp_bonus
                + 25.0 * e.boots
                + 18.0 * e.armor
                + 15.0 * e.coins
                + 12.0 * e.cheese
                - 35.0 * e.armor
            )

        sorted_enemies = sorted(
            (world.enemies[eid] for eid in options_by_enemy),
            key=enemy_priority,
            reverse=True,
        )
        killed_enemies: set[str] = set()
        # Count how many distinct enemies each mouse can dash (use least-flexible mice first!)
        mouse_target_flex: dict[str, int] = {}
        for opts_e in options_by_enemy.values():
            for o in opts_e:
                mouse_target_flex[o.mouse_id] = mouse_target_flex.get(o.mouse_id, 0) + 1

        def _pick_combo(e: EnemyState) -> tuple[list[DashOption], list[DashOption], int]:
            opts = [
                o
                for o in options_by_enemy[e.id]
                if o.mouse_id not in used_mice and o.stop_cell not in reserved_dash_ends
            ]
            if not opts:
                return [], [], 0
            armor_hits = e.armor
            # Fast-path 1-mouse execution: pick the MINIMUM-OVERKILL, least-flexible killer
            # so we never burn a 50-dmg backstabber on a 20-HP enemy when a 20-dmg mouse can finish it!
            if armor_hits == 0:
                solo_kills = [o for o in opts if o.raw_damage >= e.hp]
                if solo_kills:
                    best_solo = min(
                        solo_kills,
                        key=lambda o: (
                            1 if o.boost else 0,
                            o.raw_damage,  # minimum overkill!
                            mouse_target_flex.get(o.mouse_id, 1),  # save multi-target mice!
                            1 if world.mice[o.mouse_id].immunity_turns > 0 else 0,
                            0 if world.mice[o.mouse_id].armor > 0 else 1,
                            -world.mice[o.mouse_id].hp,
                        ),
                    )
                    return opts, [best_solo], best_solo.raw_damage

            opts.sort(
                key=lambda o: (
                    -o.raw_damage,
                    1 if o.boost else 0,
                    mouse_target_flex.get(o.mouse_id, 1),
                    1 if world.mice[o.mouse_id].immunity_turns > 0 else 0,
                    0 if world.mice[o.mouse_id].armor > 0 else 1,
                    -world.mice[o.mouse_id].hp,
                )
            )
            chosen: list[DashOption] = []
            local_stops: set[tuple[int, int]] = set()
            dmg_sum = 0
            for o in opts:
                if o.stop_cell in local_stops:
                    continue
                chosen.append(o)
                local_stops.add(o.stop_cell)
                if len(chosen) > armor_hits:
                    dmgs = sorted(c.raw_damage for c in chosen)
                    dmg_sum = sum(dmgs[armor_hits:])
                else:
                    dmg_sum = 0
                if dmg_sum >= e.hp:
                    break
            return opts, chosen, dmg_sum

        # PASS 1: GUARANTEED 1-TURN EXECUTIONS FIRST (fewest-mice-first maximizes total kills per turn!)
        # Sort killable targets by minimum attackers needed (1-mouse kills before 2-mouse before 3-mouse).
        while True:
            best_exec: tuple[tuple[int, float], EnemyState, list[DashOption], list[DashOption], int] | None = None
            for e in sorted_enemies:
                if e.id in killed_enemies:
                    continue
                opts, chosen, dmg_sum = _pick_combo(e)
                if dmg_sum < e.hp or not chosen:
                    continue
                # Fewer attackers needed = higher kill throughput per turn!
                key = (-len(chosen), enemy_priority(e))
                if best_exec is None or key > best_exec[0]:
                    best_exec = (key, e, opts, chosen, dmg_sum)
            if best_exec is None:
                break
            _, e, opts, chosen, dmg_sum = best_exec
            local_stops = {o.stop_cell for o in chosen}
            if len(chosen) == 1 and dmg_sum <= 30:
                other_teams_near = any(
                    oe.team_id != e.team_id and abs(oe.x - e.x) + abs(oe.y - e.y) <= 9
                    for oe in world.enemies.values()
                    if oe.id != e.id
                )
                if other_teams_near:
                    for o in opts:
                        if o.mouse_id != chosen[0].mouse_id and o.stop_cell not in local_stops and not o.boost:
                            chosen.append(o)
                            local_stops.add(o.stop_cell)
                            break

            for o in chosen:
                cmd: dict[str, Any] = {
                    "id": o.mouse_id,
                    "target": o.enemy_id,
                    "path": [[p[0], p[1]] for p in o.path],
                }
                if o.boost:
                    cmd["boost"] = True
                dash_cmds[o.mouse_id] = cmd
                self.last_dash_targets[o.mouse_id] = (e.id, e.pos)
                used_mice.add(o.mouse_id)
                reserved_dash_ends.add(o.stop_cell)
            killed_enemies.add(e.id)

        # PASS 2: SAFE HIGH-DAMAGE WOLF-PACK OPENERS & MULTI-MOUSE FOCUS-FIRE COMBOS
        for e in sorted_enemies:
            if e.id in killed_enemies:
                continue
            _, chosen, _ = _pick_combo(e)
            if not chosen:
                continue

            nearby_allies = sum(
                1
                for om in world.mice.values()
                if om.id not in used_mice
                and om.hp >= 40
                and abs(om.x - e.x) + abs(om.y - e.y) <= 18
            )
            # Count how many distinct-stop allies can simultaneously combo-strike this enemy!
            combo_size = sum(
                1
                for co in chosen
                if co.mouse_id not in used_mice and co.stop_cell not in reserved_dash_ends
                and (not co.boost or (world.mice[co.mouse_id].cheese >= 2 and world.mice[co.mouse_id].hp >= 75))
                and world.mice[co.mouse_id].immunity_turns < 2
            )
            for o in chosen:
                if o.mouse_id in used_mice or o.stop_cell in reserved_dash_ends:
                    continue
                m = world.mice[o.mouse_id]
                threat = threats.get(m.id)
                # If this mouse is ALREADY doomed to die on step 5 (or <=30 HP under active threat
                # without armor — KITE_SAFE won't outrun a step-4 dash!), let it fire a full last-stand dash!
                doomed_last_stand = (
                    m.armor == 0
                    and m.immunity_turns == 0
                    and (
                        (
                            threat is not None
                            and (threat["front_dmg"] >= m.hp or (m.hp <= 30 and threat.get("visible_max_dmg", 0) >= m.hp))
                        )
                        or (
                            self.mode == "wolfpack"
                            and m.hp <= 30
                            and any(
                                oe.dash_cooldown == 0 and abs(oe.x - m.x) + abs(oe.y - m.y) <= oe.max_dash_range + 3
                                for oe in world.enemies.values()
                            )
                        )
                    )
                )
                allow_spare_boost = (
                    self.mode == "wolfpack"
                    and o.boost
                    and m.cheese >= 2
                    and m.hp >= 75
                    and (o.raw_damage >= 50 or combo_size >= 2)
                )
                if not doomed_last_stand and ((o.boost and not allow_spare_boost) or m.immunity_turns >= 2):
                    continue
                efx, efy = DIRS.get(e.facing, (0, 0))
                enemy_facing_away = (m.x - e.x) * efx + (m.y - e.y) * efy < 0
                safe_from_retaliation = (m.id not in threats) and (e.dash_cooldown > 0 or enemy_facing_away)
                if not doomed_last_stand:
                    if m.coins >= 4 and self.mode == "wolfpack" and world.exit_cells:
                        continue
                    if self.mode == "adaptive":
                        if not safe_from_retaliation and (m.hp < 70 or nearby_allies < 2):
                            continue
                        enemy_backup = sum(
                            1
                            for oe in world.enemies.values()
                            if oe.id != e.id
                            and oe.dash_cooldown == 0
                            and abs(oe.x - o.stop_cell[0]) + abs(oe.y - o.stop_cell[1]) <= oe.max_dash_range + 2
                        )
                        if enemy_backup >= 2 and nearby_allies <= enemy_backup and m.armor == 0:
                            continue
                        if m.hp <= 50 and m.armor == 0 and enemy_backup >= 1:
                            continue
                        if not safe_from_retaliation and nearby_allies < enemy_backup:
                            continue
                    else:
                        # Wolfpack 5v5 aggression: never paralyze openers just because enemy has squadmates!
                        # Only hold back if critically wounded (<=30 HP, no armor) & totally isolated (0 allies).
                        if m.hp <= 30 and m.armor == 0 and nearby_allies == 0 and not safe_from_retaliation:
                            continue
                is_hunter = m.id in hunter_ids

                take_opener = False
                if doomed_last_stand:
                    take_opener = True
                elif self.escort and m.id == self.escort.guard.id and safe_from_retaliation:
                    take_opener = True
                elif o.raw_damage >= 50:
                    take_opener = True
                elif is_hunter and o.raw_damage >= 30 and (nearby_allies >= 1 or enemy_facing_away or e.dash_cooldown > 0 or self.mode == "wolfpack"):
                    take_opener = True
                elif is_hunter and self.mode == "wolfpack" and (
                    combo_size >= 2
                    or (e.hp <= 50 and e.armor == 0)
                    or (e.armor > 0 and safe_from_retaliation)
                ):
                    # Focus-fire 20-dmg frontal combo or armor strip so allies' 50/30 hits land & secure kills!
                    take_opener = True
                elif is_hunter and safe_from_retaliation and nearby_allies >= 2 and e.hp <= 40 and not e.armor:
                    take_opener = True

                if take_opener:
                    cmd_op: dict[str, Any] = {
                        "id": o.mouse_id,
                        "target": o.enemy_id,
                        "path": [[p[0], p[1]] for p in o.path],
                    }
                    if o.boost:
                        cmd_op["boost"] = True
                    dash_cmds[o.mouse_id] = cmd_op
                    self.last_dash_targets[o.mouse_id] = (e.id, e.pos)
                    used_mice.add(o.mouse_id)
                    reserved_dash_ends.add(o.stop_cell)

        return dash_cmds

    def _find_ball_dodge(
        self,
        world: WorldState,
        m: MouseState,
        reserved_ends: set[tuple[int, int]],
    ) -> list[tuple[int, int]]:
        in_spawn = self._is_in_spawn(world, m)
        dist_idx, parent_idx = full_known_bfs(
            world, m.pos, allow_spawn=in_spawn, avoid_balls=True, avoid_traps=True, max_nodes=200
        )
        corridor = getattr(world, "ball_corridor_cells", set())
        best: tuple[int, int] | None = None
        best_key = (99, 999)
        for idx, d in dist_idx.items():
            if d == 0 or d > m.speed:
                continue
            pos = (idx % STRIDE, idx // STRIDE)
            if pos in world.ball_danger_cells or pos in reserved_ends or world.trap_reactivates_next_turn(*pos):
                continue
            path = reconstruct_idx_path(parent_idx, m.pos, pos)
            bad = any((a, b) in world.ball_danger_edges for a, b in zip([m.pos] + path[:-1], path))
            key = (1 if pos in corridor else 0, d)
            if not bad and key < best_key:
                best_key = key
                best = pos
        if best is not None:
            return reconstruct_idx_path(parent_idx, m.pos, best)
        return []

    def _extract_frontiers(self, world: WorldState) -> list[tuple[int, int, int, float]]:
        grid = world.grid
        cleared = world.cleared
        cx, cy = world.center_x, world.center_y
        r_outer_sq = (world.radius_est - 2.5) ** 2
        buckets: dict[tuple[int, int], tuple[int, int, int, float]] = {}

        for x, y in world.known_cells:
            if not (3 <= x < GRID_SIZE - 3 and 3 <= y < GRID_SIZE - 3):
                continue
            idx = y * STRIDE + x
            if grid[idx] != CELL or (cleared[idx] and self.mode != "adaptive"):
                continue
            real_open_score = 0
            for dx, dy in NEIGHBORS:
                ux, uy = x + dx, y + dy
                uidx = uy * STRIDE + ux
                if grid[uidx] != UNKNOWN:
                    continue
                rx = ux - cx
                ry = uy - cy
                if rx * rx + ry * ry > r_outer_sq:
                    continue
                if self.mode != "adaptive":
                    if grid[uidx - 1] == WALL and grid[uidx + 1] == WALL:
                        continue
                    if grid[uidx - STRIDE] == WALL and grid[uidx + STRIDE] == WALL:
                        continue
                adj_unk = (
                    (1 if grid[uidx + 1] == UNKNOWN else 0)
                    + (1 if grid[uidx - 1] == UNKNOWN else 0)
                    + (1 if grid[uidx + STRIDE] == UNKNOWN else 0)
                    + (1 if grid[uidx - STRIDE] == UNKNOWN else 0)
                )
                if adj_unk == 0:
                    continue
                perp_unk = (
                    (grid[uidx + STRIDE] == UNKNOWN or grid[uidx - STRIDE] == UNKNOWN)
                    if dx != 0
                    else (grid[uidx + 1] == UNKNOWN or grid[uidx - 1] == UNKNOWN)
                )
                real_open_score += (3 if perp_unk else 1) + adj_unk
            if real_open_score == 0:
                continue
            dc = math.hypot(x - cx, y - cy)
            bk = (x // 10, y // 10)
            cur = buckets.get(bk)
            if cur is None or (real_open_score >= 4 and cur[2] < 4) or (dc < cur[3] and real_open_score >= cur[2]):
                buckets[bk] = (x, y, real_open_score, dc)
        return list(buckets.values())

    def _item_value_for_mouse(self, m: MouseState, item: LootItem, world: WorldState) -> float:
        age_decay = max(0.35, 1.0 - (world.turn_no - item.last_seen_turn) * 0.005)
        k = item.kind
        if self.mode == "adaptive":
            return self._adaptive_loot_value(m, item) * age_decay
        if k == "boots":
            return (320.0 if m.boots == 0 else 0.0) * age_decay
        if k == "armor":
            return (280.0 if m.armor == 0 else 0.0) * age_decay
        if k == "cheese":
            room = m.max_cheese - m.cheese
            if room <= 0:
                return 0.0
            # Leave ground cheese for wounded / 0-cheese teammates if any teammate nearby needs it!
            ally_needs_cheese = any(
                om.id != m.id and om.hp <= 65 and om.cheese == 0 and abs(om.x - item.x) + abs(om.y - item.y) <= 30
                for om in world.mice.values()
            )
            if m.hp > 75 and ally_needs_cheese and m.cheese >= 1:
                return 0.0
            base = 180.0 if m.cheese == 0 else 85.0
            if m.hp <= 65:
                base += 220.0
            return base * age_decay
        if k == "belt":
            return (110.0 if m.belt == 0 else 0.0) * age_decay
        if k == "cap":
            return (115.0 if m.cap == 0 else 0.0) * age_decay
        if k == "coin":
            room = m.max_coins - m.coins
            if room <= 0:
                return 0.0
            # In wolfpack, don't break formation for loose coins unless exit is known!
            if self.mode == "wolfpack" and not world.exit_cells:
                return 18.0 * min(room, item.amount) * age_decay
            return (95.0 if self.mode == "wolfpack" else 80.0) * min(room, item.amount) * age_decay
        if k == "bag":
            if item.bag_contents is None:
                need_gear = (m.boots == 0 or m.armor == 0 or m.cheese < m.max_cheese)
                return (220.0 if need_gear else 70.0) * age_decay
            val = 0.0
            c = item.bag_contents
            if c.get("boots", 0) > 0 and m.boots == 0:
                val += 320.0
            if c.get("armor", 0) > 0 and m.armor == 0:
                val += 280.0
            if c.get("cheese", 0) > 0 and m.cheese < m.max_cheese:
                val += 180.0 if m.cheese == 0 else 85.0
            if c.get("belt", 0) > 0 and m.belt == 0:
                val += 110.0
            if c.get("cap", 0) > 0 and m.cap == 0:
                val += 115.0
            if c.get("coins", 0) > 0 and m.coins < m.max_coins:
                val += (95.0 if world.exit_cells else 18.0) * min(m.max_coins - m.coins, c["coins"])
            return val * age_decay
        return 0.0

    def _adaptive_loot_value(self, mouse: MouseState, item: LootItem) -> float:
        delivering = mouse.id in self.scout_ids or mouse.id == self.scout_id or mouse.id in self.courier_ids
        coin_room = max(0, mouse.max_coins - mouse.coins)
        cheese_room = max(0, mouse.max_cheese - mouse.cheese)
        values = {
            "boots": 240 if not mouse.boots else 0,
            "armor": (115 if delivering else 175) if not mouse.armor else 0,
            "cap": (230 if delivering or mouse.hp <= 75 else 100) if not mouse.cap else 0,
            "belt": (150 if delivering or mouse.coins >= 3 else 55) if not mouse.belt else 0,
            "cheese": 240 if mouse.hp <= 75 else (95 if not mouse.cheese else 30),
            "coins": 125 if delivering else 85,
        }
        if item.kind == "bag" and item.bag_contents is None:
            return 105 if not (mouse.boots and (mouse.cap if delivering else mouse.armor)) else 40
        contents = item.bag_contents if item.kind == "bag" else {
            "coins" if item.kind == "coin" else item.kind: item.amount
        }
        total = 0.0
        for kind, amount in (contents or {}).items():
            capacity = coin_room if kind == "coins" else cheese_room if kind == "cheese" else 1
            total += values.get(kind, 0) * min(capacity, max(0, amount))
        return total

    def _inward_cardinal_dir(self, world: WorldState, pos: tuple[int, int]) -> str:
        dx = world.center_x - pos[0]
        dy = world.center_y - pos[1]
        if abs(dx) >= abs(dy):
            return "right" if dx > 0 else "left"
        return "down" if dy > 0 else "up"

    def _compute_wing_anchor(self, world: WorldState, wing_ids: set[str]) -> tuple[float, float]:
        hs = [world.mice[hid] for hid in wing_ids if hid in world.mice]
        if not hs:
            return (world.center_x, world.center_y)
        cx, cy = world.center_x, world.center_y
        sx = sum(math.cos(math.atan2(h.y - cy, h.x - cx)) for h in hs)
        sy = sum(math.sin(math.atan2(h.y - cy, h.x - cx)) for h in hs)
        mean_ang = math.atan2(sy, sx)
        R = world.radius_est - 5.5
        return (cx + R * math.cos(mean_ang), cy + R * math.sin(mean_ang))

    def _select_wing_hunt_target(self, world: WorldState, wing_ids: set[str]) -> EnemyState | None:
        hs = [world.mice[hid] for hid in wing_ids if hid in world.mice and world.mice[hid].hp >= 35]
        if not hs or not world.enemies:
            return None
        best_e: EnemyState | None = None
        best_score = -1e9
        R = world.radius_est
        squad_x = sum(h.x for h in hs) / len(hs)
        squad_y = sum(h.y for h in hs) / len(hs)
        max_our_speed = max(h.speed for h in hs)
        for e in world.enemies.values():
            if e.immunity_turns > 1:  # Never stall on multi-turn immune enemies!
                continue
            dc = world.dist_to_center(e.x, e.y)
            if dc < R - 26.0:
                continue
            dists_h = sorted(abs(h.x - e.x) + abs(h.y - e.y) for h in hs)
            # Use the closest 3 hunters so one straggler 100 cells away NEVER blinds the main squad!
            core_k = min(3, len(dists_h))
            avg_d = sum(dists_h[:core_k]) / core_k
            min_d = dists_h[0]
            if min_d > 48:
                continue
            enemy_cluster = sum(
                1
                for oe in world.enemies.values()
                if abs(oe.x - e.x) + abs(oe.y - e.y) <= 18
            )
            # Third-party cleanup: 2 rival enemy teams brawling nearby -> free wounded kills!
            rival_brawl = any(
                oe.team_id and e.team_id and oe.team_id != e.team_id
                and abs(oe.x - e.x) + abs(oe.y - e.y) <= 16
                for oe in world.enemies.values()
            )
            brawl_bonus = 95.0 if rival_brawl else 0.0

            # Anti-fruitless chase: skip distant full-HP runners fleeing at >= our speed;
            # prioritize enemies running head-on into our phalanx!
            chase_adj = 0.0
            if len(e.walked) >= 2:
                vx = e.walked[-1][0] - e.walked[0][0]
                vy = e.walked[-1][1] - e.walked[0][1]
                away_dot = vx * (e.x - squad_x) + vy * (e.y - squad_y)
                if away_dot > 0 and min_d > 18 and e.hp > 50 and e.speed >= max_our_speed:
                    chase_adj = -75.0
                elif away_dot < 0:
                    chase_adj = 35.0

            outnumbered_pen = (
                -180.0 if (self.mode == "adaptive" and enemy_cluster >= len(hs) + 1)
                else (40.0 if (self.mode == "adaptive" and enemy_cluster <= len(hs)) else 0.0)
            )
            score = (
                (260.0 if e.hp <= 50 and e.armor == 0 else (125.0 if e.hp <= 80 else 50.0))
                + 30.0 * e.boots
                + 20.0 * e.coins
                + brawl_bonus
                + chase_adj
                + outnumbered_pen
                - avg_d * 2.2
                - e.armor * 25.0
                - e.immunity_turns * 35.0
            )
            if score > best_score:
                best_score = score
                best_e = e
        if best_e is not None:
            min_best_d = min(abs(h.x - best_e.x) + abs(h.y - best_e.y) for h in hs)
            if best_score > -15.0 or min_best_d <= 20:
                return best_e
        return None

    @staticmethod
    def _predict_enemy_pos(world: WorldState, e: EnemyState) -> tuple[int, int]:
        """Predict where a moving enemy will land next turn using `e.walked` velocity!"""
        if len(e.walked) >= 2:
            x0, y0 = e.walked[0]
            x1, y1 = e.walked[-1]
            vx = x1 - x0
            vy = y1 - y0
            steps = max(1, len(e.walked) - 1)
            px = int(round(e.x + (vx / steps) * min(max(4, e.speed - 2), e.speed)))
            py = int(round(e.y + (vy / steps) * min(max(4, e.speed - 2), e.speed)))
            if world.cell_type(px, py) == CELL:
                return (px, py)
        return (e.x, e.y)

    @staticmethod
    def _ally_blocks_los(
        px: int,
        py: int,
        ex: int,
        ey: int,
        ally_cells: set[tuple[int, int]],
    ) -> bool:
        """Check if any reserved ally end-cell sits right on the line between (px, py) and (ex, ey)."""
        dx = ex - px
        dy = ey - py
        steps = max(abs(dx), abs(dy))
        if steps <= 1:
            return False
        for s in range(1, min(steps, 10)):
            ix = int(round(px + dx * s / steps))
            iy = int(round(py + dy * s / steps))
            if (ix, iy) in ally_cells:
                return True
        return False

    def _plan_kite_retreat(
        self,
        world: WorldState,
        m: MouseState,
        dist_idx: dict[int, int],
        parent_idx: dict[int, int],
        reserved_ends: set[tuple[int, int]],
        pack_anchor: tuple[float, float] | None = None,
    ) -> tuple[dict[str, Any], list[tuple[int, int]], str] | None:
        if not world.enemies or m.immunity_turns > 0:
            return None
        max_e_dash = max((e.max_dash_range for e in world.enemies.values()), default=8)
        kite_radius = max(19, max_e_dash + 8) if self.mode == "adaptive" else max(13, max_e_dash + 5)
        close_enemies = [
            e for e in world.enemies.values()
            if e.dash_cooldown <= 1 and abs(e.x - m.x) + abs(e.y - m.y) <= kite_radius
        ]
        if not close_enemies:
            return None

        near_r = max(13, max_e_dash + 5)
        near_13 = [e for e in close_enemies if abs(e.x - m.x) + abs(e.y - m.y) <= near_r]
        # In wolfpack: kite if <=30 HP (always) OR <=50 HP while on dash CD>=2 (so cd==1 still pre-closes to strike!).
        wolf_kite_hp = 50 if m.dash_cooldown >= 2 else 30
        wounded_kite = (
            bool(near_13)
            and m.hp <= (50 if self.mode == "adaptive" else wolf_kite_hp)
            and m.armor == 0
            and m.cheese == 0
        )
        outnumbered_kite = False
        if not wounded_kite and len(close_enemies) >= 2:
            local_allies = sum(
                1
                for om in world.mice.values()
                if om.hp >= 40 and abs(om.x - m.x) + abs(om.y - m.y) <= 18
            )
            if self.mode == "adaptive" and len(close_enemies) >= local_allies + 1:
                outnumbered_kite = True
            elif self.mode == "wolfpack" and len(world.mice) <= 3 and len(close_enemies) >= local_allies + 2:
                outnumbered_kite = True

        if not wounded_kite and not outnumbered_kite:
            return None

        # Pull retreating wounded mice TOWARD healthy teammates so they never isolate themselves
        # 25+ cells away from the squad, and lure pursuing enemies into our 5-mouse crossfire!
        healthy_allies = [
            om for om in world.mice.values()
            if om.id != m.id and om.hp >= 65
        ]
        if healthy_allies:
            rally_x = sum(om.x for om in healthy_allies) / len(healthy_allies)
            rally_y = sum(om.y for om in healthy_allies) / len(healthy_allies)
        elif pack_anchor is not None:
            rally_x, rally_y = pack_anchor
        else:
            rally_x, rally_y = float(m.x), float(m.y)

        R = world.radius_est
        best_pos: tuple[int, int] | None = None
        best_prev: tuple[int, int] | None = None
        best_sc = -1e9
        for idx, d in dist_idx.items():
            if d == 0 or d > m.speed:
                continue
            px, py = idx % STRIDE, idx // STRIDE
            if (px, py) in reserved_ends:
                continue
            if world.dist_to_center(px, py) < R - 20.0:
                continue
            closest_e = min(close_enemies, key=lambda e: abs(e.x - px) + abs(e.y - py))
            min_ed = abs(closest_e.x - px) + abs(closest_e.y - py)
            rally_dist = math.hypot(px - rally_x, py - rally_y)
            # Check all 4 approach neighbors so retreating mice don't expose their back at <= 11 cells!
            for ndx, ndy in NEIGHBORS:
                nx, ny = px + ndx, py + ndy
                if not world.in_bounds(nx, ny):
                    continue
                nd = dist_idx.get(ny * STRIDE + nx)
                if nd is None or nd + 1 > m.speed:
                    continue
                end_facing = DELTA_TO_DIR.get((px - nx, py - ny), m.facing)
                face_bonus = 0.0
                if min_ed <= max(11, closest_e.max_dash_range + 3):
                    if end_facing == closest_e.facing:
                        face_bonus = -6.0  # avoid exposing 50-dmg back!
                    elif end_facing == OPPOSITE_DIR.get(closest_e.facing):
                        face_bonus = 4.0   # face enemy (20-dmg front!)
                rim_pen = -5.0 if world.dist_to_center(px, py) > R - 3.5 else 0.0
                sc = min_ed * 3.0 + (nd + 1) * 0.5 + face_bonus + rim_pen - rally_dist * 0.65
                if sc > best_sc:
                    best_sc = sc
                    best_pos = (px, py)
                    best_prev = (nx, ny)
        if best_pos is not None and best_prev is not None:
            path = reconstruct_idx_path(parent_idx, m.pos, best_prev) + [best_pos]
            step_path = self._finalize_turn_path(world, m, path, reserved_ends, stop_for_loot=True)
            if step_path:
                return (
                    {"id": m.id, "path": [[p[0], p[1]] for p in step_path]},
                    step_path,
                    "KITE_SAFE",
                )
        return None

    def _plan_wolf_pack_move(
        self,
        world: WorldState,
        m: MouseState,
        wing_dir: int,
        lane_idx: int,
        pack_target: EnemyState | None,
        pack_anchor: tuple[float, float],
        dist_idx: dict[int, int],
        parent_idx: dict[int, int],
        reserved_ends: set[tuple[int, int]],
    ) -> tuple[dict[str, Any], list[tuple[int, int]], str] | None:
        """
        v12 Direct End-Cell Combat & Abreast Patrol Optimizer:
        - NEVER freezes at 0 steps due to `reserved_ends` traffic jams!
        - Evaluates all unreserved 1..m.speed end cells to AIM WHILE MOVING with clear LOS
          (avoiding teammate occlusion of `seenBy`!) and full-speed pursuit of fleeing enemies!
        """
        R = world.radius_est

        # 0) Anti-death kite if crippled right next to armed enemies (retreat toward healthy squadmates!)
        kite = self._plan_kite_retreat(world, m, dist_idx, parent_idx, reserved_ends, pack_anchor)
        if kite is not None:
            return kite

        # 1) Active Combat Pursuit & Firing-Lane Optimizer
        # Scalable multi-target overflow (5-7+ mice): if >=3 allies already claimed surround angles
        # on pack_target (50+30+30 = 110 HP guaranteed execution), peel hunters #4-#6 onto the best
        # secondary enemy that ALSO has <3 claimed sides (so 7 mice cleanly surround 2-3 targets!).
        target_e = pack_target
        hunt_facings_map = getattr(self, "_turn_hunt_facings", {})
        if (
            self.mode == "wolfpack"
            and target_e is not None
            and len(hunt_facings_map.get(target_e.id, set())) >= 3
        ):
            alt_e: EnemyState | None = None
            alt_score = -1e9
            for e in world.enemies.values():
                if e.id == target_e.id or e.immunity_turns > 1:
                    continue
                if len(hunt_facings_map.get(e.id, set())) >= 3:
                    continue
                if world.dist_to_center(e.x, e.y) < R - 26.0:
                    continue
                ed2 = dist_idx.get(e.y * STRIDE + e.x)
                if ed2 is not None and 0 < ed2 <= 22:
                    sc2 = (200.0 if e.hp <= 50 and e.armor == 0 else (100.0 if e.hp <= 80 else 40.0)) - ed2 * 3.0
                    if sc2 > alt_score:
                        alt_score = sc2
                        alt_e = e
            if alt_e is not None:
                target_e = alt_e
        if target_e is None:
            best_d = 45
            for e in world.enemies.values():
                if e.immunity_turns > 1:
                    continue
                if world.dist_to_center(e.x, e.y) < R - 26.0:
                    continue
                ed = dist_idx.get(e.y * STRIDE + e.x)
                if ed is not None and 0 < ed < best_d:
                    best_d = ed
                    target_e = e

        if target_e is not None:
            ed = dist_idx.get(target_e.y * STRIDE + target_e.x)
            if ed is not None and ed <= 55:
                pred_x, pred_y = self._predict_enemy_pos(world, target_e)
                efx, efy = DIRS.get(target_e.facing, (0, 0))

                # Evaluate ALL unreserved reachable end cells AND ALL 4 approach directions!
                # Checking every neighbor (nx, ny) with dist[nx, ny] + 1 <= m.speed lets any mouse
                # finish on (px, py) with the exact `end_facing` needed for a 4-sided 110-HP pincer!
                hunt_close_r = max(18, m.max_dash_range + m.speed + 2)
                if ed <= hunt_close_r:
                    taken_facings = getattr(self, "_turn_hunt_facings", {}).get(target_e.id, set())
                    p1_dir, p2_dir = PERP_DIRS.get(target_e.facing, ("left", "right"))
                    best_end: tuple[int, int] | None = None
                    best_prev: tuple[int, int] | None = None
                    best_end_facing: str | None = None
                    best_sc = -1e18
                    enemy_positions = {oe.pos for oe in world.enemies.values()}
                    for idx, d in dist_idx.items():
                        if d == 0 or d > m.speed:
                            continue
                        px, py = idx % STRIDE, idx // STRIDE
                        if (px, py) in reserved_ends or (px, py) in enemy_positions:
                            continue
                        dc = world.dist_to_center(px, py)
                        if dc < R - 26.0:
                            continue

                        md_pred = abs(pred_x - px) + abs(pred_y - py)
                        md_now = abs(target_e.x - px) + abs(target_e.y - py)
                        cd_spacing = (
                            self.mode == "wolfpack"
                            and m.dash_cooldown >= 2
                            and m.armor == 0
                            and m.immunity_turns == 0
                            and target_e.dash_cooldown == 0
                        )
                        if cd_spacing:
                            safe_r = float(target_e.max_dash_range) + (1.0 if target_e.boots > 0 else 1.5)
                            dist_score = -abs(md_pred - safe_r) * 9.0 + min(md_now, safe_r + 1.0) * 3.0
                        elif self.mode == "wolfpack" and m.dash_cooldown == 1 and m.hp < 60 and m.armor == 0 and target_e.dash_cooldown == 0:
                            safe_r = float(target_e.max_dash_range) - (1.0 if target_e.boots > 0 else 0.5)
                            dist_score = -abs(md_pred - safe_r) * 8.0 + min(md_now, safe_r + 1.0) * 2.5
                        else:
                            ideal_d = 4.5 if m.max_dash_range >= 11 else 3.5
                            dist_score = -abs(md_pred - ideal_d) * 8.0 - md_now * 2.0

                        behind_enemy = ((px - target_e.x) * efx + (py - target_e.y) * efy) < 0
                        occluded = self._ally_blocks_los(px, py, target_e.x, target_e.y, reserved_ends)
                        los_pen = -65.0 if occluded else 0.0
                        crowd_pen = sum(-18.0 for ax, ay in reserved_ends if abs(ax - px) + abs(ay - py) <= 1)

                        # Try all 4 orthogonal entry neighbors (nx, ny) -> (px, py) within m.speed steps!
                        for ndx, ndy in NEIGHBORS:
                            nx, ny = px + ndx, py + ndy
                            if not world.in_bounds(nx, ny):
                                continue
                            nd = dist_idx.get(ny * STRIDE + nx)
                            if nd is None or nd + 1 > m.speed:
                                continue
                            if not m.cap and ((nx, ny), (px, py)) in world.ball_danger_edges:
                                continue
                            end_facing = DELTA_TO_DIR.get((px - nx, py - ny), m.facing)
                            fdx, fdy = DIRS[end_facing]

                            # 180-deg forward vision & next-turn dash geometry!
                            in_cone = ((pred_x - px) * fdx + (pred_y - py) * fdy) >= 0
                            cone_bonus = 35.0 if in_cone else -45.0
                            next_pre_x, next_pre_y = pred_x - fdx, pred_y - fdy
                            in_next_dash_range = in_cone and (
                                abs(px - next_pre_x) + abs(py - next_pre_y) <= m.max_dash_range
                            )

                            # 4-SIDED PINCER ALIGNMENT!
                            # Strongly spread squad across distinct sides (back 50 + left 30 + right 30 + front 20)
                            # with verified dash reach to `pre` so 2-4 mice execute 100-HP targets in 1 turn!
                            if end_facing not in taken_facings:
                                if end_facing == target_e.facing:
                                    strike_bonus = 82.0 if in_next_dash_range else 52.0
                                elif end_facing in (p1_dir, p2_dir):
                                    strike_bonus = 70.0 if in_next_dash_range else 42.0
                                else:
                                    strike_bonus = 36.0 if in_next_dash_range else 18.0
                            else:
                                strike_bonus = -42.0

                            behind_bonus = (24.0 if end_facing == target_e.facing else 12.0) if behind_enemy else 0.0

                            # Exact next-turn incoming damage check at (px, py) with end_facing!
                            # Prevents 40-50 HP mice from turning their back for a +82 strike and getting 1-shot!
                            back_exposed = False
                            inc_dmg = 0
                            if m.armor == 0 and m.immunity_turns == 0:
                                threat_dirs: set[str] = set()
                                for oe in world.enemies.values():
                                    if oe.dash_cooldown > 1:
                                        continue
                                    oefx, oefy = DIRS.get(oe.facing, (0, 0))
                                    if (px - oe.x) * oefx + (py - oe.y) * oefy >= 0:
                                        if abs(px - oe.x) + abs(py - oe.y) <= oe.max_dash_range + 2:
                                            threat_dirs.add(oe.facing)
                                            if end_facing == oe.facing:
                                                back_exposed = True
                                if threat_dirs:
                                    inc_dmg = sum(self._dash_damage(d_dir, end_facing) for d_dir in threat_dirs)
                            if m.armor == 0 and m.immunity_turns == 0 and m.hp <= 50 and inc_dmg >= m.hp:
                                back_pen = -110.0
                            elif back_exposed:
                                back_pen = -55.0
                            else:
                                back_pen = 0.0

                            # Avoid head-on step-7 collisions on the enemy's predicted landing cell!
                            pred_col_pen = -24.0 if (px, py) == (pred_x, pred_y) else 0.0

                            sc = (
                                dist_score + cone_bonus + strike_bonus + behind_bonus
                                + back_pen + pred_col_pen + los_pen + crowd_pen + (nd + 1) * 1.2
                            )
                            if sc > best_sc:
                                best_sc = sc
                                best_end = (px, py)
                                best_prev = (nx, ny)
                                best_end_facing = end_facing

                    if best_end is not None and best_prev is not None:
                        path = reconstruct_idx_path(parent_idx, m.pos, best_prev) + [best_end]
                        step_path = self._finalize_turn_path(world, m, path, reserved_ends, stop_for_loot=True)
                        if step_path:
                            actual_end_facing = DELTA_TO_DIR.get(
                                (step_path[-1][0] - (step_path[-2][0] if len(step_path) >= 2 else m.x),
                                 step_path[-1][1] - (step_path[-2][1] if len(step_path) >= 2 else m.y)),
                                best_end_facing or m.facing,
                            )
                            getattr(self, "_turn_hunt_facings", {}).setdefault(target_e.id, set()).add(actual_end_facing)
                            self.mouse_goals[m.id] = best_end
                            return (
                                {"id": m.id, "path": [[p[0], p[1]] for p in step_path]},
                                step_path,
                                "PACK_HUNT",
                            )
                else:
                    # Far chase (19..55 steps away): sprint FULL m.speed steps toward predicted enemy!
                    chase_goal = (pred_x, pred_y) if (pred_y * STRIDE + pred_x) in dist_idx else target_e.pos
                    full_path = reconstruct_idx_path(parent_idx, m.pos, chase_goal)
                    step_path = self._finalize_nonblocking_path(
                        world, m, full_path, dist_idx, parent_idx, reserved_ends, lane_idx
                    )
                    if step_path:
                        self.mouse_goals[m.id] = chase_goal
                        return (
                            {"id": m.id, "path": [[p[0], p[1]] for p in step_path]},
                            step_path,
                            "PACK_CHASE",
                        )

        # 1.5) Bulletproof outer-ring escape if pushed/teleported into an inner maze corridor!
        # Always route via shortest full-graph BFS to a TRUE outer-ring cell (dc >= R - 12.0)
        # instead of getting trapped in a local-max dead-end pocket (fixed Map 20 400-turn stall!).
        my_dc_now = world.dist_to_center(m.x, m.y)
        ring_rejoin_thresh = R - 16.0 if R <= 180.0 else R - 20.0
        ring_goal_min_dc = R - 11.0 if R <= 180.0 else R - 14.0
        if my_dc_now < ring_rejoin_thresh:
            best_ring_cell: tuple[int, int] | None = None
            best_ring_d = 10**9
            for idx, d in dist_idx.items():
                if d == 0 or d > 260:
                    continue
                px, py = idx % STRIDE, idx // STRIDE
                if (px, py) in reserved_ends:
                    continue
                if world.dist_to_center(px, py) >= ring_goal_min_dc:
                    if d < best_ring_d:
                        best_ring_d = d
                        best_ring_cell = (px, py)
            if best_ring_cell is not None:
                full_path = reconstruct_idx_path(parent_idx, m.pos, best_ring_cell)
                step_path = self._finalize_nonblocking_path(
                    world, m, full_path, dist_idx, parent_idx, reserved_ends, lane_idx
                )
                if step_path:
                    self.mouse_goals[m.id] = best_ring_cell
                    return (
                        {"id": m.id, "path": [[p[0], p[1]] for p in step_path]},
                        step_path,
                        "REJOIN_RING",
                    )
            # If no known outer-ring cell is connected yet (e.g. teleported into unseen inner room),
            # explore the nearest UNKNOWN frontier cell (preferring outward dc) to break out!
            best_brk: tuple[int, int] | None = None
            best_brk_sc = -1e18
            grid_arr = world.grid
            for idx, d in dist_idx.items():
                if d == 0 or d > 120:
                    continue
                px, py = idx % STRIDE, idx // STRIDE
                if not (2 <= px < GRID_SIZE - 2 and 2 <= py < GRID_SIZE - 2) or (px, py) in reserved_ends:
                    continue
                if (
                    grid_arr[idx + 1] == UNKNOWN
                    or grid_arr[idx - 1] == UNKNOWN
                    or grid_arr[idx + STRIDE] == UNKNOWN
                    or grid_arr[idx - STRIDE] == UNKNOWN
                ):
                    sc_b = world.dist_to_center(px, py) * 2.0 - d * 1.5
                    if sc_b > best_brk_sc:
                        best_brk_sc = sc_b
                        best_brk = (px, py)
            if best_brk is not None:
                full_path = reconstruct_idx_path(parent_idx, m.pos, best_brk)
                step_path = self._finalize_turn_path(world, m, full_path, reserved_ends, stop_for_loot=True)
                if step_path:
                    self.mouse_goals[m.id] = best_brk
                    return (
                        {"id": m.id, "path": [[p[0], p[1]] for p in step_path]},
                        step_path,
                        "REJOIN_RING",
                    )

        # 2) Full-Speed Abreast Wing Patrol — GUARANTEED angular progress around the outer ring!
        # Evaluate reachable 1..m.speed end cells directly by angular advance along wing_dir
        # (never stalls on pillars, spawns, or UNKNOWN edges!).
        my_ang = math.atan2(m.y - world.center_y, m.x - world.center_x)
        anchor_ang = math.atan2(pack_anchor[1] - world.center_y, pack_anchor[0] - world.center_x)
        diff = (anchor_ang - my_ang + math.pi) % (2.0 * math.pi) - math.pi
        # Arc-length distance (in cells) this mouse is AHEAD of the pack anchor along wing_dir!
        # Previously 0.14 rad allowed front runners to stretch 50+ cells ahead on R=375!
        arc_ahead = -diff * wing_dir * R
        if arc_ahead > 18.0:
            eff_dir = -wing_dir
        else:
            eff_dir = wing_dir
        # Safe mid-highway lanes (R-5.0 .. R-8.2): spreads 5-7 mice evenly without overlapping!
        n_lanes = max(5, len(world.mice))
        lane_step = 3.2 / max(4, n_lanes - 1)
        r_lane = R - 5.0 - (lane_idx % n_lanes) * lane_step
        advance = (0.04 if 10.0 < arc_ahead <= 18.0 else 0.16) * eff_dir
        target_ang = my_ang + advance
        wx = world.center_x + r_lane * math.cos(target_ang)
        wy = world.center_y + r_lane * math.sin(target_ang)
        enemy_positions = {oe.pos for oe in world.enemies.values()}

        # Pick best 1..m.speed end cell that maximizes true angular progress along `eff_dir`!
        hist = self.mouse_pos_hist.get(m.id) or []
        prev2_pos = hist[-2] if len(hist) >= 2 else None
        best_step_end: tuple[int, int] | None = None
        best_step_sc = -1e18
        for idx, d in dist_idx.items():
            if d == 0 or d > m.speed:
                continue
            px, py = idx % STRIDE, idx // STRIDE
            if (px, py) in reserved_ends or (px, py) in enemy_positions:
                continue
            dc = world.dist_to_center(px, py)
            if dc < R - 26.0:
                continue
            p_ang = math.atan2(py - world.center_y, px - world.center_x)
            d_ang = (p_ang - my_ang + math.pi) % (2.0 * math.pi) - math.pi
            ang_prog = d_ang * eff_dir * R  # arc-length progress in cells!
            lane_err = abs(dc - r_lane)
            # Soft cohesion brake if mouse is already 10..18 cells ahead of pack anchor
            p_ahead = -(((anchor_ang - p_ang + math.pi) % (2.0 * math.pi) - math.pi) * wing_dir * R)
            cohesion_pen = max(0.0, p_ahead - 11.0) * 3.5 if eff_dir == wing_dir else 0.0
            osc_pen = -14.0 if (prev2_pos is not None and (px, py) == prev2_pos) else 0.0
            sc = ang_prog * 5.0 - lane_err * 1.4 + d * 0.8 - math.hypot(px - wx, py - wy) * 0.5 - cohesion_pen + osc_pen
            if sc > best_step_sc:
                best_step_sc = sc
                best_step_end = (px, py)

        # If stuck against an UNKNOWN wall/corner (zero forward angular progress), turn/probe into UNKNOWN!
        if best_step_end is not None:
            b_ang = math.atan2(best_step_end[1] - world.center_y, best_step_end[0] - world.center_x)
            b_prog = ((b_ang - my_ang + math.pi) % (2.0 * math.pi) - math.pi) * eff_dir * R
        else:
            b_prog = -1.0

        if b_prog >= 1.5 and best_step_end is not None:
            full_path = reconstruct_idx_path(parent_idx, m.pos, best_step_end)
            step_path = self._finalize_turn_path(world, m, full_path, reserved_ends, stop_for_loot=True)
            if step_path:
                self.mouse_goals[m.id] = best_step_end
                return (
                    {"id": m.id, "path": [[p[0], p[1]] for p in step_path]},
                    step_path,
                    "WING_ALPHA" if wing_dir > 0 else "WING_BETA",
                )

        # Fallback to multi-turn BFS waypoint (e.g. navigating around a pillar or deep wall)
        best_wp: tuple[int, int] | None = None
        best_wp_sc = -1e18
        for idx, d in dist_idx.items():
            if d == 0 or d > 65:
                continue
            px, py = idx % STRIDE, idx // STRIDE
            if (px, py) in reserved_ends:
                continue
            dc = world.dist_to_center(px, py)
            if dc < R - 26.0:
                continue
            p_ang = math.atan2(py - world.center_y, px - world.center_x)
            ang_prog = ((p_ang - my_ang + math.pi) % (2.0 * math.pi) - math.pi) * eff_dir * R
            if ang_prog < 2.0:
                continue
            sc = ang_prog * 3.0 - abs(dc - r_lane) * 1.2 - d * 0.4
            if sc > best_wp_sc:
                best_wp_sc = sc
                best_wp = (px, py)

        if best_wp is not None:
            full_path = reconstruct_idx_path(parent_idx, m.pos, best_wp)
            step_path = self._finalize_nonblocking_path(
                world, m, full_path, dist_idx, parent_idx, reserved_ends, lane_idx
            )
            # Hysteresis guard: never let WING_ALPHA's multi-turn waypoint step back inside R - 26.0
            # where REJOIN_RING would immediately yank it backwards into a 2-turn ping-pong loop!
            if step_path and (
                world.dist_to_center(*step_path[-1]) >= R - 26.0
                or world.dist_to_center(m.x, m.y) < R - 26.0
            ):
                if prev2_pos is None or step_path[-1] != prev2_pos:
                    self.mouse_goals[m.id] = best_wp
                    return (
                        {"id": m.id, "path": [[p[0], p[1]] for p in step_path]},
                        step_path,
                        "WING_ALPHA" if wing_dir > 0 else "WING_BETA",
                    )

        # Still facing UNKNOWN edge of the ring -> turn toward tangent (wx, wy) to reveal ahead!
        tdx = wx - m.x
        tdy = wy - m.y
        tan_dir = ("right" if tdx > 0 else "left") if abs(tdx) >= abs(tdy) else ("down" if tdy > 0 else "up")
        if tan_dir != m.facing:
            return {"id": m.id, "facing": tan_dir}, [], "WING_ALPHA" if wing_dir > 0 else "WING_BETA"

        # Fallback: rejoin outer ring if pushed inside — spread across distinct lanes so 5 mice
        # don't pile into the same cell and trigger a 5-way collision cascade!
        best_out: tuple[int, int] | None = None
        best_out_sc = -1e18
        r_target = R - 5.5 - (lane_idx % 5) * 0.8
        for idx, d in dist_idx.items():
            if d == 0 or d > 85:
                continue
            px, py = idx % STRIDE, idx // STRIDE
            if (px, py) in reserved_ends:
                continue
            dc = world.dist_to_center(px, py)
            osc_pen = -16.0 if (prev2_pos is not None and (px, py) == prev2_pos) else 0.0
            sc = dc * 2.0 - abs(dc - r_target) * 1.5 - d * 0.25 + osc_pen
            if sc > best_out_sc:
                best_out_sc = sc
                best_out = (px, py)
        if best_out is not None:
            full_path = reconstruct_idx_path(parent_idx, m.pos, best_out)
            step_path = self._finalize_nonblocking_path(
                world, m, full_path, dist_idx, parent_idx, reserved_ends, lane_idx
            )
            if step_path:
                self.mouse_goals[m.id] = best_out
                return (
                    {"id": m.id, "path": [[p[0], p[1]] for p in step_path]},
                    step_path,
                    "REJOIN_RING",
                )
        return None

    def _finalize_nonblocking_path(
        self,
        world: WorldState,
        m: MouseState,
        full_path: list[tuple[int, int]],
        dist_idx: dict[int, int],
        parent_idx: dict[int, int],
        reserved_ends: set[tuple[int, int]],
        lane_idx: int,
    ) -> list[tuple[int, int]]:
        """
        Try standard full-speed clip first; if `reserved_ends` would force a pop/traffic-jam,
        pick an alternative unreserved end-cell at full `m.speed` in a parallel lane!
        """
        step_path = self._finalize_turn_path(world, m, full_path, reserved_ends, stop_for_loot=True)
        if len(step_path) >= min(m.speed, len(full_path)) or (
            step_path and self._cell_has_wanted_loot(world, m, step_path[-1])
        ):
            return step_path

        # Traffic jam avoided: pick best unreserved cell at d <= m.speed closest to full_path[min(speed, len)-1]!
        if not full_path:
            return step_path
        ideal = full_path[min(m.speed, len(full_path)) - 1]
        R = world.radius_est
        r_lane = R - 4.0 - (lane_idx % 5) * 1.1
        best_alt: tuple[int, int] | None = None
        best_sc = -1e18
        for idx, d in dist_idx.items():
            if d == 0 or d > m.speed:
                continue
            px, py = idx % STRIDE, idx // STRIDE
            if (px, py) in reserved_ends:
                continue
            dc = world.dist_to_center(px, py)
            if dc < R - 18.0:
                continue
            crowd = sum(-12.0 for ax, ay in reserved_ends if abs(ax - px) + abs(ay - py) <= 1)
            sc = d * 6.0 - (abs(px - ideal[0]) + abs(py - ideal[1])) * 4.5 - abs(dc - r_lane) * 1.5 + crowd
            if sc > best_sc:
                best_sc = sc
                best_alt = (px, py)
        if best_alt is not None:
            alt_path = reconstruct_idx_path(parent_idx, m.pos, best_alt)
            alt_clip = self._finalize_turn_path(world, m, alt_path, reserved_ends, stop_for_loot=True)
            if len(alt_clip) > len(step_path):
                return alt_clip
        return step_path

    def _plan_mouse_move(
        self,
        world: WorldState,
        m: MouseState,
        turns_left: int,
        is_diver: bool,
        is_hunter: bool,
        wing_dir: int,
        lane_idx: int,
        pack_target: EnemyState | None,
        pack_anchor: tuple[float, float],
        frontiers: list[tuple[int, int, int, float]],
        reserved_ends: set[tuple[int, int]],
        claimed_loot: set[tuple[int, int, str]],
        claimed_frontiers: list[tuple[int, int]],
    ) -> tuple[dict[str, Any], list[tuple[int, int]], str]:
        in_spawn = self._is_in_spawn(world, m)
        is_scout = m.id in self.scout_ids or m.id == self.scout_id
        cautious = (
            (self.mode == "adaptive" and (is_scout or m.id in self.courier_ids))
            or (self.mode == "wolfpack" and is_diver)
        )

        dist_idx, parent_idx = full_known_bfs(
            world, m.pos, allow_spawn=in_spawn, avoid_balls=True, avoid_traps=(cautious or m.cap == 0),
            step_speed=m.speed,
        )
        if len(dist_idx) <= 4 and not cautious:
            dist_idx, parent_idx = full_known_bfs(
                world, m.pos, allow_spawn=in_spawn, avoid_balls=True, avoid_traps=False,
                step_speed=m.speed,
            )

        # MODE 1: ESCAPE SPAWN IMMEDIATELY
        if in_spawn:
            sp_c = world.own_spawn_center or (float(m.x), float(m.y))
            best_out: tuple[int, int] | None = None
            best_score = -1e9
            for idx, d in dist_idx.items():
                if d == 0 or d > 25:
                    continue
                px, py = idx % STRIDE, idx // STRIDE
                if world.grid[idx] != CELL or (px, py) in reserved_ends:
                    continue
                dsp = math.hypot(px - sp_c[0], py - sp_c[1])
                if dsp >= 5.5:
                    sc = dsp * 8.0 - d * 3.0
                    if sc > best_score:
                        best_score = sc
                        best_out = (px, py)
            if best_out is not None:
                full_path = reconstruct_idx_path(parent_idx, m.pos, best_out)
                step_path = self._finalize_turn_path(world, m, full_path, reserved_ends, stop_for_loot=True)
                if step_path:
                    return (
                        {"id": m.id, "path": [[p[0], p[1]] for p in step_path]},
                        step_path,
                        "ESCAPE_SPAWN",
                    )
            in_dir = self._inward_cardinal_dir(world, m.pos)
            if in_dir != m.facing:
                return {"id": m.id, "facing": in_dir}, [], "SPAWN_TURN"

        # MODE 2: EVACUATE TO CENTER EXIT
        if self._should_evacuate(world, m, turns_left):
            best_exit: tuple[int, int] | None = None
            best_ed = 10**9
            for ex, ey in world.exit_cells:
                if (ex, ey) in reserved_ends:
                    continue
                ed = dist_idx.get(ey * STRIDE + ex)
                if ed is not None and ed < best_ed:
                    best_ed = ed
                    best_exit = (ex, ey)
            if best_exit is not None:
                full_path = reconstruct_idx_path(parent_idx, m.pos, best_exit)
                step_path = self._finalize_turn_path(world, m, full_path, reserved_ends, stop_for_loot=False)
                if step_path:
                    self.mouse_goals[m.id] = best_exit
                    return (
                        {"id": m.id, "path": [[p[0], p[1]] for p in step_path]},
                        step_path,
                        "EVAC_EXIT",
                    )

        # Until the exit is in sight, explore around the estimated center.
        if cautious and not world.exit_cells:
            probe = self._center_probe(world, m, dist_idx, parent_idx, reserved_ends)
            if probe:
                return {"id": m.id, "path": [list(p) for p in probe]}, probe, "PROBE_EXIT"

        # MODE 2.5: ANTI-DEATH KITE BEFORE NON-SURVIVAL LOOT
        # Allow a wounded mouse to grab immediate life-saving cheese/armor within 1 turn (if safe),
        # otherwise kite BEFORE chasing bags/other loot!
        if is_hunter:
            immediate_save_loot = (
                m.hp <= 55
                and any(
                    key not in claimed_loot
                    and item.kind in ("cheese", "armor")
                    and (item.kind == "cheese" and m.cheese < m.max_cheese or item.kind == "armor" and m.armor == 0)
                    and 0 < dist_idx.get(item.y * STRIDE + item.x, 999) <= m.speed
                    and not any(
                        oe.dash_cooldown == 0 and abs(oe.x - item.x) + abs(oe.y - item.y) <= 5
                        for oe in world.enemies.values()
                    )
                    for key, item in world.loot.items()
                )
            )
            if not immediate_save_loot:
                kite = self._plan_kite_retreat(world, m, dist_idx, parent_idx, reserved_ends, pack_anchor)
                if kite is not None:
                    return kite

        # MODE 3: HIGH-VALUE NEARBY LOOT (boots, armor, cheese, bags on outer ring!)
        best_loot: LootItem | None = None
        best_loot_score = 0.0
        R = world.radius_est
        resupplying = self.mode == "adaptive" and m.id in self.courier_ids
        in_active_fight = (
            self.mode == "wolfpack"
            and is_hunter
            and pack_target is not None
            and abs(pack_target.x - m.x) + abs(pack_target.y - m.y) <= 18
        )
        for key, item in world.loot.items():
            if key in claimed_loot:
                continue
            d = dist_idx.get(item.y * STRIDE + item.x)
            if d is None or d == 0:
                continue
            nearby_coin = self.mode == "adaptive" and d <= m.speed and (
                item.kind == "coin" or (item.kind == "bag" and (item.bag_contents or {}).get("coins", 0) > 0)
            )
            if is_hunter and not nearby_coin and world.dist_to_center(item.x, item.y) < R - 18.0:
                continue
            # Never abandon an active 5v5 fight for non-combat gear (belt/cap/coin) or distant bags!
            if in_active_fight:
                if item.kind in ("belt", "cap", "coin"):
                    continue
                if d > m.speed:
                    # Only detour >1 turn during a fight for urgent cheese when wounded, or boots/armor within 2 turns
                    if not (
                        (item.kind == "cheese" and m.hp <= 60 and d <= m.speed * 2)
                        or (item.kind in ("boots", "armor") and d <= m.speed + 3)
                    ):
                        continue
                if item.kind == "bag" and m.dash_cooldown == 0 and m.hp > 65:
                    continue
            # Death-bag guard: wounded mouse without armor must NOT walk onto loot right under an armed enemy!
            if m.hp <= 50 and m.armor == 0 and m.immunity_turns == 0 and item.kind != "cheese":
                if any(
                    oe.dash_cooldown == 0 and abs(oe.x - item.x) + abs(oe.y - item.y) <= 6
                    for oe in world.enemies.values()
                ):
                    continue
            if item.kind == "bag" and item.bag_contents is None and d > (35 if m.hp <= 50 else 22):
                continue
            if is_scout and not world.exit_cells:
                # Don't let distant outer-ring loot pull a diving scout backwards!
                urgent_cheese = item.kind == "cheese" and m.hp <= 75 and m.cheese < m.max_cheese
                key_gear = item.kind in ("cap", "boots", "belt")
                if d > m.speed * 2 and not (urgent_cheese and d <= 35) and not (key_gear and d <= 22):
                    continue
            if d > (55 if (m.hp <= 55 and item.kind == "cheese") else (28 if is_hunter else 80)):
                continue
            val = self._item_value_for_mouse(m, item, world)
            if resupplying:
                if d > m.speed:
                    continue
                supplies = (item.bag_contents or {}) if item.kind == "bag" else {item.kind: item.amount}
                val = (230 if supplies.get("cap", 0) and not m.cap else 0)
                if supplies.get("cheese", 0) and m.hp <= 75 and m.cheese < m.max_cheese:
                    val += 240
            if val <= 0.0:
                continue
            score = val / (d + 2.5)
            if score > best_loot_score:
                best_loot_score = score
                best_loot = item

        if is_hunter and pack_target is not None:
            pt_dist = abs(pack_target.x - m.x) + abs(pack_target.y - m.y)
            # While on dash cooldown, scoop nearby bags/armor/boots/cheese/coins aggressively!
            if m.dash_cooldown > 0:
                loot_thresh = 2.8
            else:
                loot_thresh = 6.0 if pt_dist <= 14 else 3.0
        else:
            loot_thresh = 1.8
        if best_loot is not None and best_loot_score > loot_thresh:
            goal = (best_loot.x, best_loot.y)
            full_path = reconstruct_idx_path(parent_idx, m.pos, goal)
            if self.mode == "adaptive":
                step_path = self._finalize_turn_path(world, m, full_path, reserved_ends, stop_for_loot=False)
            else:
                step_path = self._finalize_nonblocking_path(
                    world, m, full_path, dist_idx, parent_idx, reserved_ends, lane_idx
                )
            if step_path:
                claimed_loot.update(key for key in world.loot if key[:2] == goal)
                self.mouse_goals[m.id] = goal
                return (
                    {"id": m.id, "path": [[p[0], p[1]] for p in step_path]},
                    step_path,
                    f"LOOT_{best_loot.kind.upper()}",
                )

        # MODE 4: TWO-WING ABREAST WOLF PACK!
        if is_hunter:
            pack_res = self._plan_wolf_pack_move(
                world, m, wing_dir, lane_idx, pack_target, pack_anchor, dist_idx, parent_idx, reserved_ends
            )
            if pack_res is not None:
                return pack_res

        # MODE 5: DEEP MAZE DIVERS (hybrid mode)
        cur_goal = self.mouse_goals.get(m.id)
        if cur_goal is not None:
            cg_idx = cur_goal[1] * STRIDE + cur_goal[0]
            if (
                cur_goal in self.blacklisted_goals
                or cg_idx not in dist_idx
                or world.cleared[cg_idx]
                or not self._is_still_frontier(world, cur_goal)
            ):
                cur_goal = None

        reachable_frontiers = []
        min_reach_dc = 1e9
        for fx, fy, unk_cnt, dc in frontiers:
            if (fx, fy) in self.blacklisted_goals:
                continue
            d = dist_idx.get(fy * STRIDE + fx)
            if d is None or (self.mode == "adaptive" and (d == 0 or (fx, fy) in reserved_ends)):
                continue
            reachable_frontiers.append((fx, fy, unk_cnt, dc, d))
            if dc < min_reach_dc:
                min_reach_dc = dc

        best_fr = None
        best_fr_score = -1e18
        my_dc = world.dist_to_center(m.x, m.y)
        for fx, fy, unk_cnt, dc, d in reachable_frontiers:
            if is_diver and min_reach_dc < R - 12.0 and dc > R - 10.0:
                continue
            if cautious:
                mid_ring_bonus = 35.0 if dc < R * 0.55 else 0.0
                depth_val = (R - dc) * 8.0 + (45.0 if dc < my_dc - 3.0 else 0.0) + mid_ring_bonus
                opening_bonus = 24.0 if unk_cnt >= 4 else (8.0 if unk_cnt >= 2 else -25.0)
                sticky = 110.0 if (cur_goal is not None and fx == cur_goal[0] and fy == cur_goal[1]) else 0.0
                dist_pen = d * 1.4
                repel_radius = 45.0
                repel_weight = 2.5
            else:
                depth_val = (R - dc) * 12.0
                opening_bonus = 24.0 if unk_cnt >= 4 else (8.0 if unk_cnt >= 2 else -25.0)
                sticky = 70.0 if (cur_goal is not None and fx == cur_goal[0] and fy == cur_goal[1]) else 0.0
                dist_pen = float(d)
                repel_radius = 18.0
                repel_weight = 3.0
            repel = sum(
                (repel_radius - math.hypot(fx - cfx, fy - cfy)) * repel_weight
                for cfx, cfy in claimed_frontiers
                if math.hypot(fx - cfx, fy - cfy) < repel_radius
            )
            revisit = min(40, world.visited[fy * STRIDE + fx] * 2) if cautious else 0
            score = depth_val + opening_bonus + sticky - dist_pen - repel - revisit
            if score > best_fr_score:
                best_fr_score = score
                best_fr = (fx, fy)

        if best_fr is not None:
            claimed_frontiers.append(best_fr)
            self.mouse_goals[m.id] = best_fr
            full_path = reconstruct_idx_path(parent_idx, m.pos, best_fr)
            step_path = self._finalize_turn_path(world, m, full_path, reserved_ends, stop_for_loot=True)
            if step_path:
                if is_scout:
                    self.scout_wait_turns.pop(m.id, None)
                return (
                    {"id": m.id, "path": [[p[0], p[1]] for p in step_path]},
                    step_path,
                    "DIVE_CENTER",
                )

        if cautious:
            # A dead end in the current view may have an unseen branch behind us.
            for direction, dx, dy in DIR_LIST:
                x, y = m.x + dx, m.y + dy
                if direction != m.facing and world.in_bounds(x, y) and world.cell_type(x, y) == UNKNOWN:
                    return {"id": m.id, "facing": direction}, [], "SCOUT_LOOK"
            # If trapped in a sealed pocket with no reachable frontiers, release scout role so another mouse explores.
            if is_scout:
                waits = self.scout_wait_turns.get(m.id, 0) + 1
                self.scout_wait_turns[m.id] = waits
                if waits >= 2:
                    self.stuck_scouts[m.id] = world.turn_no + 30
                    if m.id in self.scout_ids:
                        self.scout_ids.remove(m.id)
                    self.scout_id = self.scout_ids[0] if self.scout_ids else None
                    self.scout_wait_turns.pop(m.id, None)
        return {"id": m.id}, [], "WAIT"

    def _center_probe(
        self,
        world: WorldState,
        mouse: MouseState,
        distances: dict[int, int],
        parents: dict[int, int],
        reserved_ends: set[tuple[int, int]],
    ) -> list[tuple[int, int]]:
        if world.center_confidence < 10 and world.arena_size is None:
            return []
        candidates = []
        for idx, distance in distances.items():
            x, y = idx % STRIDE, idx // STRIDE
            if not distance or world.visited[idx] or (x, y) in reserved_ends:
                continue
            depth = world.dist_to_center(x, y)
            if depth <= 14:
                candidates.append((depth, distance, x, y))
        for _, _, x, y in sorted(candidates)[:8]:
            route = reconstruct_idx_path(parents, mouse.pos, (x, y))
            steps = self._finalize_turn_path(world, mouse, route, reserved_ends, stop_for_loot=False)
            if steps:
                return steps
        return []

    def _is_still_frontier(self, world: WorldState, pos: tuple[int, int]) -> bool:
        x, y = pos
        if not (2 <= x < GRID_SIZE - 2 and 2 <= y < GRID_SIZE - 2):
            return False
        grid = world.grid
        idx = y * STRIDE + x
        return (
            grid[idx + 1] == UNKNOWN
            or grid[idx - 1] == UNKNOWN
            or grid[idx + STRIDE] == UNKNOWN
            or grid[idx - STRIDE] == UNKNOWN
        )

    def _finalize_turn_path(
        self,
        world: WorldState,
        m: MouseState,
        full_path: list[tuple[int, int]],
        reserved_ends: set[tuple[int, int]],
        stop_for_loot: bool = True,
    ) -> list[tuple[int, int]]:
        if not full_path:
            return []
        max_steps = min(m.speed, len(full_path))
        clipped: list[tuple[int, int]] = []
        prev = m.pos
        allow_spawn = self._is_in_spawn(world, m)
        for i in range(max_steps):
            nxt = full_path[i]
            if abs(nxt[0] - prev[0]) + abs(nxt[1] - prev[1]) != 1:
                break
            ct = world.cell_type(nxt[0], nxt[1])
            if ct == WALL:
                break
            if ct == SPAWN and not allow_spawn:
                break
            if nxt in world.ball_danger_cells or (prev, nxt) in world.ball_danger_edges:
                break
            if m.cap == 0 and world.is_trap_active(nxt[0], nxt[1]):
                break
            clipped.append(nxt)
            prev = nxt
            if ct == EXIT and nxt not in reserved_ends:
                break
            if stop_for_loot and nxt not in reserved_ends:
                if self._cell_has_wanted_loot(world, m, nxt):
                    break
        corridor = getattr(world, "ball_corridor_cells", ())
        avoid_corridor = m.cap == 0 and m.pos not in corridor
        while clipped and (
            clipped[-1] in reserved_ends
            or world.trap_reactivates_next_turn(*clipped[-1])
            or (avoid_corridor and clipped[-1] in corridor)
        ):
            clipped.pop()
        return clipped

    def _cell_has_wanted_loot(self, world: WorldState, m: MouseState, pos: tuple[int, int]) -> bool:
        x, y = pos
        for kind in ("boots", "armor", "cheese", "belt", "bag", "coin", "cap"):
            item = world.loot.get((x, y, kind))
            if item is not None and self._item_value_for_mouse(m, item, world) >= 35.0:
                return True
        return False
