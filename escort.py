from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from config import CELL, DELTA_TO_DIR, DIRS, EXIT
from pathfinding import NEIGHBORS, full_known_bfs, reconstruct_idx_path
from world import EnemyState, MouseState, STRIDE, WorldState

Cell = tuple[int, int]


def _walking_distance(world: WorldState, starts: list[Cell], limit: int,
                      safe: bool = False) -> dict[Cell, int]:
    distances = dict.fromkeys(starts, 0)
    queue = deque(distances)
    while queue:
        pos = queue.popleft()
        distance = distances[pos]
        if distance >= limit:
            continue
        for dx, dy in NEIGHBORS:
            nxt = pos[0] + dx, pos[1] + dy
            if safe and (world.is_trap_active(*nxt) or nxt in world.ball_danger_cells):
                continue
            if nxt not in distances and world.cell_type(*nxt) in (CELL, EXIT):
                distances[nxt] = distance + 1
                queue.append(nxt)
    return distances


@dataclass
class Escort:
    guard: MouseState
    courier: MouseState
    threats: list[EnemyState]
    distance_to_courier_end: dict[Cell, int]
    next_lane: set[Cell]

    def permits_dash(self, target: EnemyState, stop: Cell) -> bool:
        return (self.distance_to_courier_end.get(stop, 99) <= 4
                and any(enemy.id == target.id for enemy in self.threats))

    def cover_move(self, world: WorldState, occupied: set[Cell]) -> tuple[dict, list[Cell]]:
        mouse = self.guard
        distances, parents = full_known_bfs(world, mouse.pos, max_steps=mouse.speed)
        enemy = self.threats[0]
        candidates = []
        for idx, steps in distances.items():
            end = idx % STRIDE, idx // STRIDE
            gap = self.distance_to_courier_end.get(end)
            if gap is None or end in occupied or end in world.exit_cells or end in world.ball_danger_cells:
                continue
            if world.trap_reactivates_next_turn(*end) or world.is_trap_active(*end):
                continue
            path = reconstruct_idx_path(parents, mouse.pos, end)
            if steps:
                last = path[-2] if steps > 1 else mouse.pos
                dx, dy = end[0] - last[0], end[1] - last[1]
                facing = DELTA_TO_DIR[dx, dy]
            else:
                facing = max(DIRS, key=lambda name: (
                    (enemy.x - end[0]) * DIRS[name][0] + (enemy.y - end[1]) * DIRS[name][1],
                    name == mouse.facing))
            dx, dy = DIRS[facing]
            sees_approach = (enemy.x - end[0]) * dx + (enemy.y - end[1]) * dy >= 0
            rank = (max(0, gap - 3), end in self.next_lane, not sees_approach, abs(gap - 2),
                    abs(enemy.x - end[0]) + abs(enemy.y - end[1]), steps, idx)
            candidates.append((rank, path, facing))
        if not candidates:
            return {"id": mouse.id}, []
        _, path, facing = min(candidates)
        cmd = {"id": mouse.id}
        if path:
            cmd["path"] = [list(cell) for cell in path]
        elif facing != mouse.facing:
            cmd["facing"] = facing
        return cmd, path


def choose_escort(world: WorldState, courier: MouseState, end: Cell, route: list[Cell],
                  excluded: set[str], previous_guard: str | None) -> Escort | None:
    # Look two carrier moves ahead. Walls between parallel corridors matter.
    prefix = [courier.pos, end, *route[:2 * courier.speed]]
    corridor = _walking_distance(world, prefix, 14)
    threats = []
    for enemy in world.enemies.values():
        reach = enemy.boosted_dash_range if enemy.cheese else enemy.max_dash_range
        if (enemy.immunity_turns <= 1 and enemy.dash_cooldown <= 2
                and corridor.get(enemy.pos, 99) <= reach + 1):
            threats.append(enemy)
    if not threats:
        return None
    threats.sort(key=lambda e: (e.dash_cooldown, corridor[e.pos], e.id))
    nearby = _walking_distance(world, [end], 17, safe=True)
    candidates = []
    for mouse in world.mice.values():
        if mouse.id in excluded or mouse.coins or mouse.hp < 50 or not world.mouse_left_spawn.get(mouse.id, True):
            continue
        gap = nearby.get(mouse.pos, 99)
        turns = 1 if end in world.exit_cells else 2
        if gap <= turns * mouse.speed + 3:
            rank = (max(0, gap - 3) / mouse.speed, mouse.id != previous_guard,
                    -mouse.armor, -mouse.hp, mouse.id)
            candidates.append((rank, mouse))
    if not candidates:
        return None
    next_step = route.index(end) + 1 if end in route else 0
    next_lane = set(route[next_step:next_step + courier.speed])
    return Escort(min(candidates, key=lambda pair: pair[0])[1], courier, threats, nearby, next_lane)
