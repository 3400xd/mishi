from __future__ import annotations

import heapq
from collections import deque

from config import CELL, EXIT, SPAWN, UNKNOWN, WALL
from world import GRID_SIZE, STRIDE, WorldState

NEIGHBORS = ((1, 0), (-1, 0), (0, 1), (0, -1))
NEIGHBOR_OFFSETS = (1, -1, STRIDE, -STRIDE)


def full_known_bfs(
    world: WorldState,
    start: tuple[int, int],
    allow_spawn: bool = False,
    avoid_balls: bool = True,
    avoid_traps: bool = True,
    max_nodes: int = 35000,
    max_steps: int | None = None,
    step_speed: int = 5,
) -> tuple[dict[int, int], dict[int, int]]:
    """
    Ultra-fast integer-packed BFS over the ENTIRE known walkable maze graph!
    Never hallucinates paths through UNKNOWN walls.
    Keys are flat indices `idx = y * STRIDE + x`.
    Returns (dist_by_idx, parent_by_idx).
    """
    sx, sy = start
    start_idx = sy * STRIDE + sx
    grid = world.grid

    ball_idx: set[int] = set()
    ball_edge_idx: set[tuple[int, int]] = set()
    if avoid_balls and world.ball_danger_cells:
        ball_idx = {y * STRIDE + x for x, y in world.ball_danger_cells}
        ball_edge_idx = {
            (y1 * STRIDE + x1, y2 * STRIDE + x2)
            for (x1, y1), (x2, y2) in world.ball_danger_edges
        }

    trap_until: dict[int, int] = {}
    tno = world.turn_no
    if avoid_traps and world.known_traps:
        trap_until = {
            ty * STRIDE + tx: t.disabled_until
            for (tx, ty), t in world.known_traps.items()
        }

    ball_turn_steps = max(8, step_speed + 2)
    eff_speed = max(1, step_speed)
    dist: dict[int, int] = {start_idx: 0}
    parent: dict[int, int] = {}
    q: deque[int] = deque([start_idx])
    visited_count = 0

    while q and visited_count < max_nodes:
        cur = q.popleft()
        visited_count += 1
        d = dist[cur]
        if max_steps is not None and d >= max_steps:
            continue
        nd = d + 1
        cx = cur % STRIDE
        cy = cur // STRIDE

        # Bounds check only near border (fast path for 99.9% of cells)
        if 1 <= cx < GRID_SIZE - 1 and 1 <= cy < GRID_SIZE - 1:
            for off in NEIGHBOR_OFFSETS:
                nidx = cur + off
                if nidx in dist:
                    continue
                ct = grid[nidx]
                if ct == WALL or ct == UNKNOWN:
                    continue
                if ct == SPAWN and not allow_spawn:
                    continue
                # Ball danger applies across the full first-turn step range (up to 10+ with speed=8+boots!)
                if nd <= ball_turn_steps and ball_idx:
                    if nidx in ball_idx or (cur, nidx) in ball_edge_idx:
                        continue
                if trap_until and nidx in trap_until:
                    if tno + (nd - 1) // eff_speed >= trap_until[nidx]:
                        continue
                dist[nidx] = nd
                parent[nidx] = cur
                q.append(nidx)
        else:
            for dx, dy in NEIGHBORS:
                nx = cx + dx
                ny = cy + dy
                if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE):
                    continue
                nidx = ny * STRIDE + nx
                if nidx in dist:
                    continue
                ct = grid[nidx]
                if ct == WALL or ct == UNKNOWN:
                    continue
                if ct == SPAWN and not allow_spawn:
                    continue
                if nd <= ball_turn_steps and ball_idx:
                    if nidx in ball_idx or (cur, nidx) in ball_edge_idx:
                        continue
                if trap_until and nidx in trap_until:
                    if tno + (nd - 1) // eff_speed >= trap_until[nidx]:
                        continue
                dist[nidx] = nd
                parent[nidx] = cur
                q.append(nidx)

    return dist, parent


def reconstruct_idx_path(
    parent: dict[int, int],
    start: tuple[int, int],
    goal: tuple[int, int],
) -> list[tuple[int, int]]:
    start_idx = start[1] * STRIDE + start[0]
    goal_idx = goal[1] * STRIDE + goal[0]
    if goal_idx == start_idx or goal_idx not in parent:
        return []
    path: list[tuple[int, int]] = []
    cur = goal_idx
    while cur != start_idx:
        path.append((cur % STRIDE, cur // STRIDE))
        cur = parent[cur]
    path.reverse()
    return path


def find_dash_path(
    world: WorldState,
    start: tuple[int, int],
    pre_cell: tuple[int, int],
    max_steps: int,
    allow_spawn: bool = False,
) -> list[tuple[int, int]] | None:
    """Find shortest known-cell path from start to pre_cell within max_steps for a dash attack."""
    if start == pre_cell:
        return []
    if abs(start[0] - pre_cell[0]) + abs(start[1] - pre_cell[1]) > max_steps:
        return None
    ct_pre = world.cell_type(pre_cell[0], pre_cell[1])
    if ct_pre not in (CELL, EXIT):
        return None

    grid = world.grid
    start_idx = start[1] * STRIDE + start[0]
    goal_idx = pre_cell[1] * STRIDE + pre_cell[0]

    q: deque[tuple[int, int]] = deque([(start_idx, 0)])
    parent: dict[int, int] = {}
    visited = {start_idx}

    while q:
        cur, d = q.popleft()
        if d >= max_steps:
            continue
        nd = d + 1
        cx = cur % STRIDE
        cy = cur // STRIDE
        for dx, dy in NEIGHBORS:
            nx = cx + dx
            ny = cy + dy
            if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE):
                continue
            nidx = ny * STRIDE + nx
            if nidx in visited:
                continue
            ct = grid[nidx]
            if ct == WALL or ct == UNKNOWN:
                continue
            if ct == SPAWN and not allow_spawn:
                continue
            if world.is_trap_active(nx, ny):
                continue
            visited.add(nidx)
            parent[nidx] = cur
            if nidx == goal_idx:
                return reconstruct_idx_path(parent, start, pre_cell)
            q.append((nidx, nd))
    return None
