from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from config import CELL, EXIT, SPAWN, WALL


@dataclass
class SimMap:
    map_id: str
    seed: int
    width: int
    height: int
    center_x: int
    center_y: int
    radius: float
    grid: bytearray  # flat width*height: WALL / CELL / SPAWN / EXIT
    spawn_rooms: list[list[tuple[int, int]]]
    exit_cells: set[tuple[int, int]]
    hatches: set[tuple[int, int]]
    teleports: set[tuple[int, int]]
    initial_balls: list[tuple[int, int, str]]
    initial_loot: dict[tuple[int, int, str], int]
    passable_cells: list[tuple[int, int]]
    outer_ring_cells: list[tuple[int, int]]
    inner_cells: list[tuple[int, int]]

    def cell(self, x: int, y: int) -> int:
        if 0 <= x < self.width and 0 <= y < self.height:
            return self.grid[y * self.width + x]
        return WALL

    def set_cell(self, x: int, y: int, val: int) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            self.grid[y * self.width + x] = val


def generate_map(seed: int, size: int = 241) -> SimMap:
    """
    Generate a realistic circular DatsEscape arena matching official rules:
    - Circular maze of size x size (odd size so exact integer center).
    - Outer ring corridor (~6 cells wide near rim).
    - Middle ring corridor (~3 cells wide at R/2).
    - 18 perimeter spawn pockets (4x4 rooms opening inward; mice can exit but cannot re-enter).
    - Procedural radial spokes + labyrinth corridors connecting outer -> middle -> center.
    - 3x3 evacuation zone at exact center.
    - Hidden hatches & teleports placed >= 19 cells from spawns.
    - Rolling balls patrolling corridors (speed 6).
    - Realistic loot distribution (boots, armor, cheese, belt, cap, coins).
    """
    rng = random.Random(seed)
    if size % 2 == 0:
        size += 1
    w = h = size
    cx = cy = size // 2
    R = size / 2.0
    grid = bytearray([WALL]) * (w * h)

    def idx(x: int, y: int) -> int:
        return y * w + x

    def bend(r: float, angle: float, delta: float, steps: int = 1) -> float:
        # A jump in angle used to leave disconnected pieces of a spoke.
        # Sample at <1 cell and widen by one to connect diagonal steps too.
        steps = max(steps, math.ceil(abs(delta) * r * 2))
        for i in range(1, steps + 1):
            a = angle + delta * i / steps
            px = round(cx + r * math.cos(a))
            py = round(cy + r * math.sin(a))
            for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                x, y = px + dx, py + dy
                if grid[idx(x, y)] == WALL:
                    grid[idx(x, y)] = CELL
                    inner_cells.append((x, y))
        return angle + delta

    # 1. Carve outer ring (R - 9.5 .. R - 3.5) and middle ring (R*0.48 .. R*0.52) and center room
    outer_ring_cells: list[tuple[int, int]] = []
    inner_cells: list[tuple[int, int]] = []
    exit_cells: set[tuple[int, int]] = set()

    r_out_hi = R - 3.5
    r_out_lo = R - 9.5
    r_mid_hi = R * 0.52
    r_mid_lo = R * 0.47

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            d = math.hypot(x - cx, y - cy)
            if r_out_lo <= d <= r_out_hi:
                grid[idx(x, y)] = CELL
                outer_ring_cells.append((x, y))
            elif r_mid_lo <= d <= r_mid_hi:
                grid[idx(x, y)] = CELL
                inner_cells.append((x, y))
            elif d <= 4.5:
                grid[idx(x, y)] = CELL
                inner_cells.append((x, y))

    # Center 3x3 evacuation cells
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ex, ey = cx + dx, cy + dy
            grid[idx(ex, ey)] = EXIT
            exit_cells.add((ex, ey))

    # 2. Carve radial spokes + meandering maze passages (outer -> mid -> center)
    # Mix of full through-spokes (4-6) and partial/dead-end branches (14-20) so it feels like a real maze!
    num_outer_branches = rng.randint(18, 24)
    through_indices = set(rng.sample(range(num_outer_branches), rng.randint(4, 6)))
    for i in range(num_outer_branches):
        base_ang = (2.0 * math.pi * i / num_outer_branches) + rng.uniform(-0.08, 0.08)
        target_r = r_mid_lo if i in through_indices else rng.uniform(r_mid_hi + 8.0, r_out_lo - 10.0)
        cur_r = r_out_lo + 1.0
        cur_ang = base_ang
        while cur_r >= target_r:
            px = int(round(cx + cur_r * math.cos(cur_ang)))
            py = int(round(cy + cur_r * math.sin(cur_ang)))
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    if abs(ox) + abs(oy) <= 1:
                        nx, ny = px + ox, py + oy
                        if 1 <= nx < w - 1 and 1 <= ny < h - 1 and grid[idx(nx, ny)] == WALL:
                            grid[idx(nx, ny)] = CELL
                            inner_cells.append((nx, ny))
            # Occasional tangential jog (maze turns!)
            if rng.random() < 0.22:
                jog = rng.choice((-1, 1)) * rng.uniform(0.03, 0.07)
                steps_j = rng.randint(3, 7)
                cur_ang = bend(cur_r, cur_ang, jog, steps_j)
            cur_r -= 0.85

    # Inner spokes: middle ring -> center (3-4 true paths + 6 dead ends)
    num_inner_branches = rng.randint(9, 13)
    center_through = set(rng.sample(range(num_inner_branches), rng.randint(3, 4)))
    for i in range(num_inner_branches):
        base_ang = (2.0 * math.pi * i / num_inner_branches) + rng.uniform(-0.12, 0.12)
        target_r = 2.0 if i in center_through else rng.uniform(14.0, r_mid_lo - 8.0)
        cur_r = r_mid_lo + 1.0
        cur_ang = base_ang
        while cur_r >= target_r:
            px = int(round(cx + cur_r * math.cos(cur_ang)))
            py = int(round(cy + cur_r * math.sin(cur_ang)))
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    if abs(ox) + abs(oy) <= 1:
                        nx, ny = px + ox, py + oy
                        if 1 <= nx < w - 1 and 1 <= ny < h - 1 and grid[idx(nx, ny)] == WALL:
                            grid[idx(nx, ny)] = CELL
                            inner_cells.append((nx, ny))
            if rng.random() < 0.25:
                cur_ang = bend(cur_r, cur_ang, rng.choice((-1, 1)) * rng.uniform(0.05, 0.12))
            cur_r -= 0.85

    # Add a few random pillar walls inside outer ring (like real maps have slight outer-ring obstacles)
    for _ in range(rng.randint(10, 18)):
        ang = rng.uniform(0, 2.0 * math.pi)
        rr = rng.uniform(r_out_lo + 1.5, r_out_hi - 1.5)
        wx, wy = int(round(cx + rr * math.cos(ang))), int(round(cy + rr * math.sin(ang)))
        if 2 <= wx < w - 2 and 2 <= wy < h - 2:
            grid[idx(wx, wy)] = WALL

    # 3. Create 18 perimeter spawn pockets along the outer edge (R - 2.5 .. R - 0.8)
    spawn_rooms: list[list[tuple[int, int]]] = []
    num_spawns = 18
    all_spawn_cells: set[tuple[int, int]] = set()
    for i in range(num_spawns):
        ang = 2.0 * math.pi * i / num_spawns + rng.uniform(-0.04, 0.04)
        sr = R - 2.2
        sx = int(round(cx + sr * math.cos(ang)))
        sy = int(round(cy + sr * math.sin(ang)))
        room: list[tuple[int, int]] = []
        # 3x3 spawn pocket connected inward to the outer ring
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                px, py = sx + dx, sy + dy
                if 1 <= px < w - 1 and 1 <= py < h - 1:
                    grid[idx(px, py)] = SPAWN
                    room.append((px, py))
                    all_spawn_cells.add((px, py))
        # Ensure doorway inward into outer ring is open CELL
        for step in range(1, 6):
            dx_in = int(round(sx - step * math.cos(ang)))
            dy_in = int(round(sy - step * math.sin(ang)))
            if 1 <= dx_in < w - 1 and 1 <= dy_in < h - 1:
                if grid[idx(dx_in, dy_in)] == WALL:
                    grid[idx(dx_in, dy_in)] = CELL
                    outer_ring_cells.append((dx_in, dy_in))
        if len(room) >= 5:
            spawn_rooms.append(room)

    # Collect clean passable lists
    passable_cells = [
        (x, y) for y in range(1, h - 1) for x in range(1, w - 1)
        if grid[idx(x, y)] in (CELL, EXIT)
    ]
    outer_clean = [
        (x, y) for (x, y) in set(outer_ring_cells)
        if grid[idx(x, y)] == CELL
    ]
    inner_clean = [
        (x, y) for (x, y) in set(inner_cells)
        if grid[idx(x, y)] == CELL
    ]

    # 4. Place traps (only >= 19 cells from any spawn cell, mostly in inner maze + sparse outer!)
    def far_from_spawn(px: int, py: int) -> bool:
        for room in spawn_rooms:
            rx, ry = room[len(room) // 2]
            if abs(px - rx) + abs(py - ry) < 19:
                return False
        return True

    trap_candidates = [p for p in inner_clean if far_from_spawn(*p)]
    rng.shuffle(trap_candidates)
    n_hatches = min(len(trap_candidates) // 18, rng.randint(45, 75))
    n_teleports = min(len(trap_candidates) // 28, rng.randint(25, 45))
    hatches = set(trap_candidates[:n_hatches])
    teleports = set(trap_candidates[n_hatches:n_hatches + n_teleports])

    # Add sparse rolling balls on long straight corridors (mostly inner, a few outer)
    initial_balls: list[tuple[int, int, str]] = []
    ball_candidates = [p for p in inner_clean if p not in hatches and p not in teleports and far_from_spawn(*p)]
    rng.shuffle(ball_candidates)
    for bx, by in ball_candidates[:16]:
        # Pick direction with at least 4 open cells
        for face, (dx, dy) in (("right", (1, 0)), ("left", (-1, 0)), ("down", (0, 1)), ("up", (0, -1))):
            if all(grid[idx(bx + dx * k, by + dy * k)] == CELL for k in range(1, 5)
                   if 1 <= bx + dx * k < w - 1 and 1 <= by + dy * k < h - 1):
                initial_balls.append((bx, by, face))
                for sign in (-1, 1):
                    tx, ty = bx, by
                    while 0 <= tx < w and 0 <= ty < h and grid[idx(tx, ty)] != WALL:
                        hatches.discard((tx, ty))
                        teleports.discard((tx, ty))
                        tx, ty = tx + sign * dx, ty + sign * dy
                break

    # 5. Place realistic initial loot (outer ring + rich inner maze coins/gear)
    initial_loot: dict[tuple[int, int, str], int] = {}
    rng.shuffle(outer_clean)
    rng.shuffle(inner_clean)
    # Outer ring gear & cheese & occasional coins
    outer_spec = [
        ("boots", 14), ("armor", 14), ("cheese", 28), ("belt", 10), ("cap", 12), ("coin", 24),
    ]
    oi = 0
    for kind, cnt in outer_spec:
        for _ in range(cnt):
            if oi >= len(outer_clean):
                break
            lx, ly = outer_clean[oi]
            oi += 1
            initial_loot[(lx, ly, kind)] = 1
    # Inner maze rich coins, cheese, caps, belts
    inner_spec = [
        ("coin", 95), ("cheese", 40), ("cap", 20), ("belt", 16), ("boots", 12), ("armor", 10),
    ]
    ii = 0
    for kind, cnt in inner_spec:
        for _ in range(cnt):
            if ii >= len(inner_clean):
                break
            lx, ly = inner_clean[ii]
            ii += 1
            initial_loot[(lx, ly, kind)] = 1

    return SimMap(
        map_id=f"sim-{seed}",
        seed=seed,
        width=w,
        height=h,
        center_x=cx,
        center_y=cy,
        radius=R,
        grid=grid,
        spawn_rooms=spawn_rooms,
        exit_cells=exit_cells,
        hatches=hatches,
        teleports=teleports,
        initial_balls=initial_balls,
        initial_loot=initial_loot,
        passable_cells=passable_cells,
        outer_ring_cells=outer_clean,
        inner_cells=inner_clean,
    )
