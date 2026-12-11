from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from config import CELL, EXIT, SPAWN, UNKNOWN, WALL
from world import GRID_SIZE, KnownTrap, STRIDE, WorldState

MIN_LIVE_OBS_TO_MATCH = 20
MIN_MATCH_CELLS = 15
MAX_CONFLICTS_TO_KEEP = 1  # >= 2 conflicts triggers immediate purge


def _map_file_path(map_dir: Path, map_id: str) -> Path:
    return map_dir / f"map_{map_id}.npz"


def _compute_map_id(world: WorldState) -> str:
    w, h = world.arena_size or (0, 0)
    # Deterministic fingerprint from round_id + size for brand-new maps
    raw = f"{w}x{h}:{world.round_id}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def try_match_and_load(world: WorldState, map_dir: Path) -> bool:
    """
    Attempt to match the current live observations against saved maps in `map_dir`.
    Strict safety guarantee for random final maps:
      - Requires `arena_size` match, >= MIN_MATCH_CELLS overlapping live cells,
        and ZERO conflicts before loading.
      - Every loaded cell is tagged in `world.mem_origin` so any future live
        contradiction immediately triggers `validate_or_purge()`.
    """
    if world.mem_id is not None:
        return world.mem_valid
    if world.arena_size is None:
        return False
    live_total = len(world.known_cells) + len(world.known_walls)
    if live_total < MIN_LIVE_OBS_TO_MATCH:
        return False
    if not map_dir.exists():
        return False

    best_path: Path | None = None
    best_matches = 0
    best_data: dict[str, Any] | None = None

    grid = world.grid
    w, h = world.arena_size

    for path in sorted(map_dir.glob("map_*.npz"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            with np.load(path, allow_pickle=False) as npz:
                sz = tuple(int(v) for v in npz["arena_size"])
                if sz != (w, h):
                    continue
                idxs = npz["idxs"]
                vals = npz["vals"]
                if len(idxs) == 0:
                    continue
                matches = 0
                conflicts = 0
                # Check live observed cells against saved map
                for i in range(len(idxs)):
                    idx = int(idxs[i])
                    live_v = grid[idx]
                    if live_v == UNKNOWN:
                        continue
                    saved_v = int(vals[i])
                    if (live_v != WALL) == (saved_v != WALL):
                        matches += 1
                    else:
                        conflicts += 1
                        break
                if conflicts == 0 and matches >= MIN_MATCH_CELLS and matches > best_matches:
                    best_matches = matches
                    best_path = path
                    best_data = {
                        "idxs": idxs.copy(),
                        "vals": vals.copy(),
                        "trap_xy": npz["trap_xy"].copy() if "trap_xy" in npz else np.empty((0, 2), dtype=np.int32),
                        "trap_types": npz["trap_types"].copy() if "trap_types" in npz else np.empty((0,), dtype=np.int8),
                    }
        except Exception:
            continue

    if best_path is None or best_data is None:
        # Don't lock out matching forever on turn 1 if we haven't overlapped yet;
        # once we have >= 400 live cells without any match, treat as a brand-new map.
        if live_total >= 400:
            world.mem_id = _compute_map_id(world)
            world.mem_valid = False
        return False

    mem_origin = np.zeros(GRID_SIZE * STRIDE, dtype=np.bool_)
    idxs = best_data["idxs"]
    vals = best_data["vals"]
    loaded_cells = 0
    loaded_exits = 0

    for i in range(len(idxs)):
        idx = int(idxs[i])
        if grid[idx] != UNKNOWN:
            continue
        v = int(vals[i])
        if v == UNKNOWN:
            continue
        x = idx % STRIDE
        y = idx // STRIDE
        grid[idx] = v
        mem_origin[idx] = True
        loaded_cells += 1
        if v == WALL:
            world.known_walls.add((x, y))
        elif v == SPAWN:
            world.spawn_cells.add((x, y))
            world.known_cells.add((x, y))
        elif v == EXIT:
            world.exit_cells.add((x, y))
            world.known_cells.add((x, y))
            loaded_exits += 1
        else:
            world.known_cells.add((x, y))

    # Load remembered traps (disabled_until=0 -> assumed active until triggered)
    trap_xy = best_data["trap_xy"]
    trap_types = best_data["trap_types"]
    for i in range(len(trap_xy)):
        tx, ty = int(trap_xy[i, 0]), int(trap_xy[i, 1])
        if (tx, ty) not in world.known_traps:
            ttype = "teleport" if int(trap_types[i]) == 1 else "hatch"
            world.known_traps[(tx, ty)] = KnownTrap(x=tx, y=ty, trap_type=ttype, disabled_until=0)

    if world.exit_cells:
        world.center_x = sum(x for x, _ in world.exit_cells) / len(world.exit_cells)
        world.center_y = sum(y for _, y in world.exit_cells) / len(world.exit_cells)
        world.center_confidence = 100.0

    world.mem_origin = mem_origin
    world.mem_id = best_path.stem.replace("map_", "", 1)
    world.mem_valid = True
    world.mem_confirms = best_matches
    world.mem_conflicts = 0
    print(
        f"[MAPMEM] Loaded '{world.mem_id}' ({best_matches} live confirms, "
        f"+{loaded_cells} cells, {loaded_exits} exits, {len(trap_xy)} traps)",
        flush=True,
    )
    return True


def validate_or_purge(world: WorldState) -> bool:
    """
    Verify loaded memory against new live observations.
    If conflicts > MAX_CONFLICTS_TO_KEEP (e.g. random final map that coincidentally
    matched on spawn), purge ALL unconfirmed memory cells immediately!
    Returns True if memory was purged.
    """
    if not world.mem_valid or world.mem_origin is None:
        return False
    if world.mem_conflicts <= MAX_CONFLICTS_TO_KEEP:
        return False

    mem_origin = world.mem_origin
    grid = world.grid
    purged_idxs = np.flatnonzero(mem_origin)
    for idx in purged_idxs:
        i = int(idx)
        x = i % STRIDE
        y = i // STRIDE
        grid[i] = UNKNOWN
        world.known_cells.discard((x, y))
        world.known_walls.discard((x, y))
        world.spawn_cells.discard((x, y))
        world.exit_cells.discard((x, y))
        mem_origin[i] = False

    # Clear traps that were loaded from memory (disabled_until == 0)
    mem_traps = [pos for pos, t in world.known_traps.items() if t.disabled_until == 0]
    for pos in mem_traps:
        del world.known_traps[pos]

    if not world.exit_cells and world.arena_size is not None:
        world.center_x = (world.arena_size[0] - 1) / 2.0
        world.center_y = (world.arena_size[1] - 1) / 2.0
        world.center_confidence = 50.0

    print(
        f"[MAPMEM] CONFLICT DETECTED ({world.mem_conflicts} conflicts vs {world.mem_confirms} confirms) — "
        f"purged {len(purged_idxs)} memory cells! Switching to pure fresh-map mode.",
        flush=True,
    )
    world.mem_origin = None
    world.mem_valid = False
    world.mem_id = f"fresh_{_compute_map_id(world)}"
    return True


def save_map(world: WorldState, map_dir: Path) -> Path | None:
    """Save verified map geometry & traps to disk for reuse on repeated maps."""
    if world.arena_size is None:
        return None
    if len(world.known_cells) < 150:
        return None

    map_dir.mkdir(parents=True, exist_ok=True)
    map_id = world.mem_id
    if not map_id or map_id.startswith("fresh_"):
        map_id = _compute_map_id(world)
        world.mem_id = map_id

    grid_arr = np.frombuffer(world.grid, dtype=np.uint8)
    known_mask = grid_arr != UNKNOWN
    idxs = np.flatnonzero(known_mask).astype(np.int32)
    vals = grid_arr[idxs]

    if world.known_traps:
        trap_items = list(world.known_traps.values())
        trap_xy = np.array([[t.x, t.y] for t in trap_items], dtype=np.int32)
        trap_types = np.array([1 if t.trap_type == "teleport" else 0 for t in trap_items], dtype=np.int8)
    else:
        trap_xy = np.empty((0, 2), dtype=np.int32)
        trap_types = np.empty((0,), dtype=np.int8)

    out_path = _map_file_path(map_dir, map_id)
    tmp_path = map_dir / f".tmp_{map_id}.npz"
    np.savez_compressed(
        tmp_path,
        arena_size=np.array(world.arena_size, dtype=np.int32),
        idxs=idxs,
        vals=vals,
        trap_xy=trap_xy,
        trap_types=trap_types,
    )
    tmp_path.replace(out_path)
    return out_path
