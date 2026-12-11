from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import orjson

from api import RateLimitedAPI
from brain import SquadBrain
from config import BotConfig
from visualizer import LiveVisualizer
from world import WorldState


def sync_round_schedule(api: RateLimitedAPI, world: WorldState) -> tuple[bool, float]:
    """Check /api/rounds and update world.round_end_ts. Returns (is_active, wait_seconds)."""
    try:
        code, data = api.get_rounds()
    except Exception as e:
        print(f"[ROUNDS] error: {e}", flush=True)
        return True, 1.0

    if code != 200 or not isinstance(data, dict):
        return True, 1.0

    rounds = data.get("rounds") or []
    now_str = data.get("now")
    now_srv = api.parse_iso_utc(now_str) if now_str else time.time()
    local_now = time.time()
    skew = local_now - now_srv

    for r in rounds:
        if r.get("status") == "active":
            end_str = r.get("endAt")
            if end_str:
                world.round_end_ts = api.parse_iso_utc(end_str) + skew
            return True, 0.0

    # Find next pending round
    soonest = 15.0
    for r in rounds:
        if r.get("status") in ("pending", "scheduled", "upcoming"):
            start_str = r.get("startAt")
            if start_str:
                dt = api.parse_iso_utc(start_str) - now_srv
                if dt > 0:
                    soonest = min(soonest, dt)
    return False, max(1.0, min(soonest, 15.0))


def main() -> None:
    parser = argparse.ArgumentParser(description="DatsEscape Top-1 Bot")
    parser.add_argument("--env", choices=["test", "prod"], default=None)
    parser.add_argument("--mode", choices=["wolfpack", "hybrid"], default="wolfpack")
    parser.add_argument("--no-viz", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-turns", type=int, default=0, help="Stop after N turns (0=forever)")
    args = parser.parse_args()

    cfg = BotConfig.from_env(env_override=args.env)
    cfg.enable_viz = not args.no_viz
    cfg.viz_port = args.port
    cfg.log_dir.mkdir(parents=True, exist_ok=True)

    api = RateLimitedAPI(cfg)
    world = WorldState()
    brain = SquadBrain(mode=args.mode)

    viz: LiveVisualizer | None = None
    if cfg.enable_viz:
        try:
            viz = LiveVisualizer(port=cfg.viz_port)
            viz.start()
            print(f"[VIZ] Live radar running at http://127.0.0.1:{cfg.viz_port}", flush=True)
        except Exception as e:
            print(f"[VIZ] Could not start visualizer: {e}", flush=True)
            viz = None

    print(f"[BOT] Starting on {cfg.env.upper()} ({cfg.base_url}) mode={args.mode}", flush=True)

    last_turn_acted = -1
    last_round_id = ""
    last_schedule_check = 0.0
    turns_played = 0
    seen_special_keys: set[str] = set()

    try:
        while True:
            now_mono = time.monotonic()
            if now_mono - last_schedule_check > 45.0:
                active, wait_s = sync_round_schedule(api, world)
                last_schedule_check = time.monotonic()
                if not active:
                    print(f"[ROUNDS] No active round, waiting {wait_s:.1f}s...", flush=True)
                    time.sleep(wait_s)
                    continue

            try:
                code, arena = api.get_arena()
            except Exception as e:
                print(f"[API] GET /arena exception: {e}", flush=True)
                time.sleep(0.5)
                continue

            if code != 200 or not isinstance(arena, dict) or "roundId" not in arena:
                print(f"[API] GET /arena HTTP {code}: {arena}", flush=True)
                last_schedule_check = 0.0  # re-check schedule
                time.sleep(1.0)
                continue

            # Log any unexpected keys we haven't seen yet!
            new_keys = set(arena.keys()) - seen_special_keys
            if new_keys:
                seen_special_keys |= new_keys
                print(f"[SCHEMA] Observed arena keys: {sorted(seen_special_keys)}", flush=True)

            rid = str(arena.get("roundId", ""))
            tno = int(arena.get("turnNo", -1))
            next_in = float(arena.get("nextTurnIn", 1.0))

            if rid != last_round_id:
                print(f"[ROUND] New round detected: {rid} (turn {tno})", flush=True)
                world = WorldState(round_id=rid)
                brain.reset(rid)
                last_round_id = rid
                last_turn_acted = -1
                sync_round_schedule(api, world)
                last_schedule_check = time.monotonic()

            if tno == last_turn_acted:
                # We polled before server ticked to next turn; wait smoothly
                sleep_s = min(max(next_in + 0.04, 0.12), 0.7)
                time.sleep(sleep_s)
                continue

            t_think0 = time.monotonic()
            now_ts = time.time()
            world.update(arena, now_ts)

            # Save snapshot on first observation of any new schema key, traps, or invalid moves
            if new_keys or world.last_trap_events or world.had_invalid_move:
                snap_file = cfg.log_dir / f"snap_{rid}_t{tno}.json"
                snap_file.write_bytes(orjson.dumps(arena))

            # If we had an invalid move last turn, fetch /api/logs to diagnose immediately!
            if world.had_invalid_move:
                lcode, logs = api.get_logs()
                print(f"[INVALID MOVE!] /api/logs ({lcode}): {logs[-5:]}", flush=True)

            payload = brain.decide(world, now_ts)
            think_ms = (time.monotonic() - t_think0) * 1000.0

            # Send POST /api/move
            move_ok = True
            if payload.get("mice") or payload.get("recall"):
                try:
                    mcode, mresp = api.post_move(payload)
                    if mcode != 200 or (isinstance(mresp, dict) and mresp.get("errors")):
                        print(f"[MOVE ERR] HTTP {mcode} t={tno}: {mresp}", flush=True)
                        move_ok = False
                except Exception as e:
                    print(f"[MOVE EXC] t={tno}: {e}", flush=True)
                    move_ok = False

            last_turn_acted = tno
            turns_played += 1

            turns_left = world.turns_left(now_ts)
            if viz:
                viz.update(world, brain, turns_left, api.last_rtt_ms, think_ms)

            # Concise high-signal telemetry line
            mice_summary = " ".join(
                f"{m.id[:4]}({m.x},{m.y},hp={m.hp},c={m.coins}/{m.max_coins},g={m.boots}{m.belt}{m.armor}{m.cap},{brain.mouse_roles.get(m.id,'?')})"
                for m in world.mice.values()
            )
            print(
                f"T{tno:03d} (-{turns_left:03d}) | score~{world.estimated_score} | "
                f"cells={len(world.known_cells)} loot={len(world.loot)} en={len(world.enemies)} balls={len(world.balls)} | "
                f"C=({world.center_x:.0f},{world.center_y:.0f}) | "
                f"{think_ms:.0f}ms rtt={api.last_rtt_ms:.0f}ms | {mice_summary}",
                flush=True,
            )

            if args.max_turns > 0 and turns_played >= args.max_turns:
                print(f"[BOT] Reached max_turns={args.max_turns}, stopping.", flush=True)
                break

            # Sleep until slightly after nextTurnIn
            elapsed_since_get = time.monotonic() - t_think0
            sleep_s = max(0.08, next_in - elapsed_since_get + 0.06)
            time.sleep(min(sleep_s, 1.5))

    except KeyboardInterrupt:
        print("[BOT] Interrupted by user.", flush=True)
    finally:
        if viz:
            viz.stop()
        api.close()


if __name__ == "__main__":
    main()
