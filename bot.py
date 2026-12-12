from __future__ import annotations

import argparse
import re
import time
from typing import Any

import orjson

from api import RateLimitedAPI
from brain import SquadBrain
from config import BotConfig, SERVERS
from mapmem import save_map, try_match_and_load, validate_or_purge
from visualizer import LiveVisualizer
from world import WorldState


def check_prod_active(prod_api: RateLimitedAPI) -> tuple[bool, str]:
    """Check if production server has an active round (or one starting within 12s)."""
    try:
        code, data = prod_api.get_rounds()
    except Exception:
        return False, ""
    if code != 200 or not isinstance(data, dict):
        return False, ""
    rounds = data.get("rounds") or []
    now_str = data.get("now")
    now_srv = prod_api.parse_iso_utc(now_str) if now_str else time.time()
    for r in rounds:
        st = r.get("status", "")
        if st == "active":
            return True, str(r.get("name", "prod-active"))
        if st in ("pending", "scheduled", "upcoming") and r.get("startAt"):
            dt = prod_api.parse_iso_utc(r["startAt"]) - now_srv
            if 0 <= dt <= 15.0:
                return True, str(r.get("name", "prod-starting"))
    return False, ""


def sync_round_schedule(api: RateLimitedAPI, world: WorldState) -> tuple[bool, float]:
    """Check /api/rounds and update world.round_end_ts. Returns (is_active, wait_seconds)."""
    try:
        code, data = api.get_rounds()
    except Exception as e:
        print(f"[ROUNDS] error: {e}", flush=True)
        if "WinError 10013" in str(e):
            raise SystemExit("Windows denied network access. No connection to the game server.")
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

    soonest = 10.0
    for r in rounds:
        if r.get("status") in ("pending", "scheduled", "upcoming"):
            start_str = r.get("startAt")
            if start_str:
                dt = api.parse_iso_utc(start_str) - now_srv
                if dt > 0:
                    soonest = min(soonest, dt)
    return False, max(1.0, min(soonest, 10.0))


def main() -> None:
    parser = argparse.ArgumentParser(description="DatsEscape squad bot")
    parser.add_argument(
        "--env",
        choices=["auto", "test", "prod"],
        default="auto",
        help="'auto' plays test and automatically switches to prod the instant final rounds start!",
    )
    parser.add_argument("--mode", choices=["heist", "wolfpack", "hybrid", "adaptive"], default="heist")
    parser.add_argument("--no-viz", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--max-turns", type=int, default=0, help="Stop after N turns (0=forever)")
    args = parser.parse_args()

    auto_mode = args.env == "auto"
    initial_env = "test" if auto_mode else args.env
    cfg = BotConfig.from_env(env_override=initial_env)
    cfg.enable_viz = not args.no_viz
    cfg.viz_port = args.port
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    map_dir = cfg.log_dir / "maps"

    api = RateLimitedAPI(cfg)
    prod_watch_api: RateLimitedAPI | None = None
    if auto_mode:
        prod_cfg = BotConfig(token=cfg.token, env="prod", base_url=SERVERS["prod"])
        prod_watch_api = RateLimitedAPI(prod_cfg)

    world = WorldState()
    brain = SquadBrain(mode=args.mode)
    current_env = initial_env

    viz: LiveVisualizer | None = None
    if cfg.enable_viz:
        try:
            viz = LiveVisualizer(port=cfg.viz_port)
            viz.start()
            print(f"[VIZ] Live radar running at http://127.0.0.1:{cfg.viz_port}", flush=True)
        except Exception as e:
            print(f"[VIZ] Could not start visualizer: {e}", flush=True)
            viz = None

    print(
        f"[BOT] Starting on {current_env.upper()} ({cfg.base_url}) "
        f"mode={args.mode} auto_prod={auto_mode}",
        flush=True,
    )

    last_turn_acted = -1
    last_round_id = ""
    last_schedule_check = 0.0
    last_prod_watch = 0.0
    accepted_round = None
    turns_played = 0
    seen_special_keys: set[str] = set()
    round_log = None

    try:
        while True:
            now_mono = time.monotonic()

            # Auto-switch from TEST -> PROD the instant finals go live (poll every 8s with 15s pre-start window)!
            if auto_mode and current_env == "test" and prod_watch_api is not None:
                if now_mono - last_prod_watch > 8.0:
                    last_prod_watch = now_mono
                    is_prod_live, prod_rname = check_prod_active(prod_watch_api)
                    if is_prod_live:
                        print(
                            f"[AUTO-SWITCH] PRODUCTION FINAL ROUND '{prod_rname}' DETECTED! "
                            f"Switching immediately to PROD ({SERVERS['prod']})!",
                            flush=True,
                        )
                        api.close()
                        api = prod_watch_api
                        prod_watch_api = None
                        current_env = "prod"
                        world.round_end_ts = None
                        last_round_id = ""
                        last_turn_acted = -1
                        last_schedule_check = 0.0

            if now_mono - last_schedule_check > 40.0:
                active, wait_s = sync_round_schedule(api, world)
                last_schedule_check = time.monotonic()
                if not active:
                    print(f"[{current_env.upper()} ROUNDS] Waiting {wait_s:.1f}s for next round...", flush=True)
                    time.sleep(wait_s)
                    last_schedule_check = 0.0
                    continue

            try:
                code, arena = api.get_arena()
            except Exception as e:
                print(f"[API] GET /arena exception: {e}", flush=True)
                time.sleep(0.5)
                continue

            if code != 200 or not isinstance(arena, dict) or "roundId" not in arena:
                print(f"[API] GET /arena HTTP {code}: {arena}", flush=True)
                last_schedule_check = 0.0
                time.sleep(1.0)
                continue

            new_keys = set(arena.keys()) - seen_special_keys
            if new_keys:
                seen_special_keys |= new_keys
                print(f"[SCHEMA] Observed arena keys: {sorted(seen_special_keys)}", flush=True)

            rid = str(arena.get("roundId", ""))
            tno = int(arena.get("turnNo", -1))
            next_in = float(arena.get("nextTurnIn", 1.0))
            arena_received_at = time.monotonic()

            if rid != last_round_id:
                if last_round_id:
                    save_map(world, map_dir)
                print(f"[{current_env.upper()} ROUND] New round: {rid} (turn {tno})", flush=True)
                if round_log is not None:
                    round_log.close()
                safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", rid)
                round_log = (cfg.log_dir / f"round_{current_env}_{safe_id}.jsonl").open("ab")
                round_log.write(orjson.dumps({"event": "segment_start", "roundId": rid,
                                             "turnNo": tno, "mode": args.mode}) + b"\n")
                round_end_ts = world.round_end_ts
                world = WorldState(round_id=rid)
                if round_end_ts is not None and round_end_ts > time.time():
                    world.round_end_ts = round_end_ts
                brain.reset(rid)
                last_round_id = rid
                last_turn_acted = -1

            if tno == last_turn_acted:
                sleep_s = min(max(next_in + 0.04, 0.12), 0.7)
                time.sleep(sleep_s)
                continue

            t_think0 = time.monotonic()
            now_ts = time.time()
            world.update(arena, now_ts)
            if current_env != "prod":
                validate_or_purge(world)
                try_match_and_load(world, map_dir)

            payload = brain.decide(world, now_ts)
            think_ms = (time.monotonic() - t_think0) * 1000.0

            move_result = None
            remaining = next_in - (time.monotonic() - arena_received_at)
            if (payload.get("mice") or payload.get("recall")) and remaining < 0.035:
                move_result = {"skipped": "turn_deadline"}
                brain.last_paths.clear()
                brain.last_dash_targets.clear()
            elif payload.get("mice") or payload.get("recall"):
                try:
                    mcode, mresp = api.post_move(payload)
                    move_result = {"status": mcode, "errors": mresp.get("errors", []) if isinstance(mresp, dict) else []}
                    if mcode != 200 or (isinstance(mresp, dict) and mresp.get("errors")):
                        brain.last_paths.clear()
                        brain.last_dash_targets.clear()
                        print(f"[MOVE ERR] HTTP {mcode} t={tno}: {mresp}", flush=True)
                    elif isinstance(mresp, dict) and mresp.get("code") == 0 and accepted_round != rid:
                        accepted_round = rid
                        print(f"[{current_env.upper()} MOVE OK] round={rid} turn={tno} HTTP 200", flush=True)
                except Exception as e:
                    move_result = {"exception": type(e).__name__}
                    print(f"[MOVE EXC] t={tno}: {e}", flush=True)

            if new_keys or world.had_invalid_move:
                snap_file = cfg.log_dir / f"snap_{rid}_t{tno}.json"
                snap_file.write_bytes(orjson.dumps(arena))

            last_turn_acted = tno
            turns_played += 1
            if tno > 0 and tno % 40 == 0:
                save_map(world, map_dir)

            turns_left = world.turns_left(now_ts)
            if round_log is not None:
                round_log.write(orjson.dumps({
                    "event": "turn", "turnNo": tno, "turnsLeftEstimate": turns_left,
                    "scoreEstimate": world.estimated_score, "exitCells": sorted(world.exit_cells),
                    "scoutId": brain.scout_id, "scoutIds": list(brain.scout_ids),
                    "courierIds": sorted(brain.courier_ids),
                    "escortId": brain.escort.guard.id if brain.escort else None,
                    "escortedCourierId": brain.escort.courier.id if brain.escort else None,
                    "roles": {mid: brain.mouse_roles.get(mid) for mid in world.mice},
                    "ownMice": arena.get("mice", []), "moves": arena.get("moves", []),
                    "trapEvents": arena.get("trapEvents", []), "command": payload,
                    "submit": move_result, "thinkMs": round(think_ms, 2),
                }) + b"\n")
                round_log.flush()
            if viz:
                viz.update(world, brain, turns_left, api.last_rtt_ms, think_ms)

            mice_summary = " ".join(
                f"{m.id[:4]}({m.x},{m.y},hp={m.hp},c={m.coins}/{m.max_coins},g={m.boots}{m.belt}{m.armor}{m.cap},{brain.mouse_roles.get(m.id,'?')})"
                for m in world.mice.values()
            )
            print(
                f"[{current_env[0].upper()}] T{tno:03d} (-{turns_left:03d}) | score~{world.estimated_score} | "
                f"cells={len(world.known_cells)} loot={len(world.loot)} en={len(world.enemies)} | "
                f"{think_ms:.0f}ms rtt={api.last_rtt_ms:.0f}ms | {mice_summary}",
                flush=True,
            )

            if args.max_turns > 0 and turns_played >= args.max_turns:
                print(f"[BOT] Reached max_turns={args.max_turns}, stopping.", flush=True)
                break

            elapsed_since_get = time.monotonic() - t_think0
            sleep_s = max(0.08, next_in - elapsed_since_get + 0.06)
            time.sleep(min(sleep_s, 1.5))

    except KeyboardInterrupt:
        print("[BOT] Interrupted by user.", flush=True)
    finally:
        save_map(world, map_dir)
        if round_log is not None:
            round_log.close()
        if viz:
            viz.stop()
        if prod_watch_api is not None:
            prod_watch_api.close()
        api.close()


if __name__ == "__main__":
    main()
