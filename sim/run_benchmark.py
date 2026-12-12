from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Ensure repo root is on sys.path in worker subprocesses
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.engine import DatsEscapeSimulator
from sim.mapgen import generate_map
from sim.opponents import build_realistic_lobby


def run_single_map(args: tuple[int, int, int, str, str, int | None]) -> dict[str, Any]:
    map_idx, seed, turns, mode, out_dir_str, fixed_size = args
    t0 = time.monotonic()
    size = fixed_size or 221 + (map_idx % 5) * 16
    sim_map = generate_map(seed=seed, size=size)
    agents = build_realistic_lobby(our_mode=mode)
    sim = DatsEscapeSimulator(sim_map=sim_map, agents=agents, max_turns=turns, seed=seed * 31 + 7)

    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"map_{map_idx:02d}_seed{seed}.jsonl"

    roles_cnt: collections.Counter[str] = collections.Counter()
    dash_res: collections.Counter[str] = collections.Counter()
    mv_reasons: collections.Counter[str] = collections.Counter()
    same_target: collections.Counter[int] = collections.Counter()
    death_roles: collections.Counter[str] = collections.Counter()
    prev_mice: dict[str, dict[str, Any]] = {}
    prev_roles: dict[str, str] = {}
    our_wrapper = agents["sthudel"]

    with log_path.open("w", encoding="utf-8") as lf:
        lf.write(json.dumps({"event": "sim_start", "mapId": sim_map.map_id, "size": [size, size], "mode": mode, "turns": turns}) + "\n")
        for _ in range(turns):
            rec = sim.step(record_team="sthudel")
            if rec is None:
                continue
            cur_roles = dict(our_wrapper.brain.mouse_roles)
            rec["roles"] = {m["id"]: cur_roles.get(m["id"], "?") for m in rec["ownMice"]}
            lf.write(json.dumps(rec) + "\n")

            for r in rec["roles"].values():
                roles_cnt[r] += 1
            dcmds = [c for c in ((rec.get("command") or {}).get("mice") or []) if "target" in c]
            if dcmds:
                for _, cnt in collections.Counter(c["target"] for c in dcmds).items():
                    same_target[cnt] += 1
            cur_map = {m["id"]: m for m in rec["ownMice"]}
            mvs_map = {mv["mouseId"]: mv for mv in (rec.get("moves") or [])}
            for mv in rec.get("moves") or []:
                mv_reasons[mv.get("reason") or "ok"] += 1
                if mv.get("action") == "dash":
                    k = "hit" if mv.get("completed") else f"miss:{mv.get('reason')}"
                    dash_res[k] += 1
            for mid, pm in prev_mice.items():
                if mid not in cur_map:
                    mv = mvs_map.get(mid, {})
                    death_roles[f"{prev_roles.get(mid, '?')}/{mv.get('reason', 'dead')}"] += 1
            prev_mice = cur_map
            prev_roles = rec["roles"]

        rankings = sim.finalize_end_of_round()
        board = [
            {
                "rank": i + 1,
                "team": s.name,
                "score": s.score,
                "kills": s.kills,
                "deaths": s.deaths,
                "kd": round(s.kills / max(1, s.deaths), 2),
                "coins": s.coins_evacuated,
                "stolen_picked": s.stolen_picked,
                "stolen_evacuated": s.stolen_evacuated,
                "evacs": s.mice_evacuated,
                "traps": s.trap_hits,
                "ballDeaths": s.ball_deaths,
                "dist": s.distance,
            }
            for i, s in enumerate(rankings)
        ]
        lf.write(json.dumps({"event": "sim_end", "scoreboard": board}) + "\n")

    me = next(r for r in board if r["team"] == "sthudel")
    elapsed = time.monotonic() - t0
    return {
        "map_idx": map_idx,
        "seed": seed,
        "size": size,
        "elapsed_s": round(elapsed, 2),
        "me": me,
        "top3": board[:3],
        "scoreboard": board,
        "roles": dict(roles_cnt.most_common(10)),
        "dash_res": dict(dash_res),
        "mv_reasons": dict(mv_reasons),
        "same_target": dict(sorted(same_target.items())),
        "death_roles": dict(death_roles.most_common(8)),
        "log_path": str(log_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run independent DatsEscape benchmark matches")
    parser.add_argument("--maps", type=int, default=10)
    parser.add_argument("--turns", type=int, default=450)
    parser.add_argument("--mode", default="wolfpack", choices=["heist", "wolfpack", "adaptive", "hybrid"])
    parser.add_argument("--seed", type=int, default=1001, help="first map seed, increments by 17")
    parser.add_argument("--size", type=int, help="fixed odd map size (121..1199)")
    parser.add_argument("--tag", help="output folder name (default: strategy name)")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--output", type=Path, default=ROOT / "sim_logs")
    args = parser.parse_args()
    if not args.tag:
        args.tag = args.mode
    if min(args.maps, args.turns, args.workers) < 1:
        parser.error("--maps, --turns and --workers must be positive")
    if args.size is not None and not (121 <= args.size < 1200 and args.size % 2):
        parser.error("--size must be odd and between 121 and 1199")

    out_dir = args.output.resolve() / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(i + 1, args.seed + i * 17, args.turns, args.mode, str(out_dir), args.size)
             for i in range(args.maps)]

    t_all = time.monotonic()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, args.maps)) as ex:
        futs = [ex.submit(run_single_map, task) for task in tasks]
        for f in as_completed(futs):
            res = f.result()
            results.append(res)
            me = res["me"]
            t1 = res["top3"][0]
            print(
                f"[Map {res['map_idx']:02d} {res['size']}x{res['size']} {res['elapsed_s']:4.1f}s] "
                f"sthudel=#{me['rank']:2d} pts={me['score']:3d} K={me['kills']:3d} D={me['deaths']:2d} KD={me['kd']:.2f} "
                f"c={me['coins']:2d} evac={me['evacs']:2d} tr={me['traps']:2d} | #1={t1['team']}({t1['score']}pts {t1['kills']}K/{t1['deaths']}D c={t1['coins']})",
                flush=True,
            )

    results.sort(key=lambda r: r["map_idx"])

    # Aggregate tournament standings across all 10 maps
    agg: dict[str, dict[str, Any]] = {}
    ranks_by_team: dict[str, list[int]] = collections.defaultdict(list)
    for res in results:
        for row in res["scoreboard"]:
            t = row["team"]
            ranks_by_team[t].append(row["rank"])
            a = agg.setdefault(t, {"pts": 0, "kills": 0, "deaths": 0, "coins": 0, "evacs": 0, "traps": 0, "wins": 0, "top3": 0})
            a["pts"] += row["score"]
            a["kills"] += row["kills"]
            a["deaths"] += row["deaths"]
            a["coins"] += row["coins"]
            for key in ("stolen_picked", "stolen_evacuated"):
                a[key] = a.get(key, 0) + row[key]
            a["evacs"] += row["evacs"]
            a["traps"] += row["traps"]
            if row["rank"] == 1:
                a["wins"] += 1
            if row["rank"] <= 3:
                a["top3"] += 1

    print(f"\n================ {args.maps}-MAP TOURNAMENT SUMMARY ({args.tag}, {time.monotonic() - t_all:.1f}s) ================")
    ranked = sorted(agg.items(), key=lambda kv: (kv[1]["pts"], kv[1]["kills"]), reverse=True)
    for i, (tname, a) in enumerate(ranked, 1):
        avg_r = sum(ranks_by_team[tname]) / len(ranks_by_team[tname])
        kd = a["kills"] / max(1, a["deaths"])
        mark = "  <=== US" if tname == "sthudel" else ""
        print(
            f"{i:2d}. {tname:14s} total_pts={a['pts']:4d} avg_rank={avg_r:4.1f} wins={a['wins']:2d} top3={a['top3']:2d} "
            f"K={a['kills']:4d} D={a['deaths']:3d} KD={kd:.2f} coins={a['coins']:3d} "
            f"stolen_banked={a['stolen_evacuated']:3d}/{a['stolen_picked']} "
            f"evacs={a['evacs']:3d} traps={a['traps']:3d}{mark}"
        )

    # Aggregate sthudel diagnostics
    tot_dash: collections.Counter[str] = collections.Counter()
    tot_roles: collections.Counter[str] = collections.Counter()
    tot_deaths: collections.Counter[str] = collections.Counter()
    tot_focus: collections.Counter[int] = collections.Counter()
    tot_mv: collections.Counter[str] = collections.Counter()
    for res in results:
        tot_dash.update(res["dash_res"])
        tot_roles.update(res["roles"])
        tot_deaths.update(res["death_roles"])
        tot_focus.update(res["same_target"])
        tot_mv.update(res["mv_reasons"])

    summary = {
        "tag": args.tag,
        "maps": args.maps,
        "turns": args.turns,
        "mode": args.mode,
        "standings": [{"team": t, **a, "avg_rank": round(sum(ranks_by_team[t]) / len(ranks_by_team[t]), 2)} for t, a in ranked],
        "sthudel_diagnostics": {
            "dash_res": dict(tot_dash),
            "roles": dict(tot_roles.most_common(12)),
            "death_roles": dict(tot_deaths.most_common(10)),
            "same_target_focus": dict(sorted(tot_focus.items())),
            "mv_reasons": dict(tot_mv),
        },
        "per_map": [
            {"map_idx": r["map_idx"], "seed": r["seed"], "size": r["size"], "me": r["me"], "top3": r["top3"], "log_path": r["log_path"]}
            for r in results
        ],
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== sthudel {args.maps}-map diagnostics ===")
    print("  dash_res:", dict(tot_dash))
    print("  focus:", dict(sorted(tot_focus.items())))
    print("  death_roles:", dict(tot_deaths.most_common(8)))
    print("  mv_reasons:", dict(tot_mv))
    print("  roles:", tot_roles.most_common(10))
    print(f"Saved full summary + {args.maps} match JSONLs to: {out_dir}")


if __name__ == "__main__":
    main()
