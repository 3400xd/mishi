import json
import os
from pathlib import Path
import unittest

from brain import SquadBrain
from config import CELL, EXIT, WALL
from heist import assign
from sim.engine import DatsEscapeSimulator, SimMouse
from sim.mapgen import generate_map
from sim.opponents import RealSquadWrapper
from world import WorldState


def mouse(mid, x, coins=0, y=30, **fields):
    return {"id": mid, "position": [x, y], "speed": 8, "facing": "right",
            "pocket": {"coins": coins}, **fields}


class HeistTests(unittest.TestCase):
    def setUp(self):
        self.brain = SquadBrain("heist")
        self.world = WorldState("farm")
        self.arena = {
            "roundId": "farm", "turnNo": 10, "size": [61, 61],
            "cells": [[x, 30] for x in range(1, 33)],
            "evacuationCells": [[30, 30]],
        }

    def tick(self, mice, turns=200, **items):
        self.arena["turnNo"] += 1
        self.world.update({**self.arena, "mice": mice, **items}, 0.0)
        self.world.round_end_ts = 1.5 * turns
        payload = self.brain.decide(self.world, 0.0)
        self.assertNotIn("recall", payload)
        self.assertEqual(payload["turnNo"], self.world.turn_no)
        return {cmd["id"]: cmd for cmd in payload["mice"]}

    def test_assignment_beats_greedy(self):
        a, b = (1, 2), (3, 4)
        self.assertEqual(assign({"a": {a: 9, b: 8}, "b": {a: 8}}), {"a": b, "b": a})

    def test_seven_distinct_coin_endpoints(self):
        mice = [mouse(str(y), 5, y=y) for y in range(27, 34)]
        tiles = [[9, y] for y in range(27, 34)]
        commands = self.tick(mice, cells=[[x, y] for y in range(27, 34) for x in range(4, 31)],
                             coins=tiles)
        self.assertEqual(sorted(c["path"][-1] for c in commands.values()), tiles)
        self.assertEqual(len(commands), 7)

    def test_stack_count_and_belt(self):
        tiles = [[9, 30], [11, 30], [11, 30]]
        c = self.tick([mouse("a", 5, 5, equipment={"belt": 1})], coins=tiles)
        self.assertEqual(c["a"]["path"][-1], [11, 30])
        self.assertEqual(self.world.loot[11, 30, "coin"].amount, 2)

    def test_full_and_wounded_return(self):
        for m in (mouse("a", 14, 5), mouse("a", 14, 1, hp=50)):
            self.setUp()
            c = self.tick([m], coins=[[15, 30]] * 4)
            self.assertEqual(c["a"]["path"][-1], [22, 30])
            self.assertEqual(self.brain.mouse_roles["a"], "EVAC_EXIT")

    def test_deadline_forbids_extra_pickup(self):
        c = self.tick([mouse("a", 14, 2)], turns=2, coins=[[15, 30]] * 5)
        self.assertEqual(c["a"]["path"][-1], [22, 30])
        c = self.tick([mouse("a", 22, 2)], turns=1, evacuationCells=[])
        self.assertEqual(c["a"]["path"][-1], [30, 30])

    def test_no_heal_instead_of_exact_two_turn_delivery(self):
        c = self.tick([mouse("a", 14, hp=50, pocket={"coins": 4, "cheese": 1})], turns=2)
        self.assertEqual(c["a"]["path"][-1], [22, 30])

    def test_multiple_exits_and_crowded_single_tile(self):
        mice = [mouse("a", 23, 3), mouse("b", 24, 5)]
        c = self.tick(mice)
        self.assertEqual(c["b"]["path"][-1], [30, 30])
        self.assertNotEqual(c["a"]["path"][-1], [30, 30])
        c = self.tick(mice, evacuationCells=[[29, 30], [30, 30]])
        self.assertEqual(sorted(cmd["path"][-1] for cmd in c.values()), [[29, 30], [30, 30]])

    def test_probe_center_without_exit_marker(self):
        c = self.tick([mouse("a", 24, 4)], evacuationCells=[])
        self.assertEqual(c["a"]["path"][-1], [30, 30])
        self.assertFalse(self.world.exit_cells)

    def test_avoid_ball_sweep(self):
        c = self.tick([mouse("a", 10, 4)], cells=[[x,y] for x in range(10,31) for y in (30,31)],
                      traps=[{"type": "ball", "facing": "right", "position": [12, 30]}])
        self.assertTrue(c["a"]["path"])
        self.assertFalse(set(map(tuple, c["a"]["path"])) & self.world.ball_danger_cells)

    def test_hatch_can_be_crossed_but_not_occupied_as_it_rearms(self):
        self.world.record_trap(18, 30, "hatch", 6)
        c = self.tick([mouse("a", 10, 5)])
        self.assertNotEqual(c["a"]["path"][-1], [18, 30])
        self.assertFalse(self.world.is_trap_active(18, 30))

    def test_opportunistic_same_turn_pickup(self):
        enemy = mouse("e", 11, 4, hp=50, seenBy=["a"])
        c = self.tick([mouse("a", 4), mouse("b", 5)], enemy=[enemy])
        self.assertEqual(c["a"]["target"], "e")
        self.assertEqual(c["a"]["path"][-2:], [[10, 30], [11, 30]])
        self.assertEqual(c["b"]["path"][-1], [11, 30])
        self.assertEqual(self.brain.mouse_roles["b"], "LOOT_STEAL")

    def test_only_teleport_blocks_a_sealed_corridor(self):
        self.arena["walls"] = [[x, y] for x in range(1, 33) for y in (29, 31)] + [[0, 30]]
        self.world.record_trap(15, 30, "teleport", 0)
        c = self.tick([mouse("a", 3, 5)])
        self.assertEqual(self.brain.mouse_roles["a"], "BREAK_OUT")
        self.assertEqual(c["a"]["path"][-1], [11, 30])
        c = self.tick([mouse("a", 11, 5)])
        self.assertEqual(c["a"]["path"][-1], [15, 30])

    def test_no_suicidal_hatch_when_trapped(self):
        self.arena["walls"] = [[x, y] for x in range(1, 33) for y in (29, 31)] + [[0, 30]]
        self.world.record_trap(15, 30, "hatch", 0)
        c = self.tick([mouse("a", 11, 5, hp=50)])
        self.assertNotIn([15, 30], c.get("a", {}).get("path", []))

    def test_safe_corridor_beats_teleport(self):
        self.world.record_trap(15, 30, "teleport", 0)
        c = self.tick([mouse("a", 11, 5)], cells=[[x,y] for x in range(11,31) for y in (30,31)])
        self.assertEqual(self.brain.mouse_roles["a"], "EVAC_EXIT")
        self.assertNotIn([15, 30], c["a"]["path"])

    def test_group_raid_uses_distinct_dash_endpoints(self):
        enemy = mouse("e", 11, 5, hp=80, seenBy=["a", "b", "c"])
        c = self.tick([mouse("a", 5), mouse("b", 11, y=27, facing="down"),
                       mouse("c", 6)], enemy=[enemy],
                      cells=[[x,y] for x in range(4,31) for y in range(27,31)])
        dashes = [cmd for cmd in c.values() if cmd.get("target") == "e"]
        self.assertEqual(len(dashes), 2)
        self.assertEqual(len({tuple(cmd["path"][-2]) for cmd in dashes}), 2)
        self.assertEqual(sum(r == "LOOT_STEAL" for r in self.brain.mouse_roles.values()), 1)

    def test_unavoidable_damage_is_healed_before_moving(self):
        c = self.tick([mouse("a", 8, hp=50, pocket={"coins": 4, "cheese": 1})],
                      enemy=[mouse("e", 5, 0, facing="right")])
        self.assertEqual(c["a"], {"id": "a", "heal": 1})

    def test_raids_require_cargo_visibility_and_no_immunity(self):
        for fields in ({"pocket": {}}, {"seenBy": []}, {"immunityTurns": 1},
                       {"equipment": {"armor": 1}}):
            enemy = mouse("e", 11, 4, hp=50, seenBy=["a"])
            enemy.update(fields)
            c = self.tick([mouse("a", 4)], enemy=[enemy])
            self.assertFalse(any("target" in cmd for cmd in c.values()))

    def test_raid_does_not_divert_courier_at_deadline(self):
        enemy = mouse("e", 13, 3, hp=50, seenBy=["a", "b"], facing="left")
        c = self.tick([mouse("a", 14, 4, facing="left"), mouse("b", 15, facing="left")],
                      enemy=[enemy], turns=2)
        self.assertEqual(c["a"]["path"][-1], [22, 30])

    def test_valuable_disappeared_enemy_bag(self):
        self.tick([mouse("a", 4)], enemy=[mouse("e", 10, 4)])
        c = self.tick([mouse("a", 5)], coins=[[6, 30]], bags=[{"position": [10, 30]}])
        self.assertEqual(c["a"]["path"][-1], [10, 30])
        self.tick([mouse("a", 10, 4)])
        self.assertNotIn((10, 30), self.brain.heist.bags)

    def test_stalled_path_changes_length(self):
        for _ in range(3):
            c = self.tick([mouse("a", 5, 4)])
        self.assertLess(len(c["a"]["path"]), 8)

    def test_resets_on_new_round(self):
        self.tick([mouse("a", 4)])
        self.assertTrue(self.brain.heist.home)
        self.brain.decide(WorldState("new"), 0)
        self.assertFalse(self.brain.heist.home)
        self.assertFalse(self.brain.heist.recent)


class SimulationTests(unittest.TestCase):
    def test_recorded_arenas(self):
        directory = Path(os.environ.get("DATS_SNAPSHOT_DIR", Path(__file__).with_name("logs")))
        snapshots = sorted(directory.glob("snap_*.json"))
        if not snapshots:
            self.skipTest("No captured arenas")
        for source in snapshots:
            with self.subTest(snapshot=source.name):
                arena = json.loads(source.read_bytes())
                w = WorldState(arena["roundId"])
                w.update(arena, 0)
                moves = SquadBrain("heist").decide(w, 0)["mice"]
                occupied = {m.pos for m in w.mice.values()}
                for cmd in moves:
                    occupied.remove(w.mice[cmd["id"]].pos)
                for cmd in moves:
                    m = w.mice[cmd["id"]]
                    pos = m.pos
                    path = cmd.get("path", [])
                    if "target" in cmd:
                        e = w.enemies[cmd["target"]]
                        self.assertIn(m.id, e.seen_by)
                        self.assertEqual(tuple(path[-1]), e.pos)
                        path = path[:-1]
                        limit = m.boosted_dash_range if cmd.get("boost") else m.max_dash_range
                    else:
                        limit = m.speed
                    self.assertLessEqual(len(path), limit)
                    for x, y in path:
                        self.assertEqual(abs(x - pos[0]) + abs(y - pos[1]), 1)
                        pos = x, y
                    self.assertNotIn(pos, occupied)
                    occupied.add(pos)

    def test_loot_enemy_and_bank_in_two_turns(self):
        arena = generate_map(37, 121)
        arena.initial_balls.clear()
        arena.initial_loot.clear()
        arena.hatches.clear()
        arena.teleports.clear()
        for x in range(40, 61):
            arena.set_cell(x, 60, CELL if x < 59 else EXIT)
            for y in (59, 61):
                arena.set_cell(x, y, WALL)
        bot = RealSquadWrapper("heist")
        sim = DatsEscapeSimulator(arena, {"us": bot, "other": lambda *_: {}}, max_turns=30)
        sim.mice = {
            "a": SimMouse("a", "us", 49, 60, facing="right"),
            "b": SimMouse("b", "us", 47, 60, facing="right"),
            "e": SimMouse("e", "other", 54, 60, facing="right", hp=50, coins=4),
        }
        sim.step()
        self.assertEqual(bot.world.turns_left(0.0), 30)
        self.assertEqual(sim.teams["us"].stolen_picked, 4)
        self.assertEqual(sim.teams["us"].stolen_evacuated, 0)
        sim.step()
        self.assertEqual(sim.teams["us"].stolen_evacuated, 4)
        self.assertEqual(sim.teams["us"].mice_evacuated, 2)
        self.assertEqual(sim.teams["us"].score, 63)

    def test_all_benchmark_spawns_reach_center(self):
        for i in range(1, 11):
            arena = generate_map(1001 + 17 * (i - 1), 221 + (i % 5) * 16)
            queue = list(arena.exit_cells)
            seen = set(queue)
            for x, y in queue:
                for p in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)):
                    if p not in seen and arena.cell(*p) in (CELL, EXIT):
                        seen.add(p)
                        queue.append(p)
            for room in arena.spawn_rooms:
                self.assertTrue(any((x+dx, y+dy) in seen for x, y in room
                                    for dx, dy in ((1,0), (-1,0), (0,1), (0,-1))), i)


if __name__ == "__main__":
    unittest.main()
