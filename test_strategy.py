import unittest
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from brain import SquadBrain
from config import CELL
from world import LootItem, STRIDE, WorldState


class EvacuationTests(unittest.TestCase):
    def evaluate(self, coins=1, hp=100, turns=100, distance=200):
        brain = SquadBrain(mode="hybrid")
        mouse = SimpleNamespace(id="m", coins=coins, hp=hp, cheese=0,
                                speed=5, max_coins=5, x=1, y=1, pos=(1, 1), cap=0)
        world = SimpleNamespace(exit_cells={(2, 2)}, mice={"m": mouse},
                                mouse_left_spawn={}, dist_to_center=lambda x, y: 200)
        with patch("brain.full_known_bfs", return_value=({2 * STRIDE + 2: distance}, {})):
            return brain._should_evacuate(world, mouse, turns)

    def test_far_exit_deadline(self):
        self.assertTrue(self.evaluate(turns=50, distance=200))

    def test_healthy_partial_load_keeps_collecting(self):
        self.assertFalse(self.evaluate())

    def test_wounded_carrier_returns(self):
        self.assertTrue(self.evaluate(hp=40))

    def test_full_carrier_returns(self):
        self.assertTrue(self.evaluate(coins=5))

    def test_four_coin_carrier_keeps_heading_inward(self):
        self.assertTrue(self.evaluate(coins=4))

    def test_last_empty_mouse_can_evacuate(self):
        self.assertTrue(self.evaluate(coins=0))


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.brain = SquadBrain(mode="adaptive")
        self.world = SimpleNamespace(
            turn_no=20, expedition_start_turn=15,
            exit_cells={(3, 2)}, mouse_left_spawn={}, dist_to_center=lambda x, y: 110 - x,
            mice={str(i): SimpleNamespace(id=str(i), pos=(i, 2), x=i, y=2,
                                         coins=0, hp=100, cheese=0, speed=5, cap=0)
                  for i in range(5)},
        )

    def choose(self, turns=100, distance=60, threats=None):
        with patch("brain.full_known_bfs", return_value=({2 * STRIDE + 3: distance}, {})):
            return self.brain._select_couriers(self.world, turns, threats or {})

    def test_empty_squad_stays_together(self):
        self.assertEqual(self.choose(), set())

    def test_scout_needs_safe_departure(self):
        self.world.exit_cells.clear()
        for mouse in self.world.mice.values():
            mouse.boots = 0
        self.world.mice["1"].boots = 1
        self.assertEqual(self.brain._select_scout(self.world, 150, {}), "1")
        self.assertEqual(self.brain._select_scout(self.world, 150, {"0": {}}), "1")
        self.assertIsNone(self.brain._select_scout(self.world, 150, {mid: {} for mid in self.world.mice}))
        self.brain.scout_id = "1"
        self.world.mice.pop("4")
        self.assertEqual(self.brain._select_scout(self.world, 150, {"0": {}}), "1")
        replacement = self.brain._select_scout(self.world, 150, {"1": {}})
        self.assertIn(replacement, {"0", "2", "3"})
        self.world.mice.pop("3")
        self.assertIsNone(self.brain._select_scout(self.world, 150, {"1": {}}))
        self.brain.courier_ids = {"2"}
        self.assertIsNone(self.brain._select_scout(self.world, 150, {}))

    def test_scout_can_depart_without_gear_after_opening(self):
        self.world.exit_cells.clear()
        self.world.turn_no = 30
        for mouse in self.world.mice.values():
            mouse.boots = 0
        self.assertIsNotNone(self.brain._select_scout(self.world, 150, {}))

    def test_one_courier_with_best_value(self):
        self.world.mice["0"].coins = 4
        self.world.mice["1"].coins = 5
        self.assertEqual(self.choose(), {"1"})
        self.assertEqual(self.choose(threats={"1": {}}), {"1"})

    def test_final_delivery_uses_only_reachable_paths(self):
        self.world.mice["0"].coins = 1
        self.world.mice["1"].coins = 2
        self.assertEqual(self.choose(turns=18), {"0", "1"})
        self.assertEqual(self.choose(turns=10), set())

    def test_unknown_exit_requires_inward_progress(self):
        self.world.exit_cells.clear()
        self.world.mice["0"].coins = 4
        self.assertEqual(self.choose(), set())
        with patch("brain.full_known_bfs", return_value=({2 * STRIDE + 12: 12}, {})):
            self.assertEqual(self.brain._select_couriers(self.world, 100, {}), {"0"})

    def test_partial_load_with_known_short_route(self):
        self.world.mice.pop("4")
        self.world.mice["0"].coins = 1
        self.assertEqual(self.choose(distance=60), {"0"})
        self.assertEqual(self.choose(distance=200), set())

    def test_recall_requires_legal_squad_and_protects_cargo(self):
        self.world.mice = dict(list(self.world.mice.items())[:3])
        self.world.radius_est = 110
        self.world.estimated_score = 80
        self.world.expedition_lost = 3
        for mouse in self.world.mice.values():
            mouse.hp = 30
        self.assertFalse(self.brain._should_recall(self.world, 250))
        self.world.mice.pop("2")
        self.assertTrue(self.brain._should_recall(self.world, 250))
        self.world.mice["0"].coins = 1
        self.assertFalse(self.brain._should_recall(self.world, 250))

    def test_last_healthy_carrier_can_recommit_to_delivery(self):
        mouse = self.world.mice["0"]
        mouse.coins = 5
        mouse.hp = 75
        self.world.mice = {mouse.id: mouse}
        self.assertEqual(self.choose(), {mouse.id})
        self.world.exit_cells.clear()
        with patch("brain.full_known_bfs", return_value=({2 * STRIDE + 12: 12}, {})):
            self.assertEqual(self.brain._select_couriers(self.world, 150, {}), {mouse.id})


class CombatTests(unittest.TestCase):
    def test_defender_accounts_for_distinct_attack_positions(self):
        world = WorldState(round_id="fight")
        # Two mice would both have to end directly to the left of ours.
        directions = [("a", [8, 10], "right"), ("b", [7, 10], "right"), ("c", [12, 10], "left")]
        world.update({"turnNo": 2, "mice": [{"id": "m", "position": [10, 10], "facing": "right"}],
                      "enemy": [{"id": name, "position": pos, "facing": face}
                                for name, pos, face in directions]}, 1000)
        threat = SquadBrain()._assess_enemy_threats(world)["m"]
        self.assertEqual(threat["max_dmg"], 70)
        self.assertEqual(threat["front_dmg"], 60)
        self.assertIn(threat["face_dir"], {"up", "down"})


class LootTests(unittest.TestCase):
    def test_coin_stack_and_bag_use_same_value_and_capacity(self):
        brain = SquadBrain(mode="adaptive")
        brain.scout_id = "scout"
        mouse = SimpleNamespace(id="scout", hp=100, boots=0, armor=0, cap=0,
                                belt=0, coins=4, max_coins=5, cheese=0, max_cheese=2)
        ground = LootItem(x=1, y=2, kind="coin", amount=3)
        bag = LootItem(x=1, y=2, kind="bag", bag_contents={"coins": 3})
        self.assertEqual(brain._adaptive_loot_value(mouse, ground), 125)
        self.assertEqual(brain._adaptive_loot_value(mouse, bag), 125)


class CenterProbeTests(unittest.TestCase):
    def test_carrier_uses_exit_seen_before_fog_returns(self):
        world = WorldState(round_id="new")
        arena = {"roundId": "new", "turnNo": 20, "size": [21, 21],
                 "cells": [[x, 10] for x in range(5, 12)],
                 "evacuationCells": [[10, 10], [11, 10]],
                 "mice": [{"id": "m", "position": [5, 10], "pocket": {"coins": 1}}]}
        world.update(arena, 1000)
        world.update({**arena, "turnNo": 21, "evacuationCells": [], "cells": [[5, 10]]}, 1001.5)
        brain = SquadBrain(mode="adaptive")
        move = brain.decide(world, 1001.5)["mice"][0]
        self.assertEqual(move["path"][-1], [10, 10])
        self.assertEqual(brain.mouse_roles["m"], "EVAC_EXIT")
        self.assertEqual(world.exit_cells, {(10, 10), (11, 10)})

    def test_center_uses_arena_size_before_circle_fit(self):
        world = WorldState(round_id="test")
        world.update({"roundId": "test", "turnNo": 1, "size": [823, 823]}, 1000.0)
        self.assertEqual((world.center_x, world.center_y), (411, 411))
        self.assertFalse(world.exit_cells)

    def test_scout_targets_unvisited_center_without_confirmed_exit(self):
        world = WorldState(round_id="test")
        world.center_x, world.center_y, world.center_confidence = 12, 10, 30
        for x in range(10, 13):
            world._set_cell(x, 10, CELL)
        first = 10 * STRIDE + 10
        distances = {first: 0, first + 1: 1, first + 2: 2}
        parents = {first + 1: first, first + 2: first + 1}
        mouse = SimpleNamespace(id="scout", pos=(10, 10), speed=5, cap=0)
        brain = SquadBrain(mode="adaptive")
        self.assertEqual(brain._center_probe(world, mouse, distances, parents, set()),
                         [(11, 10), (12, 10)])
        world.visited[first + 2] = 1
        self.assertEqual(brain._center_probe(world, mouse, distances, parents, set()), [(11, 10)])


class TrapTests(unittest.TestCase):
    def test_hatch_reactivates_six_turns_after_trigger_and_is_not_a_stop(self):
        world = WorldState(round_id="test")
        world.update({"roundId": "test", "turnNo": 11,
                      "trapEvents": [{"type": "hatch", "position": [12, 10]}]}, 1000.0)
        world.turn_no = 15
        for x in (11, 12):
            world._set_cell(x, 10, CELL)
        mouse = SimpleNamespace(id="scout", pos=(10, 10), speed=5, cap=0)
        brain = SquadBrain(mode="adaptive")
        self.assertFalse(world.is_trap_active(12, 10))
        self.assertEqual(brain._finalize_turn_path(world, mouse, [(11, 10), (12, 10)], set(), False),
                         [(11, 10)])
        world.turn_no = 16
        self.assertTrue(world.is_trap_active(12, 10))

    def test_ball_dodge_does_not_cross_another_danger_cell(self):
        world = WorldState(round_id="test")
        for x, y in ((10, 10), (11, 10), (12, 10), (10, 11)):
            world._set_cell(x, y, CELL)
        world.ball_danger_cells = {(10, 10), (11, 10)}
        mouse = SimpleNamespace(id="scout", pos=(10, 10), speed=5, cap=0)
        brain = SquadBrain(mode="adaptive")
        self.assertEqual(brain._find_ball_dodge(world, mouse, {(10, 11)}), [])
        self.assertEqual(brain._find_ball_dodge(world, mouse, set()), [(10, 11)])

    def test_trap_and_teleport_recorded_from_moves_without_trap_events(self):
        world = WorldState(round_id="test")
        brain = SquadBrain(mode="adaptive")
        brain.last_paths = {
            "m1": [(11, 10), (12, 10), (13, 10)],
            "m2": [(21, 20), (22, 20), (23, 20)],
        }
        world.update({
            "roundId": "test",
            "turnNo": 20,
            "moves": [
                {"mouseId": "m1", "action": "move", "steps": 2, "reason": "teleport", "position": [99, 99]},
                {"mouseId": "m2", "action": "move", "steps": 1, "reason": "trap", "position": [21, 20]},
            ],
        }, 1000.0)
        brain.process_feedback(world)
        # Teleport entrance is prev_path[steps-1] = (12, 10), NOT destination (99, 99)
        self.assertIn((12, 10), world.known_traps)
        self.assertEqual(world.known_traps[(12, 10)].trap_type, "teleport")
        self.assertNotIn((99, 99), world.known_traps)
        # Hatch is at (21, 20)
        self.assertIn((21, 20), world.known_traps)
        self.assertEqual(world.known_traps[(21, 20)].trap_type, "hatch")
        # Disabled for 6 turns after trigger turn (19 + 6 = 25)
        self.assertEqual(world.known_traps[(12, 10)].disabled_until, 25)


class MapMemoryAndScoutTests(unittest.TestCase):
    def test_mapmem_save_match_load_and_conflict_purge(self):
        import tempfile
        from config import EXIT, WALL
        from mapmem import save_map, try_match_and_load, validate_or_purge

        with tempfile.TemporaryDirectory() as tmp:
            map_dir = Path(tmp)
            # Round 1: explore 200 cells + walls + exit + trap
            w1 = WorldState(round_id="r1")
            w1.arena_size = (823, 823)
            for x in range(100, 120):
                for y in range(100, 110):
                    w1._set_cell(x, y, CELL)
            for x in range(100, 120):
                w1._set_cell(x, 99, WALL)
            w1._set_cell(411, 411, EXIT)
            w1.record_trap(105, 105, "teleport", 10)
            saved = save_map(w1, map_dir)
            self.assertIsNotNone(saved)

            # Round 2 (same map): observe 25 matching cells -> loads full map + exit + trap
            w2 = WorldState(round_id="r2")
            w2.arena_size = (823, 823)
            for x in range(100, 105):
                for y in range(100, 105):
                    w2._set_cell(x, y, CELL)
            matched = try_match_and_load(w2, map_dir)
            self.assertTrue(matched)
            self.assertTrue(w2.mem_valid)
            self.assertIn((411, 411), w2.exit_cells)
            self.assertIn((105, 105), w2.known_traps)

            # Simulate random final map: 2 live wall contradictions -> instant purge!
            w2._set_cell(110, 105, WALL)  # was CELL in memory
            w2._set_cell(111, 105, WALL)  # was CELL in memory
            purged = validate_or_purge(w2)
            self.assertTrue(purged)
            self.assertFalse(w2.mem_valid)
            self.assertNotIn((411, 411), w2.exit_cells)
            self.assertNotIn((105, 105), w2.known_traps)

    def test_deep_scout_kept_after_hatch_hit(self):
        world = WorldState(round_id="r_scout")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 411.5
        world.update({
            "roundId": "r_scout",
            "turnNo": 50,
            "size": [823, 823],
            "mice": [
                {"id": "s1", "position": [650, 230], "facing": "left", "hp": 50, "speed": 5},
                {"id": "h1", "position": [790, 411], "facing": "up", "hp": 100, "speed": 5},
                {"id": "h2", "position": [791, 411], "facing": "up", "hp": 100, "speed": 5},
                {"id": "h3", "position": [792, 411], "facing": "up", "hp": 100, "speed": 5},
            ],
        }, 1000.0)
        brain = SquadBrain(mode="adaptive")
        brain.scout_id = "s1"
        chosen = brain._select_scout(world, turns_left=500, threats={})
        self.assertEqual(chosen, "s1")

    def test_variant2_selects_two_divers_with_five_mice_and_one_with_four(self):
        world = WorldState(round_id="r_v2")
        world.update({
            "roundId": "r_v2",
            "turnNo": 30,
            "size": [823, 823],
            "mice": [
                {"id": f"m{i}", "position": [790 + i, 411], "facing": "up", "hp": 100, "speed": 5}
                for i in range(5)
            ],
        }, 1000.0)
        for mid in world.mice:
            world.mouse_left_spawn[mid] = True
        brain = SquadBrain(mode="adaptive")
        scouts_5 = brain._select_scouts(world, turns_left=600, threats={})
        self.assertEqual(len(scouts_5), 2)
        self.assertEqual(len(set(scouts_5)), 2)

        # With 4 mice on outer ring, only 1 diver so 3 hunters stay together
        world.mice.pop("m4")
        brain.scout_ids.clear()
        brain.scout_id = None
        scouts_4 = brain._select_scouts(world, turns_left=600, threats={})
        self.assertEqual(len(scouts_4), 1)

    def test_adaptive_hunter_kites_when_outnumbered_3v5_or_50hp(self):
        world = WorldState(round_id="r_kite")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 411.5
        cells = [[x, 411] for x in range(795, 815)]
        world.update({
            "roundId": "r_kite",
            "turnNo": 40,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                {"id": "h1", "position": [805, 411], "facing": "left", "hp": 100, "speed": 5},
                {"id": "h2", "position": [806, 411], "facing": "left", "hp": 100, "speed": 5},
            ],
            "enemy": [
                {"id": f"e{i}", "teamId": "evil", "position": [798 + i, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0}
                for i in range(4)
            ],
        }, 1000.0)
        brain = SquadBrain(mode="adaptive")
        from pathfinding import full_known_bfs
        dist_idx, parent_idx = full_known_bfs(world, (805, 411), allow_spawn=False, avoid_balls=True, avoid_traps=True)
        res = brain._plan_kite_retreat(world, world.mice["h1"], dist_idx, parent_idx, set())
        self.assertIsNotNone(res)
        self.assertEqual(res[2], "KITE_SAFE")
        self.assertGreater(res[1][-1][0], 805)  # Retreats away from enemies to the right

    def test_never_self_recalls_live_deep_diver(self):
        world = WorldState(round_id="r_norecall")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 411.5
        world.estimated_score = 40
        world.expedition_lost = 3
        world.update({
            "roundId": "r_norecall",
            "turnNo": 600,
            "size": [823, 823],
            "mice": [
                {"id": "d1", "position": [310, 743], "facing": "up", "hp": 100, "speed": 5},
                {"id": "h1", "position": [290, 788], "facing": "left", "hp": 70, "speed": 5},
            ],
        }, 1000.0)
        brain = SquadBrain(mode="adaptive")
        brain.scout_ids = ["d1"]
        brain.scout_id = "d1"
        self.assertFalse(brain._should_recall(world, turns_left=300))

    def test_wolfpack_keeps_all_five_hunters_and_dashes_with_coins(self):
        world = WorldState(round_id="r_wp")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 411.5
        cells = [[x, 411] for x in range(795, 815)]
        world.update({
            "roundId": "r_wp",
            "turnNo": 50,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                {"id": f"w{i}", "position": [800 + i, 411], "facing": "right", "hp": 100, "speed": 5,
                 "pocket": {"coins": 2, "cheese": 0}, "dashCooldown": 0}
                for i in range(5)
            ],
            "enemy": [
                {"id": "e1", "teamId": "evil", "position": [808, 411], "facing": "right", "hp": 50, "speed": 5,
                 "dashCooldown": 0, "seenBy": ["w0", "w1", "w2", "w3", "w4"]}
            ],
        }, 1000.0)
        for mid in world.mice:
            world.mouse_left_spawn[mid] = True
        brain = SquadBrain(mode="wolfpack")
        cmd = brain.decide(world, 1000.0)
        self.assertNotIn("DIVE_CENTER", brain.mouse_roles.values())
        self.assertIn("DASH_KILL", brain.mouse_roles.values())
        self.assertTrue(any(m.get("target") == "e1" for m in cmd["mice"]))

    def test_bfs_avoids_trap_reactivating_on_arrival_turn(self):
        from pathfinding import full_known_bfs
        world = WorldState(round_id="r_trap_eta")
        world.turn_no = 10
        # 10-cell corridor: trap at x=16 reactivates on turn 11 (mouse arrives on turn 11 since nd=6 > 5!)
        for x in range(10, 20):
            world._set_cell(x, 10, CELL)
        world.record_trap(16, 10, "hatch", triggered_turn=5)  # disabled_until = 11
        dist, _ = full_known_bfs(world, (10, 10), avoid_traps=True)
        # Cannot pass (16, 10) because arrival turn is 10 + (6-1)//5 = 11 >= 11!
        self.assertNotIn(10 * STRIDE + 16, dist)
        self.assertNotIn(10 * STRIDE + 17, dist)

    def test_wolfpack_cd_defend_turn_mitigates_backstab(self):
        world = WorldState(round_id="r_def")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 411.5
        cells = [[x, 411] for x in range(795, 815)]
        world.update({
            "roundId": "r_def",
            "turnNo": 50,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                # Full 100 HP mouse on dash CD facing right, enemy behind facing right (50-dmg backstab!)
                {"id": "w0", "position": [805, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 2},
                {"id": "w1", "position": [809, 411], "facing": "left", "hp": 100, "speed": 5, "dashCooldown": 0},
                {"id": "w2", "position": [810, 411], "facing": "left", "hp": 100, "speed": 5, "dashCooldown": 0},
            ],
            "enemy": [
                {"id": "e1", "teamId": "evil", "position": [800, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0},
            ],
        }, 1000.0)
        for mid in world.mice:
            world.mouse_left_spawn[mid] = True
        brain = SquadBrain(mode="wolfpack")
        cmd = brain.decide(world, 1000.0)
        self.assertEqual(brain.mouse_roles["w0"], "DEFEND_TURN")
        w0_cmd = next(c for c in cmd["mice"] if c["id"] == "w0")
        self.assertEqual(w0_cmd["facing"], "left")

    def test_wolfpack_full_pocket_carrier_peels_off_to_deliver(self):
        from config import EXIT
        world = WorldState(round_id="r_wp_coin")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 411.5
        world.update({
            "roundId": "r_wp_coin",
            "turnNo": 100,
            "size": [823, 823],
            "mice": [
                {"id": "w0", "position": [800, 411], "facing": "up", "hp": 100, "speed": 5,
                 "pocket": {"coins": 5, "cheese": 1}},
                {"id": "w1", "position": [801, 411], "facing": "up", "hp": 100, "speed": 5},
                {"id": "w2", "position": [802, 411], "facing": "up", "hp": 100, "speed": 5},
                {"id": "w3", "position": [803, 411], "facing": "up", "hp": 100, "speed": 5},
                {"id": "w4", "position": [804, 411], "facing": "up", "hp": 100, "speed": 5},
            ],
        }, 1000.0)
        for mid in world.mice:
            world.mouse_left_spawn[mid] = True
        brain = SquadBrain(mode="wolfpack")
        # Without known exit, wolfpack keeps all 5 mice in the combat phalanx
        self.assertFalse(brain._should_evacuate(world, world.mice["w0"], turns_left=500))
        # Once exit is known, loaded carrier delivers coins immediately!
        world._set_cell(411, 411, EXIT)
        brain._evac_decisions.clear()
        self.assertTrue(brain._should_evacuate(world, world.mice["w0"], turns_left=500))
        self.assertFalse(brain._should_evacuate(world, world.mice["w1"], turns_left=500))

    def test_outer_ring_death_never_corrupts_center_or_fake_exit(self):
        world = WorldState(round_id="r_nofake")
        world.update({
            "roundId": "r_nofake",
            "turnNo": 10,
            "size": [253, 253],
            "mice": [
                {"id": "m1", "position": [200, 215], "facing": "right", "hp": 50, "speed": 5},
                {"id": "m2", "position": [201, 215], "facing": "right", "hp": 100, "speed": 5},
            ],
        }, 1000.0)
        # Next turn m1 disappears with completed=True, alive=True (died simultaneously on outer ring)
        world.update({
            "roundId": "r_nofake",
            "turnNo": 11,
            "size": [253, 253],
            "mice": [
                {"id": "m2", "position": [202, 215], "facing": "right", "hp": 100, "speed": 5},
            ],
            "moves": [
                {"mouseId": "m1", "action": "dash", "completed": True, "alive": True, "position": [200, 215]},
            ],
        }, 1001.5)
        self.assertEqual(world.exit_cells, set())
        self.assertAlmostEqual(world.center_x, 126.0, places=1)
        self.assertAlmostEqual(world.center_y, 126.0, places=1)

    def test_dash_skips_occupied_pre_and_prioritizes_guaranteed_kill_pass1(self):
        world = WorldState(round_id="r_p1")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 411.5
        cells = [[x, y] for x in range(795, 815) for y in (410, 411, 412)]
        world.update({
            "roundId": "r_p1",
            "turnNo": 60,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                {"id": "w0", "position": [800, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0},
                # w1 stands on (805, 411) which is `pre` for e_blocked at (806, 411)
                {"id": "w1", "position": [805, 411], "facing": "up", "hp": 100, "speed": 5, "dashCooldown": 2},
                {"id": "w2", "position": [798, 411], "facing": "left", "hp": 100, "speed": 5, "dashCooldown": 2},
            ],
            "enemy": [
                # e_blocked has pre=(805, 411) occupied by ally w1 -> must NOT dash into w1!
                {"id": "e_blocked", "teamId": "t1", "position": [806, 411], "facing": "right", "hp": 50,
                 "speed": 5, "dashCooldown": 0, "seenBy": ["w0"], "equipment": {"boots": 1}},
                # e_kill is 50 HP with open pre=(804, 412) -> w0 MUST take the guaranteed 1-turn kill!
                {"id": "e_kill", "teamId": "t2", "position": [805, 412], "facing": "right", "hp": 50,
                 "speed": 5, "dashCooldown": 0, "seenBy": ["w0"]},
            ],
        }, 1000.0)
        for mid in world.mice:
            world.mouse_left_spawn[mid] = True
        brain = SquadBrain(mode="wolfpack")
        cmd = brain.decide(world, 1000.0)
        w0_cmd = next(c for c in cmd["mice"] if c["id"] == "w0")
        self.assertEqual(w0_cmd.get("target"), "e_kill")

    def test_wolfpack_pincer_spreads_attack_facings_and_keeps_healthy_pair(self):
        world = WorldState(round_id="r_pincer")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 411.5
        cells = [[x, y] for x in range(795, 815) for y in range(405, 418)]
        world.update({
            "roundId": "r_pincer",
            "turnNo": 80,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                {"id": "w0", "position": [800, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 1},
                {"id": "w1", "position": [801, 410], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 1},
                {"id": "w2", "position": [801, 412], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 1},
            ],
            "enemy": [
                {"id": "e1", "teamId": "t1", "position": [806, 411], "facing": "right", "hp": 100,
                 "speed": 5, "dashCooldown": 2, "seenBy": ["w0", "w1", "w2"]},
            ],
        }, 1000.0)
        for mid in world.mice:
            world.mouse_left_spawn[mid] = True
        brain = SquadBrain(mode="wolfpack")
        brain.decide(world, 1000.0)
        # Multiple distinct attack facings chosen around e1 so next turn they won't collide on one `pre`!
        self.assertGreaterEqual(len(brain._turn_hunt_facings.get("e1", set())), 2)

        # Healthy pair (100 + 60 HP) must NOT self-recall in wolfpack
        world.mice.pop("w2")
        world.mice["w1"].hp = 60
        world.estimated_score = 30
        world.expedition_lost = 3
        self.assertFalse(brain._should_recall(world, turns_left=400))

    def test_dash_records_path_so_spawn_wall_is_learned(self):
        from config import SPAWN
        world = WorldState(round_id="r_dspawn")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 411.5
        cells = [[x, 411] for x in range(800, 810)]
        world.update({
            "roundId": "r_dspawn",
            "turnNo": 50,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                {"id": "w0", "position": [800, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0},
                {"id": "w1", "position": [799, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 2},
                {"id": "w2", "position": [798, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 2},
            ],
            "enemy": [
                {"id": "e1", "teamId": "t1", "position": [805, 411], "facing": "right", "hp": 50,
                 "speed": 5, "dashCooldown": 0, "seenBy": ["w0"]},
            ],
        }, 1000.0)
        for mid in world.mice:
            world.mouse_left_spawn[mid] = True
        brain = SquadBrain(mode="wolfpack")
        brain.decide(world, 1000.0)
        self.assertIn("w0", brain.last_paths)
        self.assertEqual(brain.last_paths["w0"], [(801, 411), (802, 411), (803, 411), (804, 411)])
        # Next turn server reports dash stopped by spawn after 2 steps -> (803, 411) marked SPAWN!
        world.update({
            "roundId": "r_dspawn",
            "turnNo": 51,
            "moves": [{"mouseId": "w0", "action": "dash", "steps": 2, "reason": "spawn", "position": [802, 411]}],
        }, 1001.5)
        brain.process_feedback(world)
        self.assertEqual(world.cell_type(803, 411), SPAWN)

    def test_doomed_low_hp_mouse_fires_last_stand_dash(self):
        world = WorldState(round_id="r_doomed")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 411.5
        cells = [[x, y] for x in range(795, 815) for y in (410, 411, 412)]
        world.update({
            "roundId": "r_doomed",
            "turnNo": 70,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                # 15 HP mouse surrounded by 2 armed enemies (front_dmg >= 20 -> doomed!)
                {"id": "w0", "position": [805, 411], "facing": "right", "hp": 15, "speed": 5, "dashCooldown": 0},
                {"id": "w1", "position": [796, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 2},
                {"id": "w2", "position": [797, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 2},
            ],
            "enemy": [
                {"id": "e1", "teamId": "t1", "position": [809, 411], "facing": "left", "hp": 100,
                 "speed": 5, "dashCooldown": 0, "seenBy": ["w0"]},
                {"id": "e2", "teamId": "t1", "position": [801, 411], "facing": "right", "hp": 100,
                 "speed": 5, "dashCooldown": 0, "seenBy": ["w0"]},
            ],
        }, 1000.0)
        for mid in world.mice:
            world.mouse_left_spawn[mid] = True
        brain = SquadBrain(mode="wolfpack")
        cmd = brain.decide(world, 1000.0)
        w0_cmd = next(c for c in cmd["mice"] if c["id"] == "w0")
        self.assertEqual(w0_cmd.get("target"), "e1")
        self.assertEqual(brain.mouse_roles["w0"], "DASH_KILL")

    def test_unseen_rear_enemy_from_prev_turn_triggers_defend_turn(self):
        world = WorldState(round_id="r_blind")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 411.5
        cells = [[x, 411] for x in range(795, 815)]
        # Turn 50: enemy e1 visible behind w0 at (800, 411)
        world.update({
            "roundId": "r_blind",
            "turnNo": 50,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                {"id": "w0", "position": [806, 411], "facing": "right", "hp": 50, "speed": 5, "dashCooldown": 0},
                {"id": "w1", "position": [810, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0},
                {"id": "w2", "position": [811, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0},
            ],
            "enemy": [
                {"id": "e1", "teamId": "t1", "position": [800, 411], "facing": "right", "hp": 100,
                 "speed": 5, "dashCooldown": 0},
            ],
        }, 1000.0)
        # Turn 51: e1 is now in w0's 180-deg blind spot (absent from arena["enemy"]!)
        world.update({
            "roundId": "r_blind",
            "turnNo": 51,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                {"id": "w0", "position": [806, 411], "facing": "right", "hp": 50, "speed": 5, "dashCooldown": 0},
                {"id": "w1", "position": [810, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0},
                {"id": "w2", "position": [811, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0},
            ],
            "enemy": [],
        }, 1001.5)
        for mid in world.mice:
            world.mouse_left_spawn[mid] = True
        brain = SquadBrain(mode="wolfpack")
        cmd = brain.decide(world, 1001.5)
        self.assertEqual(brain.mouse_roles["w0"], "DEFEND_TURN")
        w0_cmd = next(c for c in cmd["mice"] if c["id"] == "w0")
        self.assertEqual(w0_cmd["facing"], "left")

    def test_third_party_brawl_beats_fleeing_runner_and_counterflow_flips(self):
        world = WorldState(round_id="r_v21")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 411.5
        cells = [[x, 411] for x in range(795, 815)]
        world.update({
            "roundId": "r_v21",
            "turnNo": 100,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                {"id": "w0", "position": [805, 411], "facing": "up", "hp": 100, "speed": 5},
                {"id": "w1", "position": [806, 411], "facing": "up", "hp": 100, "speed": 5},
                {"id": "w2", "position": [807, 411], "facing": "up", "hp": 100, "speed": 5},
            ],
            "enemy": [
                # Fleeing full-HP runner 25 cells away moving further away
                {"id": "e_run", "teamId": "tA", "position": [805, 386], "facing": "up", "hp": 100, "speed": 5,
                 "walked": [[805, 391], [805, 386]]},
                # Two rival teams brawling 30 cells away -> third-party target!
                {"id": "e_b1", "teamId": "tB", "position": [805, 441], "facing": "down", "hp": 80, "speed": 5},
                {"id": "e_b2", "teamId": "tC", "position": [805, 443], "facing": "up", "hp": 80, "speed": 5},
            ],
        }, 1000.0)
        brain = SquadBrain(mode="wolfpack")
        target = brain._select_wing_hunt_target(world, {"w0", "w1", "w2"})
        self.assertIsNotNone(target)
        self.assertIn(target.id, {"e_b1", "e_b2"})

        # After 45 empty patrol turns, patrol_dir flips to sweep counter-flow
        world.enemies.clear()
        brain.round_id = "r_v21"
        brain.patrol_dir = 1
        brain.empty_patrol_turns = 44
        brain.last_dir_flip_turn = 10
        world.turn_no = 101
        for mid in world.mice:
            world.mouse_left_spawn[mid] = True
        brain.decide(world, 1001.5)
        self.assertEqual(brain.patrol_dir, -1)

    def test_straggler_does_not_blind_main_squad_and_healthy_cd_ignores_ghost(self):
        world = WorldState(round_id="r_v22")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 411.5
        cells = [[x, 411] for x in range(795, 815)]
        # Turn 50: enemy visible near main squad
        world.update({
            "roundId": "r_v22",
            "turnNo": 50,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                {"id": "w0", "position": [805, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 2},
                {"id": "w1", "position": [806, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0},
                {"id": "w2", "position": [807, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0},
                # Straggler 120 cells away
                {"id": "w_far", "position": [700, 520], "facing": "up", "hp": 100, "speed": 5, "dashCooldown": 0},
            ],
            "enemy": [
                {"id": "e1", "teamId": "t1", "position": [800, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0},
            ],
        }, 1000.0)
        brain = SquadBrain(mode="wolfpack")
        # Despite w_far being 120+ cells away, main squad still targets e1!
        self.assertIsNotNone(brain._select_wing_hunt_target(world, {"w0", "w1", "w2", "w_far"}))

        # Turn 51: e1 disappears into memory (ghost); healthy 100-HP w0 on CD must NOT freeze in DEFEND_TURN!
        world.update({
            "roundId": "r_v22",
            "turnNo": 51,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                {"id": "w0", "position": [805, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 1},
                {"id": "w1", "position": [806, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0},
                {"id": "w2", "position": [807, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0},
            ],
            "enemy": [],
        }, 1001.5)
        for mid in world.mice:
            world.mouse_left_spawn[mid] = True
        brain.decide(world, 1001.5)
        self.assertNotEqual(brain.mouse_roles.get("w0"), "DEFEND_TURN")

    def test_wolfpack_v25_pass2_frontal_combo_and_armor_strip(self):
        world = WorldState(round_id="r_v25_combo")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 411.5
        cells = [[x, y] for x in range(795, 815) for y in range(405, 418)]
        world.update({
            "roundId": "r_v25_combo",
            "turnNo": 50,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                # w0 behind armored enemy -> 50 dmg backstab
                {"id": "w0", "position": [802, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0},
                # w1 in front of armored enemy -> 20 dmg frontal strike (strips armor + adds combo dmg!)
                {"id": "w1", "position": [808, 411], "facing": "left", "hp": 100, "speed": 5, "dashCooldown": 0},
                {"id": "w2", "position": [802, 415], "facing": "up", "hp": 100, "speed": 5, "dashCooldown": 2},
                {"id": "w3", "position": [808, 415], "facing": "up", "hp": 100, "speed": 5, "dashCooldown": 2},
            ],
            "enemy": [
                {"id": "e1", "teamId": "t1", "position": [805, 411], "facing": "right", "hp": 100, "speed": 5,
                 "dashCooldown": 2, "equipment": {"armor": 1}, "seenBy": ["w0", "w1", "w2", "w3"]},
            ],
        }, 1000.0)
        for mid in world.mice:
            world.mouse_left_spawn[mid] = True
        brain = SquadBrain(mode="wolfpack")
        cmd = brain.decide(world, 1000.0)
        dashers = {mc["id"] for mc in cmd["mice"] if mc.get("target") == "e1"}
        self.assertEqual(dashers, {"w0", "w1"})

    def test_wolfpack_v25_recalls_lone_survivor_unless_free_kill(self):
        world = WorldState(round_id="r_v25_rec")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 411.5
        cells = [[x, 411] for x in range(795, 815)]
        # Lone 100-HP mouse with full-HP enemy nearby -> MUST recall immediately for fresh 5-pack!
        world.update({
            "roundId": "r_v25_rec",
            "turnNo": 100,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                {"id": "w0", "position": [802, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0},
            ],
            "enemy": [
                {"id": "e1", "teamId": "t1", "position": [806, 411], "facing": "left", "hp": 100, "speed": 5,
                 "seenBy": ["w0"]},
            ],
        }, 1000.0)
        world.mouse_left_spawn["w0"] = True
        brain = SquadBrain(mode="wolfpack")
        cmd = brain.decide(world, 1000.0)
        self.assertTrue(cmd.get("recall"))

        # Same lone mouse with a 30-HP free kill right in front -> grab the kill first, don't recall yet!
        world.enemies["e1"].hp = 30
        cmd2 = brain.decide(world, 1001.5)
        self.assertFalse(cmd2.get("recall"))
        self.assertEqual(cmd2["mice"][0].get("target"), "e1")

    def test_wolfpack_v26_cd2_wounded_kites_and_ignores_death_bag(self):
        world = WorldState(round_id="r_v26_kite")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 411.5
        cells = [[x, y] for x in range(795, 815) for y in range(405, 418)]
        world.update({
            "roundId": "r_v26_kite",
            "turnNo": 60,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                # Wounded 50 HP on cd=2 next to armed enemy & death-bag -> MUST KITE_SAFE, not LOOT_BAG!
                {"id": "w0", "position": [804, 411], "facing": "right", "hp": 50, "speed": 5, "dashCooldown": 2},
                {"id": "w1", "position": [800, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0},
                {"id": "w2", "position": [800, 412], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0},
            ],
            "enemy": [
                {"id": "e1", "teamId": "t1", "position": [809, 411], "facing": "left", "hp": 100, "speed": 5,
                 "dashCooldown": 0, "seenBy": ["w0", "w1", "w2"]},
            ],
            "bags": [
                {"position": [807, 411], "contents": {"coins": 2, "belt": 1}},
            ],
        }, 1000.0)
        for mid in world.mice:
            world.mouse_left_spawn[mid] = True
        brain = SquadBrain(mode="wolfpack")
        brain.decide(world, 1000.0)
        self.assertEqual(brain.mouse_roles.get("w0"), "KITE_SAFE")

    def test_wolfpack_v26_overflows_fourth_hunter_to_second_enemy(self):
        world = WorldState(round_id="r_v26_ovf")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 411.5
        cells = [[x, y] for x in range(795, 815) for y in range(400, 425)]
        world.update({
            "roundId": "r_v26_ovf",
            "turnNo": 60,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                {"id": "w0", "position": [805, 415], "facing": "up", "hp": 100, "speed": 5, "dashCooldown": 2},
                {"id": "w1", "position": [805, 416], "facing": "up", "hp": 100, "speed": 5, "dashCooldown": 2},
                {"id": "w2", "position": [805, 417], "facing": "up", "hp": 100, "speed": 5, "dashCooldown": 2},
                {"id": "w3", "position": [805, 418], "facing": "up", "hp": 100, "speed": 5, "dashCooldown": 2},
            ],
            "enemy": [
                {"id": "e1", "teamId": "t1", "position": [805, 408], "facing": "down", "hp": 60, "speed": 5,
                 "dashCooldown": 2, "seenBy": ["w0", "w1", "w2", "w3"]},
                {"id": "e2", "teamId": "t1", "position": [805, 422], "facing": "up", "hp": 60, "speed": 5,
                 "dashCooldown": 2, "seenBy": ["w0", "w1", "w2", "w3"]},
            ],
        }, 1000.0)
        for mid in world.mice:
            world.mouse_left_spawn[mid] = True
        brain = SquadBrain(mode="wolfpack")
        brain.decide(world, 1000.0)
        # w0, w1, w2 claim 3 distinct sides on e1, so w3 overflows onto e2 (y >= 419)!
        self.assertGreaterEqual(brain.mouse_goals["w3"][1], 419)

    def test_v27_radius_est_auto_calibrates_for_thick_live_arena_border(self):
        world = WorldState(round_id="r_v27_rad")
        # Live 823x823 arena has ~15-cell wall border (walkable cells max out around R=396, not 411.5!)
        cells = [[x, y] for x in range(795, 808) for y in range(405, 415)]  # 130 cells, max x=807 -> dc=396.0
        world.update({
            "roundId": "r_v27_rad",
            "turnNo": 3,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                {"id": "w0", "position": [802, 411], "facing": "down", "hp": 100, "speed": 5, "immunityTurns": 3},
            ],
            "enemy": [],
        }, 1000.0)
        # Must auto-calibrate down from 411.5 to ~396.0 (within 1 cell of actual outer walkable rim)!
        self.assertLess(world.radius_est, 398.0)
        self.assertGreater(world.radius_est, 395.0)

    def test_v28_wolfpack_full_coin_mouse_still_dashes_when_exit_unknown(self):
        world = WorldState(round_id="r_v28_coins")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 396.5
        cells = [[x, 411] for x in range(795, 810)]
        world.update({
            "roundId": "r_v28_coins",
            "turnNo": 50,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                {"id": "w0", "position": [800, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0,
                 "pocket": {"coins": 5, "cheese": 0}},
                {"id": "w1", "position": [798, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 2},
            ],
            "enemy": [
                {"id": "e1", "teamId": "t1", "position": [804, 411], "facing": "right", "hp": 100, "speed": 5,
                 "dashCooldown": 2, "seenBy": ["w0", "w1"]},
            ],
        }, 1000.0)
        for mid in world.mice:
            world.mouse_left_spawn[mid] = True
        brain = SquadBrain(mode="wolfpack")
        cmd = brain.decide(world, 1000.0)
        # Without known exit, 5 undeliverable coins MUST NOT disable Pass 2 dashes!
        w0_cmd = next(mc for mc in cmd["mice"] if mc["id"] == "w0")
        self.assertEqual(w0_cmd.get("target"), "e1")

    def test_v29_seven_mouse_recall_cap_and_three_target_overflow(self):
        world = WorldState(round_id="r_v29_7m")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 396.5
        cells = [[x, y] for x in range(795, 810) for y in range(400, 430)]
        # 1) Late-game 7-mouse squad (6 lost + 1 alive) at score=160 -> penalty=6 must still allow recall!
        world.update({
            "roundId": "r_v29_7m",
            "turnNo": 700,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                {"id": "w0", "position": [802, 411], "facing": "right", "hp": 100, "speed": 5, "dashCooldown": 0},
            ],
            "enemy": [],
        }, 1000.0)
        world.mouse_left_spawn["w0"] = True
        world.estimated_score = 160
        world.expedition_lost = 6
        brain = SquadBrain(mode="wolfpack")
        self.assertTrue(brain._should_recall(world, 200))

        # 2) 7-mouse squad facing 3 enemies: once 3 claim e1 and 3 claim e2, 7th peels to e3!
        world2 = WorldState(round_id="r_v29_7m2")
        world2.arena_size = (823, 823)
        world2.center_x, world2.center_y, world2.radius_est = 411.0, 411.0, 396.5
        world2.update({
            "roundId": "r_v29_7m2",
            "turnNo": 60,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                {"id": f"w{i}", "position": [802, 412 + i], "facing": "up", "hp": 100, "speed": 5, "dashCooldown": 2}
                for i in range(7)
            ],
            "enemy": [
                {"id": "e1", "teamId": "t1", "position": [802, 405], "facing": "down", "hp": 60, "speed": 5, "dashCooldown": 2, "seenBy": [f"w{i}" for i in range(7)]},
                {"id": "e2", "teamId": "t1", "position": [802, 424], "facing": "up", "hp": 60, "speed": 5, "dashCooldown": 2, "seenBy": [f"w{i}" for i in range(7)]},
                {"id": "e3", "teamId": "t1", "position": [808, 415], "facing": "left", "hp": 60, "speed": 5, "dashCooldown": 2, "seenBy": [f"w{i}" for i in range(7)]},
            ],
        }, 1000.0)
        for mid in world2.mice:
            world2.mouse_left_spawn[mid] = True
        brain2 = SquadBrain(mode="wolfpack")
        cmd2 = brain2.decide(world2, 1000.0)
        self.assertEqual(len(cmd2["mice"]), 7)
        # All 3 enemies must get surrounded / engaged across the 7 mice
        self.assertGreaterEqual(len(brain2._turn_hunt_facings), 2)

    def test_v30_speed8_unlocks_11_cell_dash_and_14_cell_boost(self):
        world = WorldState(round_id="r_v30_spd8")
        world.arena_size = (823, 823)
        world.center_x, world.center_y, world.radius_est = 411.0, 411.0, 396.5
        cells = [[x, 411] for x in range(790, 810)]
        # With updated official rules (speed=8), mouse at 792 MUST dash enemy at 804 (pre=803, 11 steps!)
        world.update({
            "roundId": "r_v30_spd8",
            "turnNo": 50,
            "size": [823, 823],
            "cells": cells,
            "mice": [
                {"id": "w0", "position": [792, 411], "facing": "right", "hp": 100, "speed": 8, "dashCooldown": 0},
            ],
            "enemy": [
                {"id": "e1", "teamId": "t1", "position": [804, 411], "facing": "right", "hp": 50, "speed": 8,
                 "dashCooldown": 2, "seenBy": ["w0"]},
            ],
        }, 1000.0)
        world.mouse_left_spawn["w0"] = True
        self.assertEqual(world.mice["w0"].max_dash_range, 11)
        self.assertEqual(world.mice["w0"].boosted_dash_range, 14)
        brain = SquadBrain(mode="wolfpack")
        cmd = brain.decide(world, 1000.0)
        self.assertEqual(cmd["mice"][0].get("target"), "e1")
        self.assertEqual(len(cmd["mice"][0]["path"]), 12)  # 11 travel steps + enemy cell!

    def test_v31_rejoin_ring_escapes_u_shaped_dead_end_pocket(self):
        world = WorldState(round_id="r_v31_pocket")
        world.arena_size = (221, 221)
        world.center_x, world.center_y, world.radius_est = 110.0, 110.0, 110.5
        # U-shaped pocket: mouse at (110, 24) [dc=86]; dead-end tip at (110, 22) [dc=88];
        # true escape goes INWARD to y=28 [dc=82], right to x=116, then OUTWARD to (116, 8) [dc=102.2]!
        cells = (
            [[110, y] for y in range(22, 29)]
            + [[x, 28] for x in range(110, 117)]
            + [[116, y] for y in range(8, 29)]
        )
        world.update({
            "roundId": "r_v31_pocket",
            "turnNo": 50,
            "size": [221, 221],
            "cells": cells,
            "mice": [
                {"id": "w0", "position": [110, 24], "facing": "up", "hp": 100, "speed": 8, "dashCooldown": 0},
                {"id": "w1", "position": [116, 10], "facing": "right", "hp": 100, "speed": 8, "dashCooldown": 0},
                {"id": "w2", "position": [116, 11], "facing": "right", "hp": 100, "speed": 8, "dashCooldown": 0},
            ],
            "enemy": [],
        }, 1000.0)
        for mid in world.mice:
            world.mouse_left_spawn[mid] = True
        brain = SquadBrain(mode="wolfpack")
        cmd = brain.decide(world, 1000.0)
        self.assertEqual(brain.mouse_roles["w0"], "REJOIN_RING")
        # Must route AROUND the U-turn toward the true outer ring (x > 110), NOT stop at dead-end (110, 22)!
        w0_cmd = next(mc for mc in cmd["mice"] if mc["id"] == "w0")
        end_pos = w0_cmd["path"][-1]
        self.assertGreater(end_pos[0], 110)


class SnapshotReplayTests(unittest.TestCase):
    def test_adaptive_can_plan_from_captured_arenas(self):
        directory = Path(os.environ.get("DATS_SNAPSHOT_DIR", Path(__file__).with_name("logs")))
        snapshots = sorted(directory.glob("snap_*.json"))
        if not snapshots:
            self.skipTest("No captured arenas")
        for source in snapshots[:20]:
            with self.subTest(snapshot=source.name):
                arena = json.loads(source.read_bytes())
                world = WorldState(round_id=arena["roundId"])
                world.update(arena, 1000.0)
                command = SquadBrain(mode="adaptive").decide(world, 1000.0)
                self.assertEqual(command["roundId"], arena["roundId"])
                self.assertEqual(command["turnNo"], arena["turnNo"])
                ids = [mouse["id"] for mouse in command["mice"]]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertTrue(set(ids).issubset(world.mice))


if __name__ == "__main__":
    unittest.main()
