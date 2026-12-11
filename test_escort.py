import unittest

from brain import SquadBrain
from world import WorldState


class EscortTests(unittest.TestCase):
    def setUp(self):
        self.brain = SquadBrain("adaptive")
        self.world = WorldState("escort")
        self.arena = {
            "roundId": "escort", "turnNo": 20, "size": [61, 61],
            "cells": [[x, 30] for x in range(3, 32)],
            "evacuationCells": [[30, 30]],
            "mice": [
                {"id": "courier", "position": [15, 30], "pocket": {"coins": 5}},
                {"id": "guard", "position": [14, 30], "facing": "right"},
                *[{"id": str(x), "position": [x, 30]} for x in (3, 4, 5)],
            ],
            "enemy": [{"id": "foe", "position": [24, 30], "facing": "left"}],
        }

    def tick(self):
        self.arena["turnNo"] += 1
        self.world.update(self.arena, 1000)
        actions = self.brain.decide(self.world, 1000)["mice"]
        return {action["id"]: action for action in actions}

    def test_corridor_and_release(self):
        moves = self.tick()
        self.assertEqual(len(moves), 5)
        self.assertEqual(self.brain.escort.guard.id, "guard")
        self.assertEqual(self.brain.escort.courier.id, "courier")
        self.assertEqual(moves["courier"]["path"][-1], [20, 30])
        self.assertIn(moves["guard"]["path"][-1], [[17, 30], [18, 30], [19, 30]])
        self.arena["enemy"] = []
        self.tick()
        self.assertIsNone(self.brain.escort)
        self.assertFalse(self.brain.mouse_roles["guard"].startswith("ESCORT"))

    def test_known_route_and_five_coins_required(self):
        self.arena["mice"][0]["pocket"]["coins"] = 4
        self.tick()
        self.assertIsNone(self.brain.escort)
        self.arena["mice"][0]["pocket"]["coins"] = 7
        self.world = WorldState("next")
        self.arena["roundId"] = "next"
        self.arena.pop("evacuationCells")
        self.tick()
        self.assertIsNone(self.brain.escort)

    def test_enemy_in_disconnected_parallel_corridor(self):
        self.arena["cells"] += [[x, 32] for x in range(3, 32)]
        self.arena["enemy"][0]["position"] = [20, 32]
        self.tick()
        self.assertIsNone(self.brain.escort)

    def test_guard_does_not_attack_unrelated_enemy(self):
        self.arena["enemy"].append({"id": "decoy", "position": [8, 30], "hp": 1,
                                    "seenBy": ["guard"], "facing": "right"})
        self.arena["mice"][1]["facing"] = "left"
        moves = self.tick()
        self.assertNotIn("target", moves["guard"])
        self.assertEqual(self.brain.mouse_roles["guard"], "ESCORT_COVER")

    def test_healing_courier_keeps_its_action(self):
        self.arena["mice"][0].update(hp=40, pocket={"coins": 5, "cheese": 1})
        moves = self.tick()
        self.assertEqual(moves["courier"], {"id": "courier", "heal": 1})
        self.assertEqual(self.brain.mouse_roles["guard"], "ESCORT_COVER")
        self.assertNotEqual(moves["guard"].get("path", [[14, 30]])[-1], [15, 30])

    def test_guard_dashes_at_route_threat_without_blocking_carrier(self):
        self.arena["enemy"][0].update(position=[22, 30], hp=20, seenBy=["guard"])
        moves = self.tick()
        self.assertEqual(moves["guard"]["target"], "foe")
        self.assertEqual(self.brain.mouse_roles["guard"], "ESCORT_DASH")
        self.assertNotEqual(moves["guard"]["path"][-2], moves["courier"]["path"][-1])

    def test_multi_turn_delivery(self):
        self.arena["mice"][0]["pocket"]["coins"] = 7
        for expected in [20, 25, 30]:
            moves = self.tick()
            self.assertEqual(moves["courier"]["path"][-1], [expected, 30])
            for mouse in self.arena["mice"]:
                path = moves[mouse["id"]].get("path")
                if path:
                    mouse["position"] = path[-1]
        self.arena["mice"].pop(0)
        self.tick()
        self.assertIsNone(self.brain.escort)
