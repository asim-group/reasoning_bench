"""Public feedback checks on the two-cell covered exit experiment."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from examples.recover_marble import LEVEL, Policy
from examples.runoff_marble import Policy as Base
from reasoning_bench.report import read_run

TRIALS = Path(__file__).resolve().parents[1] / "docs" / "research" / "trials"
ENTRY, FIRST, LAST, EXIT = (1, 2), (2, 2), (3, 2), (3, 3)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        p = self.policy = Policy()
        p.covers = {FIRST, LAST}
        p.path = [ENTRY, FIRST, LAST, EXIT]
        p.position = np.zeros(2)
        p.visible = np.array(ENTRY)
        p.remember_crossing()

    def test_retreat_uses_the_remembered_entrance_and_times_out(self):
        p = self.policy
        self.assertEqual(p.crossing, (ENTRY, FIRST, LAST, EXIT))
        p.missing = 39
        with patch.object(Base, "act", return_value="ordinary"):
            self.assertEqual(p.act({}), "ordinary")
            p.missing += 1
            self.assertEqual(p.act({}), LEVEL)
        black = np.zeros((8, 8, 3), dtype=np.uint8)
        with patch.object(p, "observe", return_value=None):
            obs = {"rgb": black, "proprio": [0] * 7}
            self.assertEqual([p.act(obs) for _ in range(3)], [LEVEL] * 3)
            command = p.act(obs)
            self.assertGreater(command[2], command[3])
            self.assertEqual(command[4], 0.0)
            p.clock = 45
            self.assertEqual(p.act(obs), "stop")
        p.reset()
        self.assertIsNone(p.crossing)
        self.assertEqual(p.retreats, 0)

    def test_detour_drops_only_the_suspected_exit_and_retries_if_disconnected(self):
        for retry in (True, False):
            with self.subTest(retry=retry):
                p = self.policy
                p.graph = {LAST: [EXIT], EXIT: [LAST], ENTRY: [FIRST], FIRST: [ENTRY]}
                with patch.object(p, "replan", side_effect=[not retry, True]) as replan:
                    self.assertTrue(p.plan_detour(ENTRY))
                self.assertEqual(replan.call_count, 1 + int(retry))
                self.assertEqual(EXIT in p.graph[LAST], retry)
                self.assertEqual(LAST in p.graph[EXIT], retry)
                self.assertEqual(p.graph[ENTRY], [FIRST])
                self.assertIsNone(p.prefer)

    def test_intervention_matches_the_full_suite_and_preserves_every_other_action(self):
        path = TRIALS / "runoff-recovery-001"
        study = json.loads((path / "interventions.json").read_bytes())
        changed = study["calibration"] | study["transfer"]
        _, original, _ = read_run(TRIALS / "runoff-twins-002")
        _, actual, _ = read_run(path)
        self.assertEqual(len(actual), 60)
        self.assertEqual({e["id"] for e in original if e["reason"] == "stopped"}, set(changed))
        for old, new in zip(original, actual, strict=True):
            self.assertEqual(old["id"], new["id"])
            self.assertEqual(old["scene_sha256"], new["scene_sha256"])
            if old["id"] not in changed:
                self.assertTrue(old["actions"] == new["actions"])
                self.assertEqual(old["reason"], new["reason"])
                continue
            probe = changed[old["id"]]
            tick = probe["change"]
            self.assertTrue(old["actions"][:tick] == new["actions"][:tick])
            self.assertNotEqual(old["actions"][tick], LEVEL)
            self.assertEqual(new["actions"][tick], LEVEL)
            self.assertEqual(new["steps"], probe["steps"])
            self.assertTrue(new["success"])
