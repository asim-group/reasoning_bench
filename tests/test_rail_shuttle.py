"""Sensor interventions and physical route checks on Reversing Rail."""

import hashlib
import json
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from lab import rail_shuttle
from lab.cli import _summary
from lab.core import Trial
from lab.experiment import run
from lab.reversing_rail import Journey, build
from PIL import Image

from examples.rail_shuttle import BlindSweep, Policy, legend, lift, stroke

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/research/trials/rail-shuttle-001"


def row(seed):
    return json.loads((ARCHIVE / f"reversing-rail-{seed:04}/episode.json").read_bytes())


def photo(seed, step):
    file = ARCHIVE / f"reversing-rail-{seed:04}/observation-{step}-1.png"
    if hashlib.sha256(file.read_bytes()).hexdigest() != row(seed)["calls"][step]["image_sha256"][1]:
        raise ValueError("Saved exposure differs from the policy input")
    with Image.open(file) as im:
        return np.array(im)


def control(direction_seed, return_seed):
    agent = Policy()
    prompt = row(direction_seed)["prompt"]
    reset = photo(direction_seed, 0)
    after = photo(return_seed, 5)
    return [agent.act({"prompt": prompt, "rgb_side": after if i == 5 else reset}) for i in range(8)]


class ShuttleTests(unittest.TestCase):
    def test_only_the_slot_changes_within_each_pair(self):
        for seed in range(64, 96, 2):
            a, b = (rail_shuttle.insert(s) for s in (seed, seed + 1))
            self.assertEqual(
                (a.target, a.station, a.direction, a.depth),
                (b.target, b.station, b.direction, b.depth),
            )
            self.assertEqual({a.clearance, b.clearance}, {2, 8})
            left, right = build(seed, 3), build(seed + 1, 3)
            self.assertEqual(left.prompt, right.prompt)
            self.assertNotIn(f"{a.station} mm", left.prompt)
            self.assertEqual(left.world, right.world)
            self.assertNotEqual(left.tendons, right.tendons)
        with self.assertRaisesRegex(ValueError, "separately"):
            _summary([row(64), dict(row(65), seed=33)])

    def test_arrow_and_return_frame_choose_independent_commands(self):
        self.assertEqual(legend(photo(64, 0)), (1, -35))
        self.assertEqual(legend(photo(66, 0)), (-1, -35))
        for direction in [64, 66]:
            left, right = row(direction), row(direction + 1)
            self.assertEqual(left["calls"][:5], right["calls"][:5])
            self.assertEqual(left["pad_history"][:4], right["pad_history"][:4])
            a, b = control(direction, 64), control(direction, 65)
            self.assertEqual(a[:5], b[:5])
            self.assertNotEqual(a[5], b[5])
            for seq, trial in ((a, left), (b, right)):
                np.testing.assert_allclose(
                    seq, [x["action"] for x in trial["trajectory"]], atol=1e-12, rtol=0
                )

    def test_index_requires_a_continuous_visit(self):
        with closing(Trial(build(64, 3))) as t:
            journey = Journey(t, 3, None)
            journey.grasp = True
            self.assertEqual(t.dt, 0.00025)
            t.data.qpos[0] = t.data.qpos[2] = journey.station
            for _ in range(399):
                journey(t)
            self.assertFalse(journey.route_clear)
            t.data.qpos[0] = t.data.qpos[2] = journey.station + 0.006
            journey(t)
            t.data.qpos[0] = t.data.qpos[2] = journey.station
            journey(t)
            self.assertFalse(journey.route_clear)
            for _ in range(399):
                journey(t)
            self.assertTrue(journey.route_clear)
            self.assertEqual(journey.result(t)["index_dwell_ms"], 100)

    def test_delivery_without_index_and_blind_overshoot(self):
        path = list(BlindSweep().commands)
        skip = path[:3] + [stroke(87, 1500), lift(87)]
        miss = run("reversing-rail", 64, 3, interface="servo", actions=skip)
        self.assertEqual(miss["reason"], "missed_index")
        self.assertEqual(miss["journey"]["longest_hold_ms"], 0)
        fixed = run("reversing-rail", 64, 3, interface="servo", actions=path)
        self.assertEqual(fixed["reason"], "end_stop")
        with patch.object(rail_shuttle, "STOP_MM", 5):
            prototype = run("reversing-rail", 64, 3, interface="servo", actions=path)
        self.assertTrue(prototype["success"])

    def test_loaded_return_and_release(self):
        for seed in (64, 65):
            r = run("reversing-rail", seed, 3, interface="servo", actions=control(64, seed))
            self.assertTrue(r["success"])
            self.assertTrue(r["journey"]["index_visited"])
            self.assertGreaterEqual(r["journey"]["longest_hold_ms"], 250)
            self.assertLess(r["journey"]["peak_link_error_mm"], 0.1)
            self.assertFalse(r["physics"]["external"])
