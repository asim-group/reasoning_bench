"""Reproduce the two independent decisions on the matched ballast fixtures."""

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
from lab.cli import _logs, _summary
from lab.rail_shuttle import BALLAST, insert
from lab.reversing_rail import build
from PIL import Image

from examples.rail_shuttle import Swing, TakeUp

TRIALS = Path(__file__).resolve().parents[1] / "docs/research/trials"


def image(folder, seed, step):
    p = folder / f"reversing-rail-{seed:04}"
    row = json.loads((p / "episode.json").read_bytes())
    frame = p / f"observation-{step}-1.png"
    if hashlib.sha256(frame.read_bytes()).hexdigest() != row["calls"][step]["image_sha256"][1]:
        raise ValueError("Invalid archived image")
    with Image.open(frame) as im:
        return np.array(im)


class BallastTests(unittest.TestCase):
    def test_matched_inertia_pairs(self):
        for start in range(BALLAST.start, BALLAST.stop, 4):
            group = [insert(s) for s in range(start, start + 4)]
            self.assertEqual(len({(v.station, v.target, v.direction) for v in group}), 1)
            self.assertEqual(len({(v.depth, v.clearance) for v in group}), 4)
            self.assertEqual({v.clearance for v in group}, {2, 8})
            self.assertEqual({v.depth for v in group[:2]}, {v.depth for v in group[2:]})
            for i in [start, start + 2]:
                a, b = build(i, 3), build(i + 1, 3)
                self.assertEqual((a.tendons, a.prompt, a.cameras), (b.tendons, b.prompt, b.cameras))
                self.assertEqual(a.substeps, 16)
                delta = [
                    (u, v)
                    for u, v in zip(a.world.splitlines(), b.world.splitlines(), strict=True)
                    if u != v
                ]
                self.assertEqual(len(delta), 1)
                self.assertTrue(all("<inertial " in x for x in delta[0]))

    def test_rgb_and_incomplete_groups(self):
        folder = TRIALS / "rail-ballast-rgb-001"
        rows = list(_logs(folder).values())
        self.assertEqual(_summary(rows)["groups_solved"], 2)
        partial = _summary(rows[:3])
        self.assertEqual(
            (partial["score"], partial["groups_solved"], partial["missing"]), (50, 0, 1)
        )
        with self.assertRaisesRegex(ValueError, "separately"):
            _summary([rows[0], dict(rows[1], seed=64)])
        start = image(folder, 96, 0)
        for row in rows[:4]:
            actor = Swing()
            seed = row["seed"]
            probe = image(folder, seed, 5)
            self.assertEqual(row["calls"][:4], rows[0]["calls"][:4])
            for i, step in enumerate(row["trajectory"]):
                cmd = actor.act({"prompt": row["prompt"], "rgb_side": probe if i == 5 else start})
                np.testing.assert_allclose(cmd, step["action"], atol=1e-12, rtol=0)

    def test_impulse_only_control(self):
        rows = list(_logs(TRIALS / "rail-ballast-contact-001").values())
        self.assertEqual(_summary(rows)["groups_solved"], 1)
        for row in rows:
            actor = TakeUp()
            for i, step in enumerate(row["trajectory"]):
                impulses = [
                    {"normal_impulse_ns": [round(v, 2) for v in p["normal_impulse_ns"]]}
                    for p in row["pad_history"][:i]
                ]
                cmd = actor.act({"pad_history": impulses})
                np.testing.assert_allclose(cmd, step["action"], atol=1e-12, rtol=0)
