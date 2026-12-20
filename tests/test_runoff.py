"""Mechanics, layout and observation boundaries of the open-drop tray."""

import json
import os
import unittest
from contextlib import closing
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco as mj
import numpy as np
from marble_maze.control import MarbleTrial
from marble_maze.layout import cases, pair, solve, xy
from marble_maze.precision import PRECISION_SUITES
from marble_maze.runoff import apertures, slabs
from marble_maze.scene import RADIUS, WALL

from reasoning_bench.protocol import MARBLE
from reasoning_bench.replay import replay
from reasoning_bench.report import read_run
from reasoning_bench.runner import run
from tools.check_marble_control import corridors, pulses


def overlap(first, second):
    a, b, c, d = first
    x, y, z, w = second
    return min(c, z) > max(a, x) and min(d, w) > max(b, y)


class RunoffTests(unittest.TestCase):
    def test_exact_area_and_same_holes_across_gate_orders(self):
        for seed in (*PRECISION_SUITES["dev"], *PRECISION_SUITES["test"], 123456):
            a, b = pair(seed, maze="runoff")
            self.assertEqual(a.runoff, b.runoff)
            self.assertEqual(len(a.edges ^ b.edges), 2)
            for original, new in zip(pair(seed, maze="precision"), (a, b), strict=True):
                self.assertEqual(solve(original), solve(new))
                path = solve(new)
                self.assertGreaterEqual(sum(p in path for p, _ in new.runoff), 5)
                for start, past in new.runoff:
                    self.assertNotIn(past, path)
                    self.assertIn(tuple(sorted((start, past))), new.edges)
            cuts = list(apertures(a.runoff))
            h = 0.108 + WALL / 2
            pieces = list(slabs(cuts, h))
            self.assertAlmostEqual(
                sum((c - a) * (d - b) for a, b, c, d in pieces),
                4 * h * h - len(cuts) * 0.024 * 0.030,
            )
            for rect in pieces + cuts:
                x, y, z, w = rect
                self.assertTrue(-h <= x < z <= h and -h <= y < w <= h)
                self.assertGreaterEqual(min(z - x, w - y), 0.006 - 1e-10)
            self.assertFalse(any(overlap(i, j) for i, j in combinations(pieces + cuts, 2)))
            for (p, q), (x, y, z, w) in zip(a.runoff, cuts, strict=True):
                v = np.subtract(q, p)
                center = np.array([(x + z) / 2, (y + w) / 2])
                np.testing.assert_allclose(center, xy(p) + 0.027 * v, atol=1e-12)

    def test_actual_through_holes_and_full_tilt_falls(self):
        for layout in pair(0, maze="runoff"):
            with closing(MarbleTrial(layout)) as t:
                for x, y, z, w in apertures(layout.runoff):
                    d = mj.MjData(t.model)
                    d.joint("marble").qpos[:3] = [(x + z) / 2, (y + w) / 2, RADIUS]
                    mj.mj_step(t.model, d, nstep=52)
                    self.assertLess(d.joint("marble").qpos[2], -0.006)
                for command in pulses(corridors(layout), False):
                    t.step(command)
                    if t.done:
                        break
                self.assertEqual(t.reason, "fell_through")
                x, y, z = t.local
                self.assertLess(z, -0.003)
                self.assertTrue(
                    any(a <= x <= c and b <= y <= d for a, b, c, d in apertures(layout.runoff))
                )

    def test_inertia_changes_without_an_external_shape_or_mass_change(self):
        layout = pair(0, maze="runoff")[0]
        for kind, ratio in (("solid", 0), ("shell", 0.8)):
            with closing(MarbleTrial(layout, ball=kind)) as t:
                b = t.model.body("ball")
                self.assertEqual(b.mass[0], 0.003)
                self.assertEqual(t.model.geom("marble").size[0], RADIUS)
                factor = 0.4 * (1 - ratio**5) / (1 - ratio**3)
                np.testing.assert_allclose(b.inertia / (0.003 * RADIUS**2), factor, rtol=1e-8)
        with self.assertRaises(ValueError):
            MarbleTrial(pair(0, maze="precision")[0], ball="shell")

    def test_pair_identity_and_altered_construction(self):
        for split in ("dev", "test"):
            suite = cases(split, maze="runoff", ball="paired")
            self.assertEqual(len(suite), 2 * len(PRECISION_SUITES[split]))
            for seed in PRECISION_SUITES[split]:
                a, b = (c for c in suite if c.seed == seed)
                self.assertEqual(a.layout, b.layout)
                self.assertEqual({a.paired_ball, b.paired_ball}, {"solid", "shell"})
                self.assertTrue(a.id.startswith("mi-"))
        with (
            TemporaryDirectory() as tmp,
            patch(
                "lab.agents.ask", return_value=({"call": {"name": "stop", "arguments": {}}}, "test")
            ) as api,
        ):
            root = Path(tmp)
            result = run(
                out=root,
                policy="agent",
                model="codex/test",
                images="never",
                task=MARBLE,
                maze="runoff",
                ball="paired",
                progress=False,
            )
            self.assertEqual(result["ball"], "paired")
            self.assertTrue(result["canonical_prompt"])
            self.assertEqual(len(replay(root)), 2)
            left, right = api.call_args_list
            self.assertEqual(left, right)
            self.assertIn("red-bordered openings", left.args[2])
            _, rows, _ = read_run(root)
            self.assertNotEqual(rows[0]["scene_sha256"], rows[1]["scene_sha256"])
            self.assertNotIn("construction", left.args[2])
            rows[1]["construction"] = rows[0]["construction"]
            (root / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaises(ValueError):
                read_run(root)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_paired_model_reset_is_indistinguishable(self):
        with (
            TemporaryDirectory() as tmp,
            patch(
                "lab.agents.ask", return_value=({"call": {"name": "stop", "arguments": {}}}, "test")
            ) as api,
        ):
            run(
                out=tmp,
                policy="agent",
                model="codex/test",
                task=MARBLE,
                maze="runoff",
                ball="paired",
                camera_only=True,
                progress=False,
            )
            left, right = api.call_args_list
            self.assertEqual(len(left.args[4]), 1)
            self.assertEqual(left, right)
            self.assertNotIn('"marble":', left.args[2])
