"""Optical calibration, timing side channels and near-equal loads."""

import json
import os
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from balance.control import BalanceTrial
from balance.layout import PROMPT, cases, pair
from balance.optics import BalanceCamera
from marble_maze.cycles import exposure_cache

from examples.see_balance import needle_deg
from reasoning_bench.presets import PRESETS
from reasoning_bench.protocol import observation
from reasoning_bench.replay import replay
from reasoning_bench.robot_tools import describe, instructions
from reasoning_bench.runner import run


class ScaleTests(unittest.TestCase):
    def test_close_pairs_cross_mass_order_and_trim(self):
        for rig in range(8):
            a, b = pair(rig * 2, level=5)
            c, d = pair(rig * 2 + 1, level=5)
            self.assertEqual(a.masses, c.masses)
            self.assertEqual(b.masses, d.masses)
            self.assertEqual(sorted(a.masses), sorted(b.masses))
            self.assertNotEqual(np.argmax(a.masses), np.argmax(b.masses))
            self.assertEqual(a.trim_x, b.trim_x)
            self.assertEqual(a.trim_x, -c.trim_x)
            self.assertEqual(c.trim_x, d.trim_x)
            self.assertTrue(all(x.public() == a.public() for x in (b, c, d)))
            top, next_best, _ = sorted(a.masses, reverse=True)
            self.assertAlmostEqual(1000 * (top - next_best), (3, 5, 7, 10)[rig % 4])

    def test_scale_hides_moving_wrist_before_and_after_probe(self):
        image = np.zeros((640, 640, 3), dtype=np.uint8)
        with (
            TemporaryDirectory() as folder,
            patch("balance.control.BalanceTrial.image", return_value=image),
            patch("reasoning_bench.runner.load_policy") as loader,
        ):
            act = loader.return_value.act
            act.side_effect = ["probe 0 110", "stop"] * 2
            result = run(
                task="balance",
                policy="test:act",
                level=5,
                camera_only=True,
                camera="scale",
                renderer="cycles",
                out=folder,
            )
            self.assertEqual(result["camera"], "scale")
            self.assertEqual(result["renderer"], "cycles")
            self.assertEqual(len(act.call_args_list), 4)
            for call in act.call_args_list:
                obs = call.args[0]
                self.assertIs(obs["rgb"], image)
                for packet in (obs, describe(obs)):
                    self.assertTrue({"proprio", "robot", "needle_deg"}.isdisjoint(packet))
                self.assertNotIn("Proprio", instructions(obs))
            self.assertEqual(len(replay(folder)), 2)
            path = Path(folder, "run.json")
            meta = json.loads(path.read_text())
            meta.pop("camera")
            path.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                replay(folder)

    def test_no_hidden_properties_in_render_input(self):
        scenes = []
        for case in cases(seeds=[0, 1], level=5):
            with (
                closing(BalanceTrial(case.layout, arm=PRESETS["panda"], renderer="cycles")) as t,
                closing(BalanceCamera(t)) as camera,
            ):
                spec = camera.description(t)
                self.assertAlmostEqual(spec["ortho_m"], 0.68)
                self.assertEqual(set(spec["prints"]), {"ceramic", "case"})
                self.assertFalse(any(o["material"].startswith("panda") for o in spec["objects"]))
                scenes.append((spec, camera.snapshot(t)))
        self.assertTrue(all(scene == scenes[0] for scene in scenes[1:]))

    @unittest.skipUnless(os.environ.get("BENCH_CYCLES") == "1", "requires Blender")
    def test_physical_needle_and_shared_reset(self):
        stats = self.enterContext(exposure_cache())
        resets = []
        for layout in pair(0, level=5):
            with closing(
                BalanceTrial(layout, arm=PRESETS["panda"], camera="scale", renderer="cycles")
            ) as t:
                t.robot = "panda"
                for i, action in enumerate((None, "probe 0 110")):
                    if action:
                        t.step(action)
                    state = t.data.qpos.copy(), t.data.qvel.copy(), t.data.time
                    rgb = observation(
                        t, "discrete", PROMPT, i, False, True, task="balance", camera_only=True
                    )["rgb"]
                    self.assertAlmostEqual(needle_deg(rgb), t.angle, delta=0.3)
                    if not i:
                        resets.append(rgb.copy())
                    rgb[:] = 0
                    self.assertTrue(t.image().any())
                    np.testing.assert_array_equal(t.data.qpos, state[0])
                    np.testing.assert_array_equal(t.data.qvel, state[1])
                    self.assertEqual(t.data.time, state[2])
            self.assertTrue(t.cycles.closed)
        np.testing.assert_array_equal(*resets)
        self.assertEqual(stats, {"hits": 1, "misses": 1})
