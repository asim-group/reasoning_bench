"""Blind Brake transfer quartets must hide both wax and ballast at reset."""

import json
import os
import unittest
from contextlib import closing
from itertools import product

import numpy as np
from lab.blind_brake import build
from lab.brake_transfer import config
from lab.core import Trial
from lab.experiment import joint_library, picture, run, sense


class BrakeTransferTests(unittest.TestCase):
    def test_domain_and_independent_ballast(self):
        for bad in (7, -1, 8.5, True):
            with self.assertRaises(ValueError):
                config(bad)
        for start in (8, 12):
            cases = [config(seed) for seed in range(start, start + 4)]
            self.assertEqual(len({case[0] for case in cases}), 1)
            self.assertEqual(len({case[3] for case in cases}), 4)
            wax = {case[1] for case in cases}
            self.assertEqual(len(wax), 2)
            self.assertEqual({c[1:3] for c in cases}, set(product(wax, (50, 75))))
            self.assertEqual(cases, [config(seed + 8) for seed in range(start, start + 4)])

    def test_public_inputs_match_within_each_quartet(self):
        for start in (8, 12):
            base = build("blind-brake", start, 3)
            with closing(Trial(base)) as a:
                for seed in range(start + 1, start + 4):
                    design = build("blind-brake", seed, 3)
                    self.assertEqual(base.prompt, design.prompt)
                    self.assertEqual(base.skills, design.skills)
                    self.assertNotEqual(base.world, design.world)
                    with closing(Trial(design)) as b:
                        self.assertEqual(json.dumps(sense(a)), json.dumps(sense(b)))
                        self.assertEqual(joint_library(a), joint_library(b))
                        np.testing.assert_array_equal(a.model.geom_matid, b.model.geom_matid)
                        np.testing.assert_allclose(a.data.geom_xpos, b.data.geom_xpos, atol=1e-8)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_matched_rgb(self):
        for start in (8, 12):
            images = []
            for seed in range(start, start + 4):
                with closing(Trial(build("blind-brake", seed, 3))) as t:
                    images.append([picture(t, camera) for camera in ("top", "side", "detail")])
            self.assertTrue(all(frames == images[0] for frames in images))

    def test_numeric_witnesses_converge(self):
        for seed in range(8, 16):
            nominal = run("blind-brake", seed, 3)
            actions = [step["action"] for step in nominal["trajectory"]]
            self.assertEqual(actions[10][-1], config(seed)[3])
            fine = run("blind-brake", seed, 3, actions=actions, dt=0.001)
            for record in (nominal, fine):
                with self.subTest(seed=seed, step=record["integration_ms"]):
                    self.assertEqual(record["interface"], "joints")
                    self.assertTrue(record["success"])
                    self.assertFalse(record["physics"]["external"])
                    self.assertFalse(record["physics"]["warnings"])
                    self.assertLess(record["physics"]["penetration_mm"], 0.6)
                    self.assertLess(record["support_loads"]["max_relative_residual"], 0.01)
                    self.assertEqual(
                        record["final"]["measurements"]["target_mm"], [config(seed)[0], -62]
                    )
            np.testing.assert_allclose(
                nominal["final"]["measurements"]["front_blue_mm"],
                fine["final"]["measurements"]["front_blue_mm"],
                atol=2,
                err_msg=f"Seed {seed} reference is sensitive to the time step",
            )

    def test_reference_calibration_preserves_every_public_input(self):
        for seed in range(12, 16):
            now = build("blind-brake", seed, 3)
            old = build("blind-brake", seed, 3, original_reference=True)
            self.assertEqual((now.substeps, old.substeps), (8, 4))
            self.assertEqual(build("blind-brake", seed + 8, 3).substeps, 8)
            self.assertEqual(
                (now.world, now.skills, now.prompt), (old.world, old.skills, old.prompt)
            )
            self.assertEqual(old.reference_skills["launch"][-1][0], -80.15)
            self.assertEqual(now.skills["launch"][-1][0], -80.15)
            self.assertEqual(now.reference_skills["probe"], old.reference_skills["probe"])

    def test_amber_threshold_cannot_choose_between_the_four_launches(self):
        # The same mark and the same side of the -6 mm threshold produce four
        # incompatible launches. Repeat one fixed timing on the other three.
        example = run("blind-brake", 12, 3)
        actions = [step["action"] for step in example["trajectory"]]
        for seed in range(12, 16):
            replay = run("blind-brake", seed, 3, actions=actions)
            probe = replay["trajectory"][5]["after"]["measurements"]
            self.assertLess(probe["rear_amber_mm"][0], -6)
            self.assertEqual(replay["reason"], "success" if seed == 12 else "budget")
