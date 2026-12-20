"""Real Panda contacts, hidden mass probes and assembly counterexamples."""

import json
import unittest
from contextlib import closing

import mujoco as mj
import numpy as np
from lab.assembly import TASKS, build
from lab.core import Trial


class AssemblyTests(unittest.TestCase):
    def test_reference_never_passes_through_the_table_and_stays_stable(self):
        for name in TASKS:
            for seed, level in ((1, 1), (0, 2), (3, 3)):
                design = build(name, seed, level)
                with self.subTest(name=name, seed=seed), closing(Trial(design)) as t:
                    m = t.model
                    boxes = (m.geom_contype == 2) & (m.geom_type == mj.mjtGeom.mjGEOM_BOX)
                    self.assertTrue(boxes.any())
                    lowest = []

                    def check_height(trial, mask=boxes, heights=lowest):
                        # Project each moving box onto world Z, including both
                        # teeth below the plug and rotated ends of long beams.
                        d = trial.data
                        half = np.sum(abs(d.geom_xmat[mask, 6:9]) * d.model.geom_size[mask], axis=1)
                        heights.append(np.min(d.geom_xpos[mask, 2] - half))

                    t.on_frame = check_height
                    self.assertLessEqual(len(design.reference), design.budget)
                    for stroke in design.reference:
                        self.assertFalse(t.success())
                        t.act(stroke)
                        self.assertFalse(t.error)
                    self.assertTrue(t.success())
                    self.assertGreater(t.contacts, 0)
                    self.assertFalse(t.external)
                    self.assertLess(t.peak_speed, 1)
                    self.assertLess(t.penetration, 0.001)
                    self.assertGreater(min(lowest), -0.001)
                    settled = t.data.qpos[:-9].copy()
                    t._settle(0.6)
                    self.assertTrue(t.success())
                    self.assertEqual(t.force, 0)
                    np.testing.assert_allclose(t.data.qpos[:-9], settled, atol=1e-4)

    def test_blind_probe_restore_and_strong_grasp(self):
        # The same public experiment in both scenes. Case zero changes mass.
        initial = []
        for seed in (0, 1):
            design = build("friction-lift", seed, 2)
            with self.subTest(seed=seed), closing(Trial(design)) as t:
                initial.append(json.dumps([design.prompt, design.skills, t.observe()]))
                before = np.array(list(t.observe().values()))
                z = t.act("sample_0")["case0"][2]
                weak = t.force
                self.assertGreater(weak, 0.1)
                self.assertAlmostEqual(z, 20 if seed == 0 else 30, delta=0.5)
                restored = np.array(list(t.act("return_0").values()))
                np.testing.assert_allclose(before, restored, atol=0.5)
                self.assertEqual(t.force, 0)
                self.assertGreater(t.act("collect_0")["case0"][2], 190)
                self.assertGreater(t.force, 5 * weak)
                self.assertFalse(t.success())
                t.act("deliver")
                self.assertFalse(t.error)
                self.assertEqual(t.success(), seed == 1)
        # Compare serialization too. A signed zero could betray a hidden mass.
        self.assertEqual(*initial)

    def test_holding_the_case_at_its_goal_is_not_a_delivery(self):
        design = build("friction-lift", 2, 1)
        # Stop just before opening, then finish the exact same descent.
        path = design.skills["deliver"]
        design.skills["lower"] = path[:3]
        design.skills["release"] = path[3:]
        with closing(Trial(design)) as t:
            t.act(design.reference[-2])
            t.act("lower")
            self.assertTrue(design.grade(t.data))
            self.assertGreater(t.force, 1)
            self.assertFalse(t.success())
            t.act("release")
            self.assertTrue(t.success())

    def test_unsupported_deck_drops_even_at_the_right_xy(self):
        design = build("span-bridge", 0, 2)
        with closing(Trial(design)) as t:
            for stroke in design.reference[-2:]:
                t.act(stroke)
            self.assertFalse(t.error)
            x, _, z = t.observe()["deck"]
            self.assertAlmostEqual(x, 150, delta=1)
            self.assertAlmostEqual(z, 16, delta=1)
            self.assertFalse(t.success())

    def test_wrong_tooth_spacing_leaves_plug_on_top_of_socket(self):
        design = build("twin-pin", 0, 2)
        with closing(Trial(design)) as t:
            self.assertNotEqual(design.reference[0], "lift_plug0")
            t.act("lift_plug0")
            t.act("seat_y92")
            self.assertFalse(t.error)
            self.assertAlmostEqual(t.observe()["plug0"][2], 56, delta=1)
            self.assertFalse(t.success())

    def test_unsupported_overhang_falls_after_release(self):
        design = build("cantilever", 0, 2)
        with closing(Trial(design)) as t:
            for stroke in design.reference[:-1]:
                t.act(stroke)
            t.act("stack_3_offset_100")
            self.assertFalse(t.error)
            self.assertLess(t.observe()["bar2"][2], 40)
            self.assertFalse(t.success())

    def test_occupied_pallet_bay_stops_the_gripper(self):
        with closing(Trial(build("pallet-cycle", 0, 2))) as t:
            t.act("lift_0")
            t.act("land_1")
            self.assertFalse(t.success())
            self.assertEqual(t.error, "overload")
