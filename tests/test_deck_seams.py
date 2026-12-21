"""The fixed-surface diagnostic must leave the scored maze and solver alone."""

import unittest
from contextlib import closing
from unittest.mock import patch

import mujoco as mj
import numpy as np
from marble_maze.layout import pair
from marble_maze.scene import xml
from marble_maze.servo import ServoTrial

from reasoning_bench.protocol import MARBLE
from reasoning_bench.robots import select_robot
from tools.check_deck_seams import audit, fixture


class DeckSeamTests(unittest.TestCase):
    def test_real_holes_and_both_lips_of_a_groove_remain_collidable(self):
        _, arm = select_robot("so101", task=MARBLE)
        layout = pair(0, maze="escapement")[0]
        with closing(ServoTrial(layout, arm=arm, union_deck=True)) as trial:
            m, d = trial.model, trial.data
            original = m.geom_contype.copy()
            ids = trial.union_deck.ids
            self.assertEqual(np.count_nonzero(original[ids]), 1)

            def deck_contacts(xyz):
                d.qpos[trial.ball_xyz] = xyz
                trial.union_deck.update()
                mj.mj_forward(m, d)
                return [
                    c
                    for c in d.contact
                    if trial.ball_geom in c.geom and any(i in trial.deck for i in c.geom)
                ]

            self.assertEqual(len(deck_contacts([-0.078, -0.054, 0.00599])), 1)
            self.assertEqual(len(deck_contacts([0.079, 0.065, 0.0058])), 2)
            from marble_maze.runoff import apertures

            for a, b, c, e in apertures(layout.runoff):
                self.assertFalse(deck_contacts([(a + c) / 2, (b + e) / 2, 0.002]))
            self.assertEqual(len(deck_contacts([-0.079, -0.054, 0.00599])), 1)
        self.assertTrue(np.all(m.geom_contype[ids] == 1))
        self.assertTrue(np.all(m.geom_conaffinity[ids] == 2))

    def test_native_contacts_on_equal_volumes(self):
        actual = mj.MjModel.from_xml_string(xml(pair(0, maze="escapement")[0]))
        for split in (False, True):
            model, _ = fixture(split, 0.0, -4.0)
            self.assertEqual((model.nq, model.nv, model.nu), (7, 6, 0))
            np.testing.assert_array_equal(model.opt.gravity, actual.opt.gravity)
            np.testing.assert_array_equal(model.body("ball").inertia, actual.body("ball").inertia)
            self.assertEqual(model.opt.integrator, actual.opt.integrator)
            self.assertEqual(model.opt.cone, actual.opt.cone)
            names = ["deck_1", "deck_3"] if split else ["deck_1"]
            bounds = []
            for name in names:
                slab = model.geom(name)
                x, _, z = slab.pos
                w, h, depth = slab.size
                self.assertEqual(z + depth, 0)
                self.assertEqual(h, 0.012)
                bounds.append((x - w, x + w))
            self.assertEqual(bounds[0][0], -0.012)
            self.assertEqual(bounds[-1][1], 0.012)
            if split:
                self.assertEqual(bounds[0][1], bounds[1][0])
            for name in [*names, "marble"]:
                for attr in ("condim", "solref", "solimp", "friction", "contype", "conaffinity"):
                    np.testing.assert_array_equal(
                        getattr(model.geom(name), attr), getattr(actual.geom(name), attr)
                    )

    def test_no_benchmark_intervention_and_seam_loss_at_all_steps(self):
        layout = pair(0, maze="escapement")[0]
        before = xml(layout)
        callbacks = (mj.get_mjcb_contactfilter(), mj.get_mjcb_control())
        with patch.object(ServoTrial, "step", side_effect=AssertionError("Scored trial")):
            report = audit()
        self.assertEqual(before, xml(layout))
        self.assertEqual(callbacks, (mj.get_mjcb_contactfilter(), mj.get_mjcb_control()))
        self.assertCountEqual(
            [(r["launch_mm_s"], r["step_ms"]) for r in report["runs"]],
            [(speed, dt) for speed in (0, 30, 50) for dt in (1, 0.5, 0.25)],
        )
        for row in report["runs"]:
            one, two = row["single"], row["split"]
            self.assertEqual(row["union"], one)
            self.assertEqual(one["dual_contact_ms"], 0)
            self.assertGreater(two["both_loaded_ms"], 0)
            self.assertIsNotNone(one["first_cross_ms"])
            if row["incline_rad"]:
                self.assertIsNone(two["first_cross_ms"])
                self.assertLess(two["end_speed_mm_s"], 0)
            else:
                self.assertIsNotNone(two["first_cross_ms"])
                self.assertGreater(row["extra_speed_loss_mm_s"], 0.5)
