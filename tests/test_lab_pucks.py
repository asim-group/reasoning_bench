"""Regression tests for the free-body table and its negative controls."""

import json
import unittest
from contextlib import closing

import mujoco as mj
import numpy as np
from lab.core import Trial
from lab.experiment import run
from lab.pucks import TASKS, build


class SlidingTests(unittest.TestCase):
    def test_numeric_slot_withdrawal_and_impulse_convergence(self):
        samples = []
        for dt in (0.002, 0.001):
            trial = run("slot-turn", 2, 3, dt=dt, interface="joints")
            self.assertTrue(trial["success"])
            self.assertEqual(trial["integration_ms"], dt * 250)
            self.assertGreaterEqual(trial["final"]["tip_mm"][2], 80)
            self.assertEqual(trial["physics"]["final_hand_force_n"], 0)
            self.assertLess(trial["support_loads"]["max_relative_residual"], 0.01)
            samples.append(trial["normal_impulse_ns"])
        self.assertGreater(min(samples), 0)
        self.assertLess(abs(samples[0] / samples[1] - 1), 0.05)

    def test_curriculum_and_contact_driven_reference(self):
        for name in TASKS:
            self.assertGreater(len({build(name, i, 2).world for i in range(6)}), 1)
            for level in (1, 2, 3):
                design = build(name, 0, level)
                self.assertLessEqual(len(design.reference), design.budget)
                self.assertTrue(set(design.reference) <= set(design.skills))
                with self.subTest(name=name, level=level), closing(Trial(design)) as t:
                    json.dumps(t.initial, allow_nan=False)
                    # Workpieces have free joints. Only the Panda is actuated.
                    np.testing.assert_array_equal(t.model.jnt_type[:-9], mj.mjtJoint.mjJNT_FREE)
                    for stroke in design.reference:
                        self.assertFalse(t.success())
                        t.act(stroke)
                        self.assertFalse(t.error)
                    self.assertGreater(t.contacts, 0)
                    self.assertLess(t.penetration, 0.002)
                    self.assertLess(t.peak_speed, 1.0)
                    self.assertTrue(t.success())
                    t._settle(0.25)
                    self.assertTrue(t.success())
                    self.assertFalse(t.external)
                    np.testing.assert_array_equal(t.data.qfrc_actuator[:-9], 0)

    def test_matched_visible_lanes_require_different_release_speeds(self):
        designs = [build("shuffleboard", seed, 3) for seed in (0, 4)]
        self.assertEqual(designs[0].prompt, designs[1].prompt)
        self.assertEqual(designs[0].skills, designs[1].skills)
        with closing(Trial(designs[0])) as a, closing(Trial(designs[1])) as b:
            self.assertEqual(a.initial, b.initial)
            np.testing.assert_allclose(a.data.geom_xpos, b.data.geom_xpos, atol=1e-8)
            grippy = a.act("brass_360")
            slick = b.act("brass_360")
            self.assertGreater(slick["brass_mm"][0] - grippy["brass_mm"][0], 15)
            self.assertEqual(grippy["blue_mm"], slick["blue_mm"])
            # Repeat identical commands. Only one wax should land in the ring.
            a.act("blue_360")
            b.act("blue_360")
            self.assertTrue(a.success())
            self.assertFalse(b.success())

    def test_relay_requires_the_intermediate_collision(self):
        design = build("relay-impact", 0, 3)
        with closing(Trial(design)) as t:
            # Remove striker-to-receiver collision but preserve hand and table contacts.
            t.model.geom_conaffinity[t.model.geom_contype == 2] = 1
            t.act(design.reference[0])
            self.assertGreater(t.contacts, 0)
            self.assertFalse(t.success())
            self.assertGreater(t.observe()["amber_mm"][0], 20)
            np.testing.assert_allclose(t.observe()["blue_mm"], [6, 0], atol=0.2)

    def test_relay_impact_and_step_convergence(self):
        design = build("relay-impact", 0, 3)
        landings, impulses = [], []
        for dt in (0.002, 0.001):
            with self.subTest(dt=dt), closing(Trial(design, dt=dt)) as t:
                self.assertAlmostEqual(t.dt, dt / 4)
                self.assertAlmostEqual(t.dt, t.model.opt.timestep)
                impulses.append(self._strike(t))
                landings.append(t.data.body("receiver").xpos[0])
                self.assertTrue(t.success())
                self.assertLess(t.penetration, 0.0006)
                self.assertAlmostEqual(t.data.time, 3.84, places=5)
        self.assertAlmostEqual(*landings, delta=0.0025)
        self.assertAlmostEqual(*impulses, delta=0.001)

    def _strike(self, t):
        """Integrate observed bumper impulse and floor drag over the collision."""
        m, d = t.model, t.data
        bodies = [m.body(name).id for name in ("striker", "receiver")]
        weights = m.body_mass[bodies]
        indices = m.body_dofadr[bodies]
        step = t._step
        transfer = 0.0
        delta_p, drag, force = np.zeros(2), np.zeros(2), np.zeros(6)

        def watch():
            nonlocal transfer
            before = d.qvel[indices].copy()
            step()
            if not d.ncon:
                return
            pairs = m.geom_bodyid[d.contact.geom]
            if not any(set(pair) == set(bodies) for pair in pairs):
                return
            delta_p[:] += weights * (d.qvel[indices] - before)
            for i, pair in enumerate(pairs):
                mj.mj_contactForce(m, d, i, force)
                # The world-frame force on geom 2 is R^T times the contact force.
                impulse = t.dt * (force[:3] @ d.contact[i].frame.reshape(3, 3)[:, 0])
                first, second = pair
                if set(pair) == set(bodies):
                    transfer += impulse if second == bodies[1] else -impulse
                elif first == 0 and second in bodies:
                    drag[bodies.index(second)] += impulse
                elif second == 0 and first in bodies:
                    drag[bodies.index(first)] -= impulse

        t._step = watch
        t.act("strike_260")
        self.assertGreater(transfer, 0.015)
        self.assertTrue((drag < 0).all())
        np.testing.assert_allclose(delta_p - drag, [-transfer, transfer], atol=1e-6)
        return transfer

    def test_domino_cascade_stays_within_contact_tolerance(self):
        design = build("domino-fork", 0, 2)
        with closing(Trial(design, dt=0.001)) as t:
            for stroke in design.reference:
                t.act(stroke)
            self.assertTrue(t.success())
            self.assertLess(t.penetration, 0.002)
            for branch, fallen in t.observe()["fallen_counts"].items():
                self.assertEqual(fallen, 5 if branch in design.reference else 0)

    def test_slot_rejects_misaligned_entry(self):
        design = build("slot-turn", 3, 3)
        with closing(Trial(design)) as t:
            # The billet is outside the feed path until the guide straightens it.
            t.act(design.reference[-1])
            self.assertFalse(t.success())
            self.assertGreater(abs(t.observe()["yaw_deg"]), 10)

    def test_south_slot_lift_leaves_billet_at_guide(self):
        # Both loading directions and all three stop depths use the same skills.
        for seed in (2, 23, 26):
            for dt in (0.002, 0.001):
                with self.subTest(seed=seed, dt=dt):
                    result = run("slot-turn", seed, 3, dt=dt, interface="joints")
                    moves = result["trajectory"]
                    self.assertTrue(result["success"], result["reason"])
                    pressed, lifted = [
                        step["after"]["measurements"]["billet_mm"] for step in moves[2:4]
                    ]
                    self.assertAlmostEqual(pressed[1], -64, delta=1)
                    np.testing.assert_allclose(lifted, pressed, atol=0.5)
                    self.assertLess(result["physics"]["peak_hand_force_n"], 75)
