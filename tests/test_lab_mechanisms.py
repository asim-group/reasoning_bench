"""Mechanical controls for five Panda fixtures, independent of any model."""

import unittest
from contextlib import closing

import mujoco as mj
import numpy as np
from lab.core import Trial
from lab.mechanisms import TASKS, build


class MechanismTests(unittest.TestCase):
    def test_wheel_joint_lift_clears_the_crank(self):
        from lab.experiment import joint_library, run

        design = build("index-wheel", 2, 3)
        for key, path in design.joint_skills.items():
            straight = design.skills[key]
            self.assertEqual(straight[-1][:2], straight[-2][:2])
            self.assertEqual(path[:-1], straight[:-1])
            self.assertEqual(path[-1][1:], straight[-1][1:])
            dx = -2 if key.startswith("cw_") else 2
            self.assertAlmostEqual(path[-1][0] - straight[-1][0], dx)
        with closing(Trial(design)) as t:
            library = joint_library(t)
            actions = [step for key in design.reference for step in library[key]]
        for dt in (0.002, 0.001):
            with self.subTest(dt=dt):
                loads = []

                def monitor(t, loads=loads):
                    if t.used == len(actions):
                        loads.append(t.force)

                result = run(
                    "index-wheel", 2, 3, interface="joints", actions=actions, dt=dt, on_step=monitor
                )
                self.assertTrue(result["success"])
                self.assertLess(max(loads), 2.0)

    def test_curriculum_and_reference_strokes(self):
        for name in TASKS:
            self.assertGreater(len({build(name, i, 1).world for i in range(6)}), 1)
            previous = 0
            for level in (1, 2, 3):
                design = build(name, 3, level)
                with self.subTest(name=name, level=level), closing(Trial(design)) as trial:
                    self.assertGreater(len(design.reference), previous)
                    previous = len(design.reference)
                    self.assertLessEqual(previous, design.budget)
                    for stroke in design.reference:
                        self.assertFalse(trial.success())
                        trial.act(stroke)
                        self.assertFalse(trial.error)
                    self.assertTrue(trial.success())
                    self.assertGreater(trial.contacts, 0)
                    self.assertLess(trial.peak_speed, 1.0)
                    self.assertLess(trial.penetration, 0.001)
                    # Only the hand and seven actuated joints can be driven.
                    np.testing.assert_array_equal(trial.data.qfrc_actuator[:-9], 0)
                    np.testing.assert_array_equal(trial.data.xfrc_applied, 0)

    def test_no_contact_no_solution(self):
        for name in TASKS:
            design = build(name, 0, 1)
            with self.subTest(name=name), closing(Trial(design)) as trial:
                mask = trial.model.geom_contype == 16
                trial.model.geom_conaffinity[mask] = 0
                trial.model.geom_contype[mask] = 0
                for stroke in design.reference:
                    trial.act(stroke)
                self.assertFalse(trial.error)
                self.assertFalse(trial.success())
                np.testing.assert_allclose(trial.data.qpos[:-9], 0, atol=1e-5)

    def test_gate_stops_against_the_first_bolt(self):
        design = build("crossbolt", 0, 1)
        with closing(Trial(design)) as trial:
            # Attempt the traversal before sliding the interfering bolt away.
            end = trial.act(design.reference[-1])
            self.assertFalse(trial.success())
            self.assertEqual(trial.error, "overload")
            # At impact the 17 mm carriage half width meets a 9 mm half width bolt.
            self.assertAlmostEqual(abs(end["gate_x_mm"]), 26.0, delta=0.5)

    def test_too_deep_to_clear_the_lower_keeper(self):
        design = build("spring-latch", 0, 1)
        with closing(Trial(design)) as trial:
            self.assertEqual(trial.initial["A"]["keeper_floor_ceiling_mm"], [38, 54])
            state = trial.act("A_rear_24")["A"]
            self.assertLess(state["travel_y_mm"], 12)
            self.assertAlmostEqual(state["ear_center_z_mm"], 64, delta=0.1)
            self.assertFalse(trial.success())

    def test_latched_spring_load_is_carried_by_the_keeper(self):
        design = build("spring-latch", 0, 1)
        for dt in (0.001, 0.002):
            with self.subTest(dt=dt), closing(Trial(design, dt=dt)) as trial:
                trial.act(design.reference[0])
                self.assertTrue(trial.success())
                m, d = trial.model, trial.data
                spring = m.joint("spring_A").dofadr[0]
                self.assertGreater(d.qfrc_spring[spring], 5.0)
                contact_force = np.zeros(6)
                reaction = 0.0
                for i, contact in enumerate(d.contact):
                    ids = m.geom_bodyid[contact.geom]
                    if set(ids) == {m.body("spring_A").id, m.body("fixture").id}:
                        mj.mj_contactForce(m, d, i, contact_force)
                        reaction += contact_force[0] * abs(contact.frame[2])
                expected = d.qfrc_spring[spring] - m.body("spring_A").mass[0] * 9.81
                self.assertAlmostEqual(reaction, expected, delta=0.03)
