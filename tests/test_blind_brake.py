"""Observational equivalence, timing sensitivity and contact ablations."""

import json
import os
import unittest
from contextlib import closing
from copy import copy

import mujoco as mj
import numpy as np
from lab.blind_brake import build
from lab.core import Trial
from lab.experiment import joint_library, picture, run, sense


class BlindBrakeTests(unittest.TestCase):
    def test_recessed_base_preserves_inertia_and_supports_weight(self):
        with (
            closing(Trial(build("blind-brake", 0, 1))) as old,
            closing(Trial(build("blind-brake", 128, 1))) as t,
        ):
            np.testing.assert_allclose(t.model.body_mass, old.model.body_mass)
            np.testing.assert_allclose(t.model.body_inertia, old.model.body_inertia)
            np.testing.assert_allclose(t.model.body_ipos, old.model.body_ipos)
            m, d = t.model, t.data
            table = m.geom("table").id
            for name in ("front_amber", "rear_amber", "rear_blue", "front_blue"):
                body = m.body(name)
                expected = {m.geom(f"{name}_glide{i}").id for i in range(3)}
                supports = set()
                for j, contact in enumerate(d.contact):
                    if table not in contact.geom:
                        continue
                    geom = next(g for g in contact.geom if g != table)
                    if m.geom_bodyid[geom] != body.id:
                        continue
                    supports.add(geom)
                    force = np.zeros(6)
                    mj.mj_contactForce(m, d, j, force)
                    self.assertAlmostEqual(float(force[0]), 9.81 * body.mass[0] / 3, places=5)
                self.assertEqual(supports, expected)

    def test_matched_public_inputs(self):
        for level in (1, 2, 3):
            targets = set()
            for seed in range(0, 8, 2):
                left, right = (build("blind-brake", i, level) for i in (seed, seed + 1))
                self.assertEqual(left.prompt, right.prompt)
                self.assertEqual(left.skills, right.skills)
                self.assertEqual(set(left.skills), {"probe", "launch"})
                self.assertNotEqual(left.world, right.world)
                self.assertNotEqual(
                    left.reference_skills["launch"], right.reference_skills["launch"]
                )
                with closing(Trial(left)) as a, closing(Trial(right)) as b:
                    targets.add(a.initial["target_mm"][0])
                    self.assertEqual(json.dumps(sense(a)), json.dumps(sense(b)))
                    self.assertEqual(joint_library(a), joint_library(b))
                    np.testing.assert_array_equal(a.model.geom_matid, b.model.geom_matid)
                    np.testing.assert_allclose(a.data.geom_xpos, b.data.geom_xpos, atol=1e-8)
            self.assertEqual(len(targets), 4)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_level_three_rgb_twins(self):
        with (
            closing(Trial(build("blind-brake", 0, 3))) as a,
            closing(Trial(build("blind-brake", 1, 3))) as b,
        ):
            for camera in ("top", "side", "detail"):
                self.assertEqual(picture(a, camera), picture(b, camera))

    def test_lower_level_witnesses_and_unmodified_templates(self):
        for level in (1, 2):
            for seed in (0, 1):
                self.assertTrue(run("blind-brake", seed, level)["success"])
        for seed in (0, 1):
            with closing(Trial(build("blind-brake", seed, 3))) as t:
                library = joint_library(t)
            default = run("blind-brake", seed, 3, actions=library["probe"] + library["launch"])
            self.assertFalse(default["success"])
            self.assertLess(default["final"]["measurements"]["front_blue_mm"][0], 30)

    def test_private_witness_convergence_and_wrong_timing(self):
        witnesses, probes = [], []
        for seed in (0, 1):
            nominal, fine = (run("blind-brake", seed, 3, dt=dt) for dt in (0.002, 0.001))
            for record in (nominal, fine):
                self.assertTrue(record["success"])
                self.assertEqual(record["interface"], "joints")
                self.assertFalse(record["physics"]["external"])
                self.assertLess(record["physics"]["penetration_mm"], 0.6)
                self.assertLess(record["physics"]["peak_speed_ratio"], 1)
                self.assertEqual(record["physics"]["warnings"], 0)
                self.assertGreaterEqual(record["final"]["tip_mm"][2], 80)
                self.assertGreater(record["normal_impulse_ns"], 0)
            for name in ("rear_amber_mm", "rear_blue_mm", "front_amber_mm", "front_blue_mm"):
                np.testing.assert_allclose(
                    nominal["final"]["measurements"][name],
                    fine["final"]["measurements"][name],
                    atol=2,
                )
            witnesses.append([step["action"] for step in nominal["trajectory"]])
            probes.append(nominal["trajectory"][5]["after"]["measurements"])
        self.assertEqual(witnesses[0][:10], witnesses[1][:10])
        self.assertLess(abs(probes[0]["rear_blue_mm"][0] - probes[1]["rear_blue_mm"][0]), 3)
        self.assertGreater(abs(probes[0]["rear_amber_mm"][0] - probes[1]["rear_amber_mm"][0]), 3)
        for seed, actions in enumerate(witnesses):
            wrong = run("blind-brake", seed, 3, actions=witnesses[1 - seed])
            self.assertFalse(wrong["success"])
            self.assertEqual(wrong["reason"], "budget")
            for delta in (-20, 20):
                mistimed = [a.copy() for a in actions]
                mistimed[10][-1] += delta
                missed = run("blind-brake", seed, 3, actions=mistimed)
                self.assertFalse(missed["success"])
                self.assertEqual(missed["reason"], "budget")

    def test_disable_puck_to_puck_contact(self):
        with closing(Trial(build("blind-brake", 0, 3))) as t:
            np.testing.assert_array_equal(t.model.jnt_type[:4], mj.mjtJoint.mjJNT_FREE)
            t.budget *= 6
            paths = joint_library(t, privileged=True)
            # Preserve the arm and ground contacts while removing the relay.
            t.model.geom_conaffinity[t.model.geom_contype == 2] = 1
            for vector in paths["probe"] + paths["launch"]:
                t.act(vector)
            self.assertFalse(t.error)
            self.assertGreater(t.contacts, 0)
            np.testing.assert_array_equal(t.data.qfrc_actuator[:-9], 0)
            for name in ("rear_blue_mm", "front_blue_mm"):
                np.testing.assert_allclose(t.observe()[name], t.initial[name], atol=0.1)
            self.assertFalse(t.success())
            # Counterfeit a geometrically correct endpoint without a single relay.
            for lane in ("rear", "front"):
                for color, x_mm in (("amber", -10), ("blue", t.initial["target_mm"][0])):
                    joint = t.model.body(f"{lane}_{color}").jntadr[0]
                    t.data.qpos[t.model.jnt_qposadr[joint]] = x_mm / 1000
            mj.mj_forward(t.model, t.data)
            self.assertTrue(t.design.grade(t.data))
            self.assertFalse(t.success())

    def test_reverse_impacts_fail_even_when_all_positions_pass(self):
        for seed in (0, 1):
            with closing(Trial(build("blind-brake", seed, 3))) as t:
                paths = joint_library(t, privileged=True)
                actions = paths["launch"] + paths["probe"]
                t.budget = len(actions)
                for vector in actions:
                    t.act(vector)
                self.assertFalse(t.error)
                self.assertTrue(t.design.grade(t.data))
                self.assertFalse(t.success())

    def test_direct_blue_contact_invalidates_later_valid_impacts(self):
        with closing(Trial(build("blind-brake", 1, 3))) as t:
            # Inject a real, shallow bumper-pad contact on a scratch copy. Restore
            # the unperturbed initial state so only the contact history differs.
            original = t.data
            t.data = copy(original)
            joint = t.model.body("front_blue").jntadr[0]
            start = t.model.jnt_qposadr[joint]
            pad = t.model.geom("pad_left")
            radius = t.model.geom("front_blue_bumper").size[0]
            t.data.qpos[start : start + 3] = t.data.geom("pad_left").xpos
            t.data.qpos[start] += pad.size[1] + radius - 0.00005
            t._step()
            self.assertGreater(t.force, 0)
            t.data = original
            paths = joint_library(t, privileged=True)
            actions = paths["probe"] + paths["launch"]
            t.budget = len(actions)
            for vector in actions:
                t.act(vector)
            self.assertFalse(t.error)
            self.assertTrue(t.design.grade(t.data))
            self.assertFalse(t.success())


if __name__ == "__main__":
    unittest.main()
