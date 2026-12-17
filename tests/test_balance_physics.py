"""Exercise the passive Balance rig directly in MuJoCo, without the arm policy."""

import unittest
from math import atan2, degrees, radians, sin
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from balance.layout import Layout
from balance.predict import YOKE_INERTIA, YOKE_MOMENT
from balance.scene import LIMIT, xml


class BalancePhysicsTests(unittest.TestCase):
    def test_fixed_rig_and_unmarked_weights(self):
        layout = Layout(1, (0.1, 0.2, 0.3))
        m = mj.MjModel.from_xml_string(xml(layout))
        np.testing.assert_allclose(m.opt.gravity, [0, 0, -9.81])
        self.assertEqual(m.geom("base").bodyid[0], 0)
        np.testing.assert_allclose(2 * m.geom("base").size, [0.36, 0.18, 0.02])
        np.testing.assert_allclose(m.body("beam").pos, [0, 0.10, 0.18])
        np.testing.assert_allclose(m.joint("pivot").axis, [0, 1, 0])
        self.assertFalse(m.joint("pivot").limited[0])
        self.assertAlmostEqual(m.joint("pivot").damping[0], layout.damping)
        self.assertEqual(m.nu, 1)
        self.assertEqual(m.actuator_trnid[0, 0], m.joint("reference_slide").id)
        np.testing.assert_allclose(2 * m.geom("bar").size, [0.60, 0.07, 0.015])
        self.assertAlmostEqual(m.body("beam").mass[0], 0.35)
        self.assertGreaterEqual(m.geom("mat").friction[0], 0.85)
        for side in ("front", "back"):
            self.assertAlmostEqual(2 * m.geom(f"rail_{side}").size[2], 0.004)
        for i, mass in enumerate(layout.masses):
            cube = m.body(f"cube{i}")
            shell = m.geom(f"cube{i}")
            self.assertAlmostEqual(cube.mass[0], mass)
            np.testing.assert_allclose(cube.pos, [0.1 * (i - 1), -0.15, 0.025])
            np.testing.assert_allclose(2 * shell.size, [0.05] * 3)
            self.assertEqual(shell.matid[0], m.geom("reference").matid[0])

    def test_reference_has_a_physical_housing(self):
        m = mj.MjModel.from_xml_string(xml(Layout(1, (0.1, 0.2, 0.3))))
        d = mj.MjData(m)
        # A loose cube 49 mm from the captive reference overlaps it by 1 mm.
        d.joint("free0").qpos[:3] = -0.191, 0.10, 0.2135
        mj.mj_forward(m, d)
        pair = {m.geom("cube0").id, m.geom("reference").id}
        self.assertTrue(any(set(c.geom) == pair and c.dist < 0 for c in d.contact))

    def test_reference_alone_turns_the_beam_and_loads_the_left_stop(self):
        m = mj.MjModel.from_xml_string(xml(Layout(1, (0.1, 0.2, 0.3))))
        d = mj.MjData(m)
        pivot = d.joint("pivot")
        axis = m.joint("pivot").dofadr[0]
        mj.mj_forward(m, d)
        self.assertAlmostEqual(-d.qfrc_bias[axis], -0.100 * 9.81 * 0.240)
        mj.mj_step(m, d, nstep=100)
        self.assertLess(degrees(pivot.qpos[0]), -8)
        mj.mj_step(m, d, nstep=1900)
        stop = m.geom("stop_left").id
        force = np.zeros(6)
        # Sample a further second. The weight should rest on one pad without
        # the spurious torque spikes caused by a zero contact inverse mass.
        for _ in range(500):
            mj.mj_step(m, d)
            self.assertAlmostEqual(degrees(pivot.qpos[0]), -18, delta=0.01)
            self.assertLess(abs(degrees(pivot.qvel[0])), 0.01)
            self.assertEqual(d.qfrc_applied[axis], 0)
            self.assertEqual(d.qfrc_actuator[axis], 0)
            contacts = [i for i, c in enumerate(d.contact) if stop in c.geom]
            self.assertEqual(len(contacts), 1)
            i = contacts[0]
            mj.mj_contactForce(m, d, i, force)
            c = d.contact[i]
            normal = c.frame[:3] if c.geom[0] == stop else -c.frame[:3]
            lever = c.pos - d.body("beam").xpos
            # Normal force times perpendicular distance must cancel gravity.
            moment = np.cross(lever, force[0] * normal)[1]
            self.assertAlmostEqual(moment, d.qfrc_bias[axis], delta=0.0001)

        # Removing just the pad removes the limit. No invisible hinge
        # constraint or controller can catch the descending left arm.
        m.geom("stop_left").contype[:] = 0
        m.geom("stop_left").conaffinity[:] = 0
        mj.mj_step(m, d, nstep=100)
        self.assertLess(degrees(pivot.qpos[0]), -22)

    def test_unloaded_pendulum_returns_to_zero_under_gravity(self):
        # Remove the captive reference and its actuator for a bare-beam calibration.
        root = ET.fromstring(xml(Layout(1, (0.1, 0.2, 0.3))))
        beam = root.find(".//body[@name='beam']")
        beam.remove(beam.find("body[@name='reference']"))
        root.remove(root.find("actuator"))
        m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        d = mj.MjData(m)
        pivot = d.joint("pivot")
        pivot.qpos[0] = radians(8)
        mj.mj_forward(m, d)
        yoke = m.body("yoke")
        drop = -(yoke.pos[2] + yoke.ipos[2])
        self.assertAlmostEqual(yoke.mass[0] * drop, YOKE_MOMENT)
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, yoke.iquat)
        inertia = (rotation.reshape(3, 3)[1] ** 2 @ yoke.inertia) + yoke.mass[0] * drop**2
        self.assertAlmostEqual(inertia, YOKE_INERTIA)
        restoring = 9.81 * (0.45 * 0.06 + YOKE_MOMENT) * sin(radians(8))
        self.assertAlmostEqual(d.qfrc_bias[m.joint("pivot").dofadr[0]], restoring)
        m.opt.enableflags |= mj.mjtEnableBit.mjENBL_ENERGY
        mj.mj_forward(m, d)
        baseline = d.energy.sum()
        mj.mj_step(m, d, nstep=350)
        self.assertLess(pivot.qpos[0], 0)
        self.assertLess(d.energy.sum(), baseline)
        mj.mj_step(m, d, nstep=1650)
        self.assertAlmostEqual(degrees(pivot.qpos[0]), 0, delta=0.01)
        self.assertAlmostEqual(degrees(pivot.qvel[0]), 0, delta=0.01)

    def test_settled_angle_matches_loaded_centre_of_mass(self):
        m = mj.MjModel.from_xml_string(xml(Layout(2, (0.1, 0.2, 0.3))))
        for x in (0.216, 0.24, 0.245):
            with self.subTest(x=x):
                d = mj.MjData(m)
                d.joint("free0").qpos[:3] = x, 0.10, 0.2135
                mj.mj_step(m, d, nstep=2500)
                # Both cubes sit 33.5 mm above the axis and reduce the restoring moment.
                angle = atan2(0.1 * (x - 0.24), 0.45 * 0.06 + YOKE_MOMENT - 0.2 * 0.0335)
                self.assertAlmostEqual(
                    degrees(d.joint("pivot").qpos[0]), degrees(angle), delta=0.05
                )

    def test_extreme_loads_dissipate_energy_and_remain_on_the_beam(self):
        for side, mass, x, slide, trim, initial in (
            ("left", 0.05, 0.05, 0.0, -0.08, 0.0),
            ("right", 0.28, 0.25, 0.0, 0.06, 0.0),
            ("right", 0.40, 0.25, 0.09, 0.08, 0.0),
            ("right", 0.40, 0.25, 0.09, 0.08, -LIMIT),
        ):
            with self.subTest(side=side, mass=mass, initial=initial):
                layout = Layout(
                    4, (mass, 0.12, 0.17), counterweight=0.39, damping=0.052, trim_x=trim
                )
                m = mj.MjModel.from_xml_string(xml(layout))
                d = mj.MjData(m)
                d.actuator("reference_motor").ctrl[0] = slide
                d.joint("reference_slide").qpos[0] = slide
                pivot, beam, cube = d.joint("pivot"), d.body("beam"), d.body("cube0")
                pivot.qpos[0] = initial
                m.opt.enableflags |= mj.mjtEnableBit.mjENBL_ENERGY
                mj.mj_forward(m, d)
                target = np.array([x, 0, 0.0335])
                d.joint("free0").qpos[:3] = beam.xmat.reshape(3, 3) @ target + beam.xpos
                d.joint("free0").qpos[3:] = beam.xquat
                mj.mj_forward(m, d)
                energy = d.energy.sum()
                peak = drift = 0.0
                for _ in range(2500):
                    mj.mj_step(m, d)
                    peak = max(peak, abs(degrees(pivot.qpos[0])))
                    local = beam.xmat.reshape(3, 3).T @ (cube.xpos - beam.xpos)
                    drift = max(drift, np.linalg.norm(local - target))
                    self.assertLess(d.energy.sum(), energy + 1e-5)
                # With no imposed hard angle, the cap compresses during impact.
                # Check both transient separation and permanent displacement.
                self.assertLess(peak, 18.9)
                self.assertAlmostEqual(abs(degrees(pivot.qpos[0])), 18, delta=0.05)
                self.assertLess(drift, 0.002)
                self.assertLess(np.linalg.norm(local - target), 0.00075)
                self.assertLess(d.energy[1], 1e-6)
                self.assertAlmostEqual(d.joint("reference_slide").qpos[0], slide, delta=0.0001)
                self.assertTrue(any(m.geom(f"stop_{side}").id in c.geom for c in d.contact))
                self.assertFalse(any(w.number for w in d.warning))
