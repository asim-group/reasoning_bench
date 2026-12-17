"""Headless calibration of the balance with no arm, grasp or loading brake."""

import unittest
from math import atan2, degrees, radians, sin
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from balance.layout import Layout
from balance.predict import YOKE_INERTIA, YOKE_MOMENT
from balance.scene import bumper_torque, xml


class BalancePhysicsTests(unittest.TestCase):
    def test_fixed_rig_and_unmarked_weights(self):
        layout = Layout(1, (0.1, 0.2, 0.3))
        m = mj.MjModel.from_xml_string(xml(layout))
        np.testing.assert_allclose(m.opt.gravity, [0, 0, -9.81])
        self.assertEqual(m.geom("base").bodyid[0], 0)
        np.testing.assert_allclose(2 * m.geom("base").size, [0.36, 0.18, 0.02])
        np.testing.assert_allclose(m.body("beam").pos, [0, 0.10, 0.18])
        np.testing.assert_allclose(m.joint("pivot").axis, [0, 1, 0])
        np.testing.assert_allclose(np.degrees(m.joint("pivot").range), [-18, 18])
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
        mj.mj_step(m, d, nstep=2000)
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

    def test_extreme_loads_reach_the_pads_without_slipping(self):
        for side, mass, x, slide, trim in (
            ("left", 0.05, 0.05, 0.0, -0.08),
            ("right", 0.40, 0.25, 0.09, 0.08),
        ):
            with self.subTest(side=side):
                layout = Layout(
                    4, (mass, 0.12, 0.17), counterweight=0.39, damping=0.052, trim_x=trim
                )
                m = mj.MjModel.from_xml_string(xml(layout))
                d = mj.MjData(m)
                d.actuator("reference_motor").ctrl[0] = slide
                d.joint("reference_slide").qpos[0] = slide
                d.joint("free0").qpos[:3] = x, 0.10, 0.2135
                pivot, beam, cube = d.joint("pivot"), d.body("beam"), d.body("cube0")
                axis = m.joint("pivot").dofadr[0]
                peak = drift = 0.0
                for _ in range(750):
                    d.qfrc_applied[axis] = bumper_torque(pivot.qpos[0], pivot.qvel[0])
                    mj.mj_step(m, d)
                    peak = max(peak, abs(degrees(pivot.qpos[0])))
                    local = beam.xmat.reshape(3, 3).T @ (cube.xpos - beam.xpos)
                    drift = max(drift, np.linalg.norm(local - [x, 0, 0.0335]))
                self.assertLess(peak, 18.1)
                self.assertLess(drift, 0.0005)
                self.assertAlmostEqual(d.joint("reference_slide").qpos[0], slide, delta=0.0001)
                self.assertTrue(any(m.geom(f"stop_{side}").id in c.geom for c in d.contact))
                self.assertFalse(any(w.number for w in d.warning))
