"""Verify that rank affects only spring mechanics and must be probed by contact."""

import unittest
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from blind_keys.layout import pair, xy
from blind_keys.scene import KEY_MASS, STIFFNESS, highlight, xml


class KeySceneTests(unittest.TestCase):
    def test_assignment_changes_no_visible_geometry(self):
        scenes = []
        for layout in pair(0):
            root = ET.fromstring(xml(layout))
            for i in range(6):
                joint = root.find(f".//joint[@name='key_{i}']")
                k = float(joint.attrib.pop("stiffness"))
                damping = float(joint.attrib.pop("damping"))
                self.assertEqual(k, STIFFNESS[layout.order.index(i)])
                self.assertAlmostEqual(damping, 2 * np.sqrt(KEY_MASS * k))
            scenes.append(ET.tostring(root))
        self.assertEqual(*scenes)

    def test_identical_displacement_commands_distinguish_all_springs(self):
        layout = pair(0)[0]
        m = mj.MjModel.from_xml_string(xml(layout))
        d = mj.MjData(m)
        idle = m.geom_rgba.copy()
        force = np.zeros(6)
        readings = []
        self.assertEqual((m.nq, m.nv, m.nu), (9, 9, 3))

        def move(target):
            d.ctrl[:] = target
            mj.mj_step(m, d, nstep=300)
            mj.mj_forward(m, d)
            highlight(m, d)

        move([0, 0, 0.01])
        for i in range(6):
            with self.subTest(key=i):
                hover = [*xy(i), 0.01]
                move(hover)
                self.assertEqual(d.ncon, 0)
                move([*xy(i), -0.005])
                self.assertEqual(d.ncon, 1)
                self.assertEqual({m.geom(g).name for g in d.contact.geom[0]}, {"tip", f"key_{i}"})
                changes = np.flatnonzero(np.any(m.geom_rgba != idle, axis=1))
                self.assertEqual({m.geom(g).name for g in changes}, {f"ring_{i}", f"lamp_{i}"})
                mj.mj_contactForce(m, d, 0, force)
                self.assertGreater(force[0], 0)
                self.assertAlmostEqual(force[0], -m.jnt_stiffness[i] * d.qpos[i], places=4)
                readings.append(float(force[0]))
                move(hover)
                np.testing.assert_array_equal(m.geom_rgba, idle)
                np.testing.assert_allclose(d.qpos[:6], 0, atol=1e-8)
        self.assertEqual(tuple(np.argsort(readings)), layout.order)


if __name__ == "__main__":
    unittest.main()
