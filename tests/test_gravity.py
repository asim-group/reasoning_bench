"""Independent checks of the free tray, contact load and rolling acceleration."""

import unittest
from math import sin
from xml.etree import ElementTree as ET

import mujoco as mj
from marble_maze.control import LIFT, MarbleTrial, handles
from marble_maze.layout import Layout, pair
from marble_maze.scene import xml

from reasoning_bench.robots import select_robot


class GravityTests(unittest.TestCase):
    def test_two_wrists_support_tray_and_ball(self):
        _, arm = select_robot("so101", task="marble-maze")
        t = MarbleTrial(pair(0)[0], arm=arm)
        self.addCleanup(t.close)
        for _ in range(25):
            t.step(handles(LIFT if t.grasped else 0))
        self.assertTrue(t.lifted)
        self.assertFalse(t.data.eq_active[t.stand])
        self.assertTrue(min(t.wrist_loads()) > 0.7)
        self.assertAlmostEqual(sum(t.wrist_loads()), (0.180 + 0.003) * 9.81, delta=0.015)

    def test_unrestrained_tray_falls(self):
        m = mj.MjModel.from_xml_string(xml(pair(0)[0]))
        d = mj.MjData(m)
        mj.mj_step(m, d, nstep=50)
        self.assertAlmostEqual(d.qvel[2], -9.81 * 0.05, places=6)
        self.assertAlmostEqual(d.qvel[8], -9.81 * 0.05, places=6)

    def test_roll_down_incline(self):
        # Hold the real deck at a known slope and place the sphere on its centre.
        root = ET.fromstring(xml(Layout(frozenset({((i, 0), (i + 1, 0)) for i in range(5)}))))
        tray = root.find(".//body[@name='carriage']")
        tray.remove(tray.find("freejoint"))
        slope = 0.1
        tray.set("euler", f"0 {slope} 0")
        root.find(".//body[@name='ball']").set("pos", "0 -.09 .00603")
        m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        d = mj.MjData(m)
        mj.mj_step(m, d, nstep=50)
        before = d.qvel[:3].copy()
        mj.mj_step(m, d, nstep=150)
        accel = d.body("carriage").xmat.reshape(3, 3).T @ (d.qvel[:3] - before) / 0.15
        # The ideal solid sphere rolls at 5/7*g*sin(theta). The contact model
        # includes a small rolling resistance and finite solver compliance.
        self.assertAlmostEqual(accel[0], 5 / 7 * 9.81 * sin(slope), delta=0.04)
        self.assertAlmostEqual(accel[1], 0.0, delta=0.001)
