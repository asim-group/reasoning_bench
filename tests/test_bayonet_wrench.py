"""Check directional limits against a second integration of the contact wrench."""

import unittest
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from lab.bayonet import build
from lab.bayonet_trace import GuideGauge
from lab.core import Trial
from lab.experiment import run

from examples.bayonet import Cartridge, PressSweep
from tools.audit_bayonet_wrench import WrenchTrace


class GuideTests(unittest.TestCase):
    def test_limit_has_the_same_mujoco_scene_as_the_unrestricted_cartridge(self):
        for seed in range(288, 352):
            protected, original = build(seed, 3), build(seed - 64, 3)
            self.assertEqual(protected.world, original.world)
            self.assertEqual(protected.pad_friction, original.pad_friction)
            self.assertTrue(protected.prompt.startswith(original.prompt))
            self.assertIn("20 ms", protected.prompt)

    def test_both_contacts_rotate_to_world_space_before_accumulation(self):
        with closing(Trial(build(288, 3))) as t:
            g = GuideGauge(t.model)
            self.assertEqual(g.window, 80)
            # Local normal along world +Y. Third contact coordinate is world X.
            frame = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
            for side in (-1, 1):
                c = SimpleNamespace(frame=frame, geom=[0, 1], pos=np.array([0.035 * side, 0.15, 0]))
                g.contact(c, int(side > 0), np.array([3, 5, 0, 0, 0.01, 0]))
            self.assertAlmostEqual(g.axial, 0)
            self.assertAlmostEqual(g.yaw, 0.21)

    def test_integrates_across_strokes_and_expires_old_samples(self):
        for dt in (0.002, 0.001):
            with closing(Trial(build(288, 3), dt=dt)) as t:
                g = GuideGauge(t.model)
                self.assertEqual(g.window, round(0.020 / t.dt))
                for _ in range(g.window // 2):
                    g.axial = -24
                    self.assertIsNone(g.step())
                for _ in range(g.window):
                    self.assertIsNone(g.step())
                self.assertEqual(g.peak_z, 12)
                self.assertEqual(g.total_z, 0)
                g.axial = -12.1 * g.window
                self.assertEqual(g.step(), "guide_axial")

    @patch("examples.bayonet.bearing", return_value=-68)
    def test_directional_events_and_independent_wrench_totals(self, _):
        for seed, policy, normal, verdict in [
            (288, PressSweep(), 9.8, "guide_axial"),
            (290, PressSweep(), 9.8, "guide_torque"),
            (288, Cartridge(), 9.8, "success"),
        ]:
            actions = []
            for i in range(20):
                pair = [normal, 6] if i != 7 else [9, 9]
                obs = {"rgb": None, "pad_history": [{"normal_n": pair, "downward_n": [-1, -1]}]}
                action = policy.act(obs)
                if action == "stop":
                    break
                actions.append(action)
            trace = WrenchTrace()
            row = run("bayonet", seed, 3, interface="servo", actions=actions, on_step=trace)
            self.assertEqual(row["reason"], verdict)
            gauge = row["lock"]["guide"]
            measured = trace.report(0.00025)["guide"]
            self.assertAlmostEqual(gauge["peak_axial_n"], measured["axial_20ms_n"], places=5)
            self.assertAlmostEqual(gauge["peak_yaw_nm"], measured["yaw_20ms_nm"], places=5)
