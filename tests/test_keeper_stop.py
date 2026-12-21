"""Travel, release, and load controls for the optional damped keeper."""

import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from lab import keeper
from lab.catalog import build
from lab.cli import _logs

from examples.keeper import Policy
from tools.check_keeper import measure
from tools.check_keeper_stop import replay


class KeeperStopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        trials = Path(__file__).resolve().parents[1] / "docs/research/trials"
        cls.rows = _logs(trials / "keeper-astra-001")

    def test_only_the_stop_response_and_return_damping_change(self):
        for seed, level in ((143, 1), (150, 1), (144, 2), (149, 3)):
            self.assertFalse(keeper.covered(seed, level))
        for seed in range(144, 150):
            self.assertTrue(keeper.covered(seed, 1))
            old = keeper.build(seed - 16, 1)
            new = build("spring-latch", seed, 1)
            self.assertEqual(new.prompt, old.prompt)
            self.assertEqual(new.reference_skills, old.reference_skills)
            self.assertEqual(new.skills, old.skills)
            self.assertEqual(new.budget, old.budget)
            root = ET.fromstring(f"<world>{new.world}</world>")
            joint = root.find(".//joint[@name='spring_A']")
            self.assertEqual(joint.get("damping"), "11")
            self.assertEqual(joint.attrib.pop("solreflimit"), ".004 1")
            self.assertEqual(joint.attrib.pop("solimplimit"), ".99 .999 .0004")
            joint.set("damping", "5")
            self.assertEqual(
                "".join(ET.tostring(child, encoding="unicode") for child in root), old.world
            )

    def test_overpress_compresses_the_stop_without_a_false_success(self):
        row = self.rows["spring-latch-0128"]
        peaks = []
        for dt in (0.002, 0.001):
            result = replay(row, 144, dt)
            self.assertEqual(result["executed"], 7)
            self.assertEqual(result["outcome"], "plan_ended")
            self.assertGreater(result["max_depression_mm"], 27)
            self.assertLess(result["max_depression_mm"], 27.1)
            self.assertLess(result["max_rise_mm"], 1)
            self.assertGreater(result["peak_10ms_mean_n"], 35)
            peaks.append(result["peak_n"])
        self.assertLess(abs(peaks[0] - peaks[1]), 1)
        self.assertGreater(replay(row, 144, 0.001, stop_only=True)["max_rise_mm"], 1)

    def test_fixture_collision_still_trips_overload(self):
        result = replay(self.rows["spring-latch-0129"], 145, 0.002)
        self.assertEqual(result["outcome"], "overload")
        self.assertGreater(result["peak"]["surface_n"]["fixture/steel"], 120)

    def test_live_pad_feedback_can_still_seat_the_deepest_channel(self):
        self.assertTrue(measure((145, 0.002, Policy, 0.0))["success"])
