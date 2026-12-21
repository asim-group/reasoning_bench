"""Both view times must use the requested physical lighting rig."""

import unittest
from unittest.mock import patch

from lab.experiment import run

from examples.pendulum_dock import stroke


class DockWindowTests(unittest.TestCase):
    def test_rejects_another_rig_before_opening_a_camera(self):
        with self.assertRaisesRegex(ValueError, "Window lighting"):
            run("moving-catch", 0, 3, renderer="cycles-window")
        with self.assertRaisesRegex(ValueError, "fixed lens"):
            run("pendulum-dock", 0, 3, renderer="cycles-lens")

    @patch("lab.cameras.cycles")
    @patch("lab.agents.ask")
    def test_all_agent_exposures_follow_the_recorded_renderer(self, ask, render):
        exposures = []

        def capture(t, views, *, window=False, lens=False, machined=False):
            exposures.append((t.ticks, tuple(views), window, lens, machined))
            return [f"{t.ticks} {v}".encode() for v in views]

        render.side_effect = capture
        for slug in ("reversing-rail", "pendulum-dock"):
            modes = ["cycles", "cycles-window"]
            if slug == "reversing-rail":
                modes.extend(["cycles-lens", "cycles-machined"])
            for mode in modes:
                exposures.clear()
                ask.side_effect = [
                    ({"skills": [], "joints": [stroke(0, 560, 60, True)]}, "test"),
                    ({"skills": [], "joints": []}, "test"),
                ]
                row = run(
                    slug,
                    0,
                    3,
                    model="test",
                    interface="servo",
                    rgb=True,
                    camera_only=True,
                    motion_pair=True,
                    renderer=mode,
                )
                self.assertEqual(row["renderer"], mode)
                self.assertEqual(len(exposures), 3)
                self.assertEqual([r[2] for r in exposures], [mode != "cycles"] * 3)
                self.assertEqual(
                    [r[3] for r in exposures], [mode in ("cycles-lens", "cycles-machined")] * 3
                )
                self.assertEqual([r[4] for r in exposures], [mode == "cycles-machined"] * 3)
                self.assertEqual(exposures[-1][1], ("side",))
                self.assertEqual((exposures[1][0] - exposures[2][0]) * row["integration_ms"], 40)
                self.assertEqual([len(c["image_sha256"]) for c in row["calls"]], [2, 3])
