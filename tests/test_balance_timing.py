"""Verify the beam responds to load transfer while the Panda is still withdrawing."""

import unittest
from contextlib import closing

import mujoco as mj
import numpy as np
from balance.control import PARK, BalanceTrial
from balance.layout import Layout, pair

from reasoning_bench.presets import PRESETS


class BalanceTimingTests(unittest.TestCase):
    def test_rising_weight_clears_the_open_fingers(self):
        layout = Layout(2, (0.055, 0.2, 0.3))
        for mm in (80, 250):
            with (
                self.subTest(mm=mm),
                closing(BalanceTrial(layout, arm=PRESETS["panda"])) as trial,
            ):
                tick = trial._tick

                def capture(tick=tick, trial=trial):
                    tick()
                    if trial.brake is None:
                        self.assertEqual(trial.pad_forces(), (0, 0))

                trial._tick = capture
                trial.step(f"probe 0 {mm}")
                self.assertFalse(trial.done)
                self.assertLess(trial.angle, -12)

    def test_load_releases_beam_and_starts_needle_sampling(self):
        # A 281 g weight at 160 mm produces a clear rightward swing on both actions.
        layout = pair(0, level=4)[0]
        for operation in ("probe", "place"):
            with (
                self.subTest(operation=operation),
                closing(BalanceTrial(layout, arm=PRESETS["panda"])) as trial,
            ):
                self._check_response(trial, operation)

    def _check_response(self, trial, operation):
        tick = trial._tick
        step_ms = 1000 * trial.model.opt.timestep
        self.assertAlmostEqual(step_ms, 2)
        stride = round(40 / step_ms)
        swing = round(120 / step_ms)
        window = round(320 / step_ms)
        load_pair = {trial.mat, trial.cube_ids[2]}
        force = np.zeros(6)
        angles, free, distance_from_park = [], [], []

        def capture(tick=tick, trial=trial):
            tick()
            if not angles:
                # The first pad separation precedes impact. Start the clock only
                # when the actual weight transfers force to the mat.
                for i, contact in enumerate(trial.data.contact):
                    if set(contact.geom) == load_pair:
                        mj.mj_contactForce(trial.model, trial.data, i, force)
                        if force[0] > 0:
                            break
                else:
                    return
            angles.append(trial.angle)
            free.append(trial.brake is None)
            distance_from_park.append(np.linalg.norm(trial.hand.tip(trial.data) - PARK))

        trial._tick = capture
        trial.step(f"{operation} 2 160")
        self.assertGreater(len(angles), window, "Missing motion after the weight loaded the mat")
        self.assertIn(True, free)
        self.assertLessEqual(free.index(True), 1, "The brake delayed the response to contact")
        self.assertTrue(
            all(free[1 : window + 1]), "Brake reapplied within the 320 ms observation window"
        )
        self.assertGreater(angles[swing] - angles[0], 1.0, "No visible swing after 120 ms")
        self.assertGreater(distance_from_park[swing], 0.05)
        if operation == "probe":
            expected = [round(angle, 2) for angle in angles[stride : window + 1 : stride]]
            self.assertEqual(len(expected), 8)
            self.assertEqual(trial.readings()["needle_deg"], expected)
