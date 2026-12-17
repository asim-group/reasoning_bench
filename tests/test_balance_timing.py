"""Verify the beam responds to load transfer while the Panda is still withdrawing."""

import unittest
from contextlib import closing

import mujoco as mj
import numpy as np
from balance.control import PARK, BalanceTrial
from balance.layout import Layout, pair

from reasoning_bench.presets import PRESETS


class BalanceTimingTests(unittest.TestCase):
    def test_panda_places_three_weights_at_the_same_mark(self):
        # Compare the same 120 mm placement shown in the contact video.
        for grams, angle, reactions in (
            (100, -18, (0.21, 0)),
            (200, 0, (0, 0)),
            (300, 18, (0, 0.32)),
        ):
            layout = Layout(2, (grams / 1000, 0.120, 0.170))
            with (
                self.subTest(grams=grams),
                closing(BalanceTrial(layout, arm=PRESETS["panda"])) as trial,
            ):
                trial.step("place 0 120")
                if grams == 100:
                    self.assertLess(max(trial.trace), -17.9)
                else:
                    self.assertGreater(trial.trace[2], -17)  # 120 ms after contact
                while trial.ticks - trial.contact_tick < 2760:  # last frame at 5.52 s
                    trial._tick()
                self.assertAlmostEqual(trial.angle, angle, delta=0.2)
                np.testing.assert_allclose(trial.stop_forces(), reactions, atol=0.03)

    def test_loss_after_a_short_probe_ends_before_retrieval(self):
        layout = pair(0, level=4)[0]
        with closing(BalanceTrial(layout, arm=PRESETS["panda"])) as trial:
            trial.step("probe 2 110")
            self.assertFalse(trial.done)
            # Simulate a disturbance after the observation window.
            trial.data.joint("free2").qvel[1] = -1.5
            trial.step("place 2 80")
            self.assertEqual(trial.reason, "dropped")

    def test_weight_clears_the_open_fingers(self):
        layout = Layout(2, (0.055, 0.2, 0.3))
        for mm in (80, 250):
            with (
                self.subTest(mm=mm),
                closing(BalanceTrial(layout, arm=PRESETS["panda"])) as trial,
            ):
                tick = trial._tick

                def capture(tick=tick, trial=trial):
                    tick()
                    if trial.contact_tick is not None:
                        self.assertEqual(trial.pad_forces(), (0, 0))

                trial._tick = capture
                trial.step(f"probe 0 {mm}")
                self.assertFalse(trial.done)
                self.assertLess(trial.angle, -12)

    def test_pivot_is_passive_before_during_and_between_loads(self):
        layout = Layout(1, (0.1, 0.3, 0.2))
        with closing(BalanceTrial(layout, arm=PRESETS["panda"])) as trial:
            tick = trial._tick
            peaks = np.zeros(3)

            def capture():
                tick()
                d = trial.data
                np.maximum(
                    peaks,
                    (
                        abs(d.qfrc_applied[trial.axis]),
                        abs(d.qfrc_actuator[trial.axis]),
                        np.max(np.abs(d.xfrc_applied)),
                    ),
                    out=peaks,
                )

            trial._tick = capture
            # Disturb the initial pose once and let the reference pull it down.
            trial.pivot.qpos[0] = 0.0
            for _ in range(400):
                trial._tick()
            self.assertAlmostEqual(trial.angle, -18, delta=0.1)
            unloaded, right = trial.stop_forces()
            self.assertGreater(unloaded, 0.5)
            self.assertEqual(right, 0)
            trial.step("probe 0 80")
            # With too little opposing moment the pad still carries a load.
            loaded, right = trial.stop_forces()
            self.assertGreater(loaded, 0)
            self.assertLess(loaded, unloaded)
            self.assertAlmostEqual(trial.angle, -18, delta=0.1)
            trial.step("place 1 80")
            self.assertEqual(trial.reason, "success")
            self.assertEqual(trial.stop_forces(), (0, 0))
            np.testing.assert_array_equal(peaks, np.zeros(3))

    def test_load_moves_the_beam_and_starts_needle_sampling(self):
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
        angles, distance_from_park = [], []

        def capture():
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
            distance_from_park.append(np.linalg.norm(trial.hand.tip(trial.data) - PARK))

        trial._tick = capture
        trial.step(f"{operation} 2 160")
        self.assertGreater(len(angles), window, "Missing motion after the weight loaded the mat")
        self.assertAlmostEqual(angles[0], -18, delta=0.1)
        self.assertGreater(angles[swing] - angles[0], 1.0, "No visible swing after 120 ms")
        self.assertGreater(distance_from_park[swing], 0.05)
        if operation == "probe":
            expected = [round(angle, 2) for angle in angles[stride : window + 1 : stride]]
            self.assertEqual(len(expected), 8)
            self.assertEqual(trial.readings()["needle_deg"], expected)
