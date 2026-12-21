"""Check the passive gate, mirrored stop and deferred visual decision."""

import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from marble_maze.layout import pair, solve
from marble_maze.scene import xml
from marble_maze.turnstile import add_gate

from examples.turnstile_marble import EarlyRetreat, Policy, vane_angle


def fixed_deck(seed, direction, grooves=False):
    """Isolate ball and vane contact from arm motion."""
    layout = pair(seed, maze="runoff")[0]
    approach = solve(layout)[-2]
    root = ET.fromstring(xml(layout))
    add_gate(root, direction, approach=approach, grooves=grooves)
    tray = root.find(".//body[@name='carriage']")
    tray.remove(tray.find("freejoint"))
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    forward = np.array([5, 5]) - approach
    right = np.array([forward[1], -forward[0]])
    pivot = model.body("turnstile").pos[:2]
    return model, forward, right, pivot


def rolling_test(seed, direction):
    """Use a fixed, level deck to isolate momentum transfer from a rolling ball."""
    model, forward, right, pivot = fixed_deck(seed, direction)
    data = mj.MjData(model)
    ball = data.joint("marble")
    ball.qpos[:2] = pivot - 0.010 * forward + 0.009 * right
    # Pure rolling, at 50 mm/s, with no external force on either moving part.
    ball.qvel[:2] = 0.05 * forward
    ball.qvel[3:5] = -(0.05 / 0.006) * right
    angle, travel = [], []
    for _ in range(round(0.6 / model.opt.timestep)):
        mj.mj_step(model, data)
        angle.append(data.joint("check").qpos[0])
        travel.append((ball.qpos[:2] - pivot) @ forward)
    return max(angle), max(travel)


class TurnstileTests(unittest.TestCase):
    def test_retreat_requires_consecutive_visible_motion(self):
        actor = EarlyRetreat()
        actor.reset()
        actor.path = [(5, 4), (5, 5)]
        actor.age = 14
        # A dropped image breaks the first pair. The two later clear
        # readings end the push and preserve evidence for lane choice.
        with patch("examples.turnstile_marble.vane_angle", side_effect=lambda image, east: image):
            for angle in (0.25, None, 0.26):
                np.testing.assert_allclose(actor.waypoint(angle, None), [0.095, 0.0685])
            np.testing.assert_allclose(actor.waypoint(0.28, None), [0.090, 0.054])
        self.assertEqual(actor.age, 38)
        self.assertEqual(actor.choose_side(), 1)
        actor.reset()
        self.assertEqual(actor.open_frames, 0)
        self.assertEqual(actor.signal, [])

    def test_only_range_differs_between_stops(self):
        def setup(direction):
            root = ET.fromstring(xml(pair(0, maze="runoff")[0]))
            add_gate(root, direction)
            stop = root.find(".//joint[@name='check']").attrib.pop("range")
            return stop, ET.tostring(root)

        left, positive = setup(1)
        right, negative = setup(-1)
        self.assertNotEqual(left, right)
        self.assertEqual(positive, negative)
        for invalid in (False, True, 0, 2):
            with self.assertRaises(ValueError):
                setup(invalid)

    def test_passage_requires_physical_opening(self):
        for seed in (0, 3):
            with self.subTest(seed=seed):
                angle, travel = rolling_test(seed, 1)
                self.assertGreater(angle, 0.9)
                self.assertGreater(travel, 0.006)
                angle, travel = rolling_test(seed, -1)
                self.assertLess(angle, 0.04)
                self.assertLess(travel, -0.006)

    def test_grooves_hold_a_stopped_ball_during_reversal(self):
        for seed in (0, 3):
            for direction, grooves in ((1, True), (-1, True), (-1, False)):
                model, forward, right, pivot = fixed_deck(seed, direction, grooves)
                for dt in (0.001, 0.0005):
                    with self.subTest(seed=seed, stop=direction, grooves=grooves, dt=dt):
                        model.opt.timestep = dt
                        data = mj.MjData(model)
                        ball = data.joint("marble")
                        ball.qpos[:2] = pivot - 0.012 * forward + 0.0093 * right
                        ball.qvel[:2] = 0.055 * forward
                        ball.qvel[3:5] = -(0.055 / 0.006) * right
                        # Resolve gravity in the deck frame. Start downhill
                        # and reverse by approximately 25 mrad for 550 ms.
                        model.opt.gravity[:2] = 0.05 * forward
                        mj.mj_step(model, data, nstep=round(0.8 / dt))
                        before = (ball.qpos[:2] - pivot) @ forward
                        model.opt.gravity[:2] = -0.245 * forward
                        mj.mj_step(model, data, nstep=round(0.55 / dt))
                        after = (ball.qpos[:2] - pivot) @ forward
                        if direction == 1:
                            self.assertGreater(before, 0.008)
                        elif grooves:
                            self.assertAlmostEqual(before, -0.007, delta=0.00002)
                            self.assertAlmostEqual(after, -0.007, delta=0.00002)
                            self.assertAlmostEqual(ball.qpos[2], 0.00585, delta=0.00002)
                        else:
                            self.assertLess(after, -0.015)

    def test_observed_probe_controls_later_lane_choice(self):
        y, x = np.indices((96, 96))
        for east in (True, False):
            for swings in (True, False):
                actor = Policy()
                actor.path = [(4, 5) if east else (5, 4), (5, 5)]
                rgb = np.zeros((96, 96, 3), dtype=np.uint8)
                slope = 0.5 if swings else 0
                rgb[(abs(y - 48 + slope * (x - 48)) <= 2) & (abs(x - 48) < 20)] = [97, 32, 132]
                if east:
                    rgb = np.rot90(rgb)
                self.assertAlmostEqual(vane_angle(rgb, east), np.arctan(slope), delta=0.02)
                actor.age = 20
                actor.waypoint(rgb, np.zeros(2))
                self.assertIsNone(actor.side)
                # Same image during the decision, after returning to center.
                actor.age = 65
                actor.waypoint(np.zeros_like(rgb), np.zeros(2))
                self.assertEqual(actor.side, 1 if swings else -1)
                actor.reset()
                self.assertIsNone(actor.side)
                self.assertFalse(actor.signal)

    def test_missing_probe_does_not_guess_a_side(self):
        actor = Policy()
        actor.path = [(5, 4), (5, 5)]
        actor.age = 65
        self.assertIsNone(actor.waypoint(np.zeros((96, 96, 3), dtype=np.uint8), np.zeros(2)))

    def test_timed_control_does_not_consult_gate_or_progress(self):
        from examples.turnstile_marble import TimedPolicy

        actor = TimedPolicy()
        actor.path = [(5, 4), (5, 5)]
        for age, expected in ((19, (0.0994, 0.088)), (94, (0.090, 0.054)), (145, (0.0806, 0.088))):
            actor.age = age
            np.testing.assert_allclose(actor.waypoint(None, None), expected)
        self.assertIsNone(actor.side)
        self.assertFalse(actor.signal)
