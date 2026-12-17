"""Exercise portable tool calls on the real benchmark observations and MuJoCo arms."""

import json
import math
import unittest

import numpy as np
from marble_maze.control import LIFT, handles

from reasoning_bench.protocol import (
    BALANCE,
    FOUR_MARBLES,
    MARBLE,
    TASK,
    TASKS,
    apply,
    make_trial,
    observation,
    task_cases,
)
from reasoning_bench.robot_tools import commands, describe, instructions, tools_for
from reasoning_bench.robots import robot_config, select_robot


def names(obs):
    return [t["name"] for t in tools_for(obs)]


class RobotToolsTests(unittest.TestCase):
    def begin(self, task, robot_name=None):
        spec = TASKS[task]
        track = spec.default_track
        robot, arm = select_robot(robot_name, task=task)
        arm = robot_config(robot, arm, task=task)["arm"]
        layout = task_cases(task, "smoke", None)[0].layout
        trial = make_trial(track, layout, task=task, robot=robot, arm=arm)
        self.addCleanup(trial.close)
        return trial, observation(trial, track, spec.prompt, 0, None, rgb=False, task=task)

    def send(self, trial, obs, name, **args):
        task, track = obs["task"], obs["track"]
        actions = commands(obs, name, args)
        for action in actions:
            _, moved = apply(trial, track, action, task=task)
        step = obs["step"] + len(actions)
        return observation(trial, track, obs["prompt"], step, moved, rgb=False, task=task)

    def test_linked_moves_and_blockage_return_feedback(self):
        trial, obs = self.begin(TASK)
        self.assertEqual(names(obs), ["move", "stop"])
        self.assertIsNone(describe(obs)["moved"])
        for direction, state, moved in (
            ("both_right", [0, 2, 2], False),
            ("left_up", [0, 3, 2], True),
            ("right_down", [0, 3, 1], True),
        ):
            obs = self.send(trial, obs, "move", direction=direction)
            self.assertEqual(describe(obs)["state"], state)
            self.assertIs(describe(obs)["moved"], moved)
        self.assertEqual(obs["remaining"], 45)
        for bad in ("U", "forward", "left_up;right_up"):
            with self.assertRaises(ValueError):
                commands(obs, "move", {"direction": bad})
        with self.assertRaises(ValueError):
            tools_for(dict(obs, track="continuous"))

    def test_balance_has_real_measurements_and_single_commit(self):
        trial, obs = self.begin(BALANCE)
        self.assertEqual(names(obs), ["probe", "place", "stop"])
        obs = self.send(trial, obs, "probe", cube=0, distance_mm=80)
        state = describe(obs)
        self.assertEqual(state["probes_left"], 2)
        self.assertEqual(len(state["needle_deg"]), obs["probe_window_ms"] // 40)
        self.assertGreater(abs(state["needle_deg"][-1]), 1)
        camera = dict(obs)
        camera.pop("needle_deg")
        self.assertNotIn("needle_deg", describe(camera))
        self.assertNotIn("needle_deg", instructions(camera))
        self.send(trial, obs, "place", cube=1, distance_mm=80)
        self.assertEqual(trial.reason, "success")

    def test_balance_uses_current_distance_domain_and_probe_budget(self):
        obs = {
            "task": BALANCE,
            "track": "discrete",
            "remaining": 3,
            "level": 1,
            "distances_mm": [80, 160, 240],
            "probes_left": 2,
        }
        args = {"cube": 2, "distance_mm": 160}
        for change in ({"cube": True}, {"cube": 3}, {"distance_mm": 90}, {"distance_mm": 80.0}):
            with self.assertRaises(ValueError):
                commands(obs, "probe", {**args, **change})
        obs.update(level=4, distances_mm=[50, 250], probes_left=0)
        self.assertEqual(names(obs), ["place", "stop"])
        with self.assertRaises(ValueError):
            commands(obs, "probe", args)
        for mm in (50, 93, 250):
            self.assertEqual(commands(obs, "place", dict(args, distance_mm=mm)), [f"place 2 {mm}"])
        for mm in (49, 251):
            with self.assertRaises(ValueError):
                commands(obs, "place", dict(args, distance_mm=mm))

    def test_one_pickup_then_one_timed_tilt_on_each_tray(self):
        for task in (MARBLE, FOUR_MARBLES):
            with self.subTest(task=task):
                trial, obs = self.begin(task)
                self.assertEqual(names(obs), ["pick_up", "stop"])
                obs = self.send(trial, obs, "pick_up")
                self.assertEqual(names(obs), ["tilt", "stop"])
                self.assertEqual(obs["grips"], [True, True])
                self.assertGreater(obs["proprio"][2], 0.06)
                self.assertEqual(obs["step"], 26)
                self.assertAlmostEqual(trial.data.time, 1.3)
                with self.assertRaises(ValueError):
                    commands(obs, "pick_up", {})
                before = trial.local.copy()
                obs = self.send(trial, obs, "tilt", roll_deg=0, pitch_deg=1, ticks=5)
                self.assertEqual(obs["step"], 31)
                self.assertAlmostEqual(trial.data.time, 1.55)
                self.assertTrue(np.all(trial.local[..., 0] - before[..., 0] > 0.002))
                self.assertAlmostEqual(math.degrees(obs["proprio"][4]), 1, delta=0.1)
                self.assertIn("marble" if task == MARBLE else "marbles", describe(obs))
                self.assertGreater(min(describe(obs)["wrist_load_n"]), 0)

    def test_slower_yam_closes_both_latches_before_lifting(self):
        trial, obs = self.begin(MARBLE, "yam")
        obs = self.send(trial, obs, "pick_up")
        self.assertTrue(obs["grasped"])
        self.assertGreater(obs["proprio"][2], 0.06)

    def test_tilt_validates_every_field_and_does_not_add_steering(self):
        obs = {"task": FOUR_MARBLES, "track": "continuous", "remaining": 10, "grasped": True}
        tilt = {"roll_deg": -8, "pitch_deg": 8, "ticks": 10}
        expected = handles(LIFT, math.radians(-8), math.radians(8))
        self.assertEqual(commands(obs, "tilt", tilt), [expected] * 10)
        self.assertEqual(
            commands(obs, "tilt", {"roll_deg": 0, "pitch_deg": 0, "ticks": 1}), [handles(LIFT)]
        )
        for args in (
            None,
            [],
            {},
            dict(tilt, extra=0),
            *(dict(tilt, ticks=v) for v in (0, 11, 1.0, False)),
            *(dict(tilt, roll_deg=v) for v in (-8.01, 9, math.nan, math.inf, True, "1")),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                commands(obs, "tilt", args)
        for changes in ({"remaining": 9}, {"grasped": False}):
            with self.assertRaises(ValueError):
                commands({**obs, **changes}, "tilt", tilt)
        self.assertEqual(names(dict(obs, remaining=0)), ["stop"])
        self.assertEqual(commands(obs, "stop", {}), ["stop"])
        with self.assertRaises(ValueError):
            commands(obs, "stop", {"why": "done"})

    def test_tools_and_measured_state_exclude_raw_images_and_hidden_data(self):
        for task in TASKS:
            _, obs = self.begin(task)
            obs.update(layout="secret", seed="secret", rgb="secret", masses="secret")
            obs["robot"]["metadata"] = "secret"
            state = describe(obs)
            self.assertIn("qvel", state["robot"])
            self.assertIn("proprio", state)
            wire = json.dumps([state, tools_for(obs), instructions(obs)], allow_nan=False)
            self.assertNotIn("secret", wire)
            for tool in tools_for(obs):
                schema = tool["parameters"]
                self.assertFalse(schema["additionalProperties"])
                self.assertCountEqual(schema["properties"], schema["required"])
            with self.assertRaises(ValueError):
                commands(obs, "invalid_tool", {})
