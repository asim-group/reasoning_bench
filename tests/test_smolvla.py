"""Exercise the SmolVLA adapters on both simulated mazes without model downloads."""

import io
import json
import unittest
from collections import deque
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
from linked_mazes.control import MAX_RATE
from linked_mazes.layout import pair
from marble_maze.control import MarbleTrial
from marble_maze.layout import cases

from examples.smolvla.untimed import watch
from examples.smolvla.worker import BridgeProjector, Projector, Worker, tilt_only
from reasoning_bench.protocol import PROMPT, make_trial, observation
from reasoning_bench.robots import select_robot


class BridgeProjectorTests(unittest.TestCase):
    mean = np.array([3, 80, 90, 45, 10, 30], dtype=np.float32)
    std = np.array([10, 20, 15, 5, 25, 12], dtype=np.float32)

    def trial(self, name):
        robot, arm = select_robot(name, task="linked-mazes")
        trial = make_trial("continuous", pair(0)[0], robot=robot, arm=arm)
        self.addCleanup(trial.close)
        return trial

    def observe(self, trial):
        return observation(trial, "continuous", PROMPT, trial.steps, None, rgb=False)

    def test_neutral_prediction_holds_the_measured_pose_regardless_of_grip(self):
        for name in ("wx250s", "so101"):
            with self.subTest(robot=name):
                obs = self.observe(self.trial(name))
                fk = BridgeProjector(obs)
                state = fk.state(obs, self.mean, self.std)
                np.testing.assert_allclose(state, [[0, 0, 0, 0, 0, -2.5]])
                for grip in (-2.5, 4):
                    target = fk.target(np.array([0, 0, 0, 0, 0, grip]), self.std)
                    np.testing.assert_allclose(target, obs["proprio"][:3], atol=1e-8)
                    np.testing.assert_allclose(fk.command(target, obs), 0, atol=1e-7)

    def test_joint_mapping_round_trips_through_the_simulated_adapter(self):
        for name, degrees in (
            ("wx250s", [-0.5, -0.3, 0.4, 0, 0.2, -0.1]),
            ("so101", [0.5, -0.3, 0.4, 0.2, 0.1]),
        ):
            with self.subTest(robot=name):
                trial = self.trial(name)
                obs = self.observe(trial)
                fk = BridgeProjector(obs)
                # Compare the worker's standalone URDF calculation with the mounted tool.
                data = trial.data
                tool = data.body("adapter")
                start = tool.xpos.copy()
                rotation = tool.xmat.reshape(3, 3).copy()
                data.qpos[-len(degrees) :] += np.deg2rad(degrees)
                mj.mj_kinematics(trial.model, data)
                state = fk.state(self.observe(trial), self.mean, self.std)
                np.testing.assert_allclose(state[0] * self.std, [0.5, -0.3, 0.4, 0.2, 0.1, -30])
                relative = tool.xmat.reshape(3, 3) @ rotation.T
                delta = [*(tool.xpos - start)[:2], np.arctan2(relative[1, 0], relative[0, 0])]
                target = fk.target(state[0], self.std)
                np.testing.assert_allclose(target, np.add(obs["proprio"][:3], delta), atol=1e-6)
                self.assertLess(target[1], 0)
                self.assertLess(target[2], 0)

    def test_wrapped_and_bounded_rates_track_the_measured_bridge(self):
        for name in ("wx250s", "so101"):
            with self.subTest(robot=name):
                trial = self.trial(name)
                obs = self.observe(trial)
                fk = BridgeProjector(obs)
                start = np.array(obs["proprio"][:3])
                far = start + [1, -1, 2 * np.pi - 0.5]
                self.assertEqual(fk.command(far, obs), [1, -1, -1])
                target = start + [0.002, 0, 0.003]
                action = fk.command(target, obs)
                np.testing.assert_allclose(action, (target - start) / (0.5 * np.array(MAX_RATE)))
                trial.step(action)
                updated = fk.command(target, self.observe(trial))
                self.assertGreater(updated[0], 0)
                self.assertLess(updated[0], action[0])

    def test_discrete_move_uses_requested_pin_displacement(self):
        obs = dict(self.observe(self.trial("wx250s")), track="discrete")
        fk = BridgeProjector(obs)
        start = np.array(obs["proprio"][:3])
        for move, delta in (
            (">", [0.016, 0, 0]),
            ("<", [-0.016, 0, 0]),
            ("U", [0, 0.008, -0.067]),
            ("D", [0, -0.008, 0.067]),
            ("u", [0, 0.008, 0.067]),
            ("d", [0, -0.008, -0.067]),
        ):
            target = start + delta
            self.assertEqual(fk.move([target, start - delta, target], obs), move)
        self.assertEqual(fk.move([start], obs), "stop")
        with self.assertRaisesRegex(ValueError, "continuous"):
            BridgeProjector(obs, limit_lead=True)

    def test_limit_lead_prevents_accumulating_requests_against_a_wall(self):
        trial = self.trial("wx250s")
        obs = self.observe(trial)
        fk = BridgeProjector(obs, limit_lead=True)
        for _ in range(35):
            target = [0.05, -0.015, 0.4]
            preview = fk.command(target, obs, preview=True)
            action = fk.command(target, obs)
            self.assertEqual(action, preview)
            self.assertTrue(np.all(np.abs(action) <= 1))
            trial.step(action)
            np.testing.assert_allclose(fk.requested, trial._rig.target, atol=1e-8)
            lead = np.abs(fk.requested - obs["proprio"][:3])
            self.assertTrue(np.all(lead <= np.array([0.00055, 0.00055, 0.003]) + 1e-8))
            obs = self.observe(trial)
        self.assertGreater(trial.contact_steps, 0)
        self.assertLess(trial.peak, 20)
        self.assertFalse(trial.done)

    def test_rejects_invalid_track_and_incompatible_joint_orders(self):
        obs = self.observe(self.trial("wx250s"))
        with self.assertRaises(ValueError):
            BridgeProjector(dict(obs, track="unknown"))
        with self.assertRaises(ValueError):
            BridgeProjector(dict(obs, task="marble-maze"))
        with self.assertRaises(ValueError):
            BridgeProjector(self.observe(self.trial("yam")))
        obs["robot"]["joint_names"].reverse()
        with self.assertRaises(ValueError):
            BridgeProjector(obs)

    def test_worker_tracks_queued_poses_and_rejects_tilt_only(self):
        trial = self.trial("wx250s")
        obs = self.observe(trial)
        worker = Worker.__new__(Worker)
        worker.limit_lead = False
        worker.assisted = True
        with self.assertRaisesRegex(ValueError, "--tilt-only"):
            worker.act(obs)
        worker.assisted = False
        target = np.add(obs["proprio"][:3], [0.002, 0, 0])
        worker.queue = deque([target, target])
        action = worker.act(obs)
        np.testing.assert_allclose(action, [0.05, 0, 0])
        trial.step(action)
        updated = self.observe(trial)
        np.testing.assert_allclose(worker.act(updated), worker.fk.command(target, updated))
        self.assertFalse(worker.queue)


class SmolVLATests(unittest.TestCase):
    def setUp(self):
        _, arm = select_robot("so101", task="marble-maze", passive_pitch=True)
        trial = self.trial = MarbleTrial(cases("smoke")[0].layout, arm=arm)
        self.addCleanup(trial.close)
        self.obs = {
            "task": "marble-maze",
            "step": 0,
            "robot": trial.drive.joint_state(trial.data),
            "proprio": trial.proprio(),
            "grasped": False,
        }

    def test_projector_matches_simulated_wrist_heights(self):
        fk = Projector()
        fk.calibrate(self.obs)
        for _ in range(10):
            trial = self.trial
            q = np.reshape(trial.drive.joint_state(trial.data)["qpos"], (2, 5))
            action = fk.commands(q, np.array([0, 100]))
            self.assertEqual(action[:2], [1, -1])
            heights = (np.array(action[2:4]) + 1) * 0.045
            np.testing.assert_allclose(heights, np.clip(trial.proprio()[:2], 0, 0.09), atol=1e-6)
            trial.step([1, 1, -1, -1, 0])
        self.assertTrue(trial.grasped)

    def test_rejects_wrong_joint_order(self):
        self.obs["robot"]["joint_names"].reverse()
        with self.assertRaisesRegex(ValueError, "so101"):
            Projector().calibrate(self.obs)

    def test_untimed_viewer_stop_preserves_last_action_without_a_score(self):
        trial = self.trial
        trial.robot = "urdf"
        trial.step_limit = None
        trial.steps = 600
        viewer, agent = Mock(), Mock()
        agent.act.return_value = [1, 1, -1, -1, 0]
        log = io.StringIO()

        def close_window(_):
            viewer.window = None

        trial.on_frame = close_window
        with patch.object(trial, "image", return_value=np.zeros((1, 1, 3), dtype=np.uint8)):
            watch(trial, viewer, agent, log)
        agent.act.assert_called_once()
        self.assertIsNone(agent.act.call_args.args[0]["remaining"])
        self.assertEqual(json.loads(log.getvalue())["step"], 601)
        self.assertEqual(trial.result()["reason"], "stopped")
        self.assertFalse(trial.result()["success"])

    def test_steering_only_preserves_roll_and_limits_differential_lift(self):
        for left, right in [(0.1, 0.3), (-1, 1), (1, -1)]:
            action = tilt_only([-1, -1, left, right, -0.5])
            self.assertEqual(action[:2], [1, 1])
            self.assertAlmostEqual(0.0225 * (2 + action[2] + action[3]), 0.064)
            self.assertEqual(action[4], -0.5)
            self.assertLessEqual(max(map(abs, action)), 1.0)
            self.assertEqual(np.sign(action[3] - action[2]), np.sign(right - left))

    def test_only_assisted_worker_scripts_the_pickup(self):
        worker = Worker.__new__(Worker)
        worker.limit_lead = False
        worker.fk = Projector()
        worker.seed = 41
        worker.policy, worker.torch = Mock(), Mock()
        proposal = [-1, -1, 0.1, -0.3, 0.5]
        worker.queue = deque([proposal])
        worker.assisted = False
        self.assertEqual(worker.act(self.obs), proposal)
        worker.queue.append(proposal)
        worker.reset()
        self.assertFalse(worker.queue)
        worker.policy.reset.assert_called_once()
        worker.torch.Generator.return_value.manual_seed.assert_called_once_with(41)
        worker.assisted = True
        worker.queue.append(proposal)
        self.assertEqual(worker.act(self.obs), [1, 1, -1, -1, 0])
        self.obs.update(step=1, grasped=True)
        lift = worker.act(self.obs)
        self.assertEqual(lift[2], lift[3])
        self.assertGreater(lift[2], 0)
        self.obs["proprio"][2] = 0.061
        self.assertEqual(worker.act(self.obs), tilt_only(proposal))
