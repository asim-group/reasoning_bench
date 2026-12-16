"""Exercise the SmolVLA adapter against the paired SO-101 without model downloads."""

import io
import json
import unittest
from collections import deque
from unittest.mock import Mock, patch

import numpy as np
from marble_maze.control import MarbleTrial
from marble_maze.layout import cases

from examples.smolvla.untimed import watch
from examples.smolvla.worker import Projector, Worker, tilt_only
from reasoning_bench.robots import select_robot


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
