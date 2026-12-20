"""One physical contact should precede any evidence of the hidden gate order."""

import json
import os
import unittest
from contextlib import closing
from itertools import islice
from unittest.mock import patch

import numpy as np
from lab import cameras, key_enclosure
from lab.core import Trial
from lab.experiment import decision_request, joint_options, run, sense, servo_observation
from lab.keyhole_track import build, enclosed, layout
from lab.pads import PadFeedback

from examples.feel_key import Calibrated, Policy
from tools.check_feel_calibration import camera_sweep, probe_trial
from tools.check_feel_key import cases, check

TASK = "keyhole-track"


class EnclosedTests(unittest.TestCase):
    def test_only_the_two_physical_gates_are_hidden(self):
        for seed in (159, 160, 161, 175, 176):
            design = build(TASK, seed, 3)
            with closing(Trial(design)) as t:
                m = t.model
                if seed in (159, 176):
                    self.assertFalse(enclosed(seed))
                    self.assertEqual(len(design.cameras), 3)
                    self.assertIsNone(design.sensor_profile)
                    continue
                self.assertEqual(list(design.cameras), ["side"])
                hidden = np.flatnonzero(m.geom_group == 5)
                self.assertEqual(len(hidden), 3)
                self.assertEqual(
                    {m.body(m.geom_bodyid[g]).name for g in hidden}, {"sill", "header"}
                )
                self.assertTrue(np.all(m.geom_contype[hidden] != 0))
                walls = (m.geom_bodyid == m.body("enclosure").id) & (m.geom_contype != 0)
                self.assertEqual(walls.sum(), 4)
                self.assertIn("enclosure", {o["body"] for o in cameras.snapshot(t)["objects"]})
        self.assertEqual(layout(160, 3)[4], -layout(161, 3)[4])

    def test_micrometre_pose_shortcut_is_removed_in_both_interfaces(self):
        for dt in (0.002, 0.001):
            requests = []
            for seed in (160, 162):
                with closing(Trial(build(TASK, seed, 3), dt=dt)) as t:
                    t.budget = 25
                    t.pads = PadFeedback(t.model, t.dt)
                    history = []
                    for action in joint_options(t)["waypoint_library"]["lift"]:
                        t.act(action)
                        history.append({"action": action, "after": sense(t)})
                    before = json.dumps([history, t.pads.history])
                    raw = t.data.qpos.copy()
                    readings = []
                    for mode in ("servo", "joints"):
                        public = decision_request(t, history, mode, None, camera_only=True)
                        spec = json.loads(public[1])
                        self.assertNotIn("measurements", spec["observation"])
                        fields = servo_observation(t) if mode == "servo" else joint_options(t)
                        custom = key_enclosure.readings(t, {**sense(t), **fields})
                        for field in fields:
                            self.assertEqual(custom[field], spec[field])
                        self.assertEqual(custom["tip_mm"], spec["observation"]["tip_mm"])
                        if mode == "servo":
                            self.assertNotIn("waypoint_library", spec)
                            np.testing.assert_allclose(
                                spec["jacobian_mm_rad_per_rad"],
                                fields["jacobian_mm_rad_per_rad"],
                                atol=0.15,
                            )
                        readings.append(public)
                    np.testing.assert_array_equal(raw, t.data.qpos)
                    self.assertEqual(before, json.dumps([history, t.pads.history]))
                    requests.append(readings)
            self.assertEqual(*requests)

    def test_policy_requires_camera_only(self):
        with self.assertRaisesRegex(ValueError, "camera-only"):
            run(TASK, 160, 3, model="test", policy=Policy(), interface="joints", rgb=False)
        with patch("lab.experiment.picture", return_value=b"unexpected") as image:
            with self.assertRaisesRegex(ValueError, "camera-only"):
                run(TASK, 161, 3, model="test", interface="servo", rgb=True)
            image.assert_not_called()

    def test_relative_flange_detector_rejects_empty_photo(self):
        with self.assertRaisesRegex(ValueError, "Missing brass"):
            Calibrated.inspect(np.zeros((512, 512, 3), dtype=np.uint8))

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_relative_flange_detector_and_shallow_probe(self):
        samples = [r for r in camera_sweep(162, 0.002) if r["actor"] == "Calibrated"]
        self.assertEqual(len(samples), 11)
        self.assertTrue(all(r["correct"] for r in samples))
        recovered = probe_trial(161, 0.002, Calibrated, -0.05, complete=True)
        self.assertTrue(recovered["correct"])
        self.assertEqual(recovered["episode_outcome"], "success")

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_real_sensor_interventions(self):
        original, vision, touch, blind = islice(cases(164, "mujoco"), 0, 8, 2)
        self.assertEqual(original[4][:9], touch[4][:9])
        self.assertEqual(original[4][:9], blind[4][:9])
        self.assertEqual(original[4][:5], vision[4][:5])
        self.assertEqual(original[-1]["sill_side"], -touch[-1]["sill_side"])
        self.assertEqual(original[-1]["estimate_mm"], -vision[-1]["estimate_mm"])
        self.assertIsNone(vision[-1]["normal_n"])
        self.assertEqual(check(original)["outcome"], "success")
        self.assertEqual(check(vision)["outcome"], "overload")
        self.assertEqual(check(touch)["outcome"], "gate_limit")

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_real_custom_policy_on_both_orders(self):
        class CameraProbe(Policy):
            def act(self, obs):
                assert "measurements" not in obs
                assert {k for k in obs if k.startswith("rgb")} == {"rgb_side"}
                return super().act(obs)

        for seed in (160, 161):
            row = run(
                TASK,
                seed,
                3,
                model="custom",
                policy=CameraProbe(),
                calls=25,
                interface="joints",
                camera_only=True,
                rgb=True,
            )
            self.assertEqual(row["sensor_profile"], "key-encoders-v1")
            self.assertTrue(row["success"])
            self.assertEqual(len(row["trajectory"]), 20)
            self.assertEqual(len(row["passage"]["crossings"]), 2)
            self.assertLess(row["passage"]["gate_impulse_ns"], 0.5)
