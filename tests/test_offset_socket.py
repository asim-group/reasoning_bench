"""Insertion mechanics, matched observations and temporal camera evidence."""

import base64
import io
import os
import unittest
from contextlib import closing
from hashlib import sha256
from unittest.mock import patch

import numpy as np
from lab import agents, cameras
from lab.catalog import build
from lab.core import Trial
from lab.experiment import decision_request, joint_library, picture, run, sense
from lab.offset_socket import layout
from lab.pads import PadFeedback
from PIL import Image

from examples.offset_socket import Policy, locate
from reasoning_bench.policies import _wire_obs
from tools.check_socket_transfer import ContactTrace

TASK = "offset-socket"


class SocketTests(unittest.TestCase):
    def test_paired_offsets_and_independent_axes(self):
        for level in (1, 2, 3):
            for seed in range(0, 128, 2):
                x, y, a, b, c = layout(seed, level)
                u, v, h, k, t = layout(seed + 1, level)
                self.assertEqual((x, y, c), (u, v, t))
                self.assertGreater(max(abs(a - h), abs(b - k)), 2 * c + 1.5)
                self.assertEqual(layout(seed ^ 4, level)[2:], (a, b, c))
                self.assertLessEqual(abs(a) + 7, 36)
                self.assertLessEqual(abs(b) + 7, 47)
        self.assertEqual(layout(8, 3)[2], layout(9, 3)[2])
        self.assertEqual(layout(16, 3)[3], layout(17, 3)[3])

    def test_matched_lift_no_hidden_telemetry(self):
        for seed in (0, 1, 2, 3):
            with closing(Trial(build(TASK, seed, 3))) as t:
                t.budget = 20
                t.pads = PadFeedback(t.model, t.dt)
                history = []
                public = [sense(t)]
                for a in joint_library(t)["inspect"]:
                    t.act(a)
                    history.append({"action": a, "after": sense(t)})
                    for mode in ("servo", "joints"):
                        public.append(decision_request(t, history, mode, None))
                if seed == 0:
                    first = public
                else:
                    self.assertTrue(public == first)

    def test_tighter_windows_exclude_a_shared_upright_inspection_height(self):
        # Viewing along the centerline gives the least occlusion. Bound the
        # possible heights even at the farthest edge of any pin on the lift.
        with closing(Trial(build(TASK, 48, 3))) as t:
            m = t.model
            visibility = []
            for name, camera, far in (
                ("right_screen", "side", 571),
                ("front_screen", "detail", 581),
            ):
                i = m.body(name).geomadr[0]
                lower = 1000 * (m.geom_pos[i, 2] + m.geom_size[i, 2])
                upper = 1000 * (m.geom_pos[i + 1, 2] - m.geom_size[i + 1, 2])
                z = m.camera(camera).pos[2] * 1000
                self.assertAlmostEqual(upper - lower, 14)
                self.assertAlmostEqual((upper + lower) / 2, z)
                # The near face of each screen is 267 mm from the lens.
                radius = 12 + (upper - lower) / 2 * far / 267
                visibility.append((z - radius, z + radius))
            self.assertLess(visibility[0][1], visibility[1][0])

    def test_free_seating_and_wrong_pin_hits_the_rim(self):
        row = run(TASK, 24, 3)
        self.assertTrue(row["success"])
        commands = [r["action"] for r in row["trajectory"]]
        for seed in (24, 25):
            trace = ContactTrace()
            r = run(TASK, seed, 3, actions=commands, dt=0.001, on_step=trace)
            self.assertFalse(r["physics"]["warnings"] or r["physics"]["external"])
            if seed == 24:
                self.assertTrue(r["success"])
                self.assertEqual(trace.first["part"], "plate")
                self.assertEqual(trace.peak, 0)
                self.assertLess(r["support_loads"]["max_relative_residual"], 0.01)
            else:
                self.assertFalse(r["success"])
                self.assertEqual(trace.first["part"], "pin")
                self.assertGreater(trace.peak, 1)
        self.assertFalse(run(TASK, 24, 3, actions=commands[:-1])["success"])
        with self.assertRaisesRegex(ValueError, "withdrawal"):
            run(TASK, 24, 3, actions=commands[:-1], replay_completion="release")

    def test_rolling_camera_pair_is_the_previous_request(self):
        with closing(Trial(build(TASK, 24, 3))) as t:
            lib = joint_library(t)
        replies = [
            ({"skills": [], "joints": batch}, "stub")
            for batch in (lib["inspect"], lib["inspect_high"], [])
        ]
        images = [[bytes([i + k]) for k in range(3)] for i in (0, 3, 6)]
        with (
            patch.object(agents, "ask", side_effect=replies) as ask,
            patch.object(cameras, "cycles", side_effect=images),
        ):
            r = run(
                TASK,
                24,
                3,
                interface="servo",
                model="test/stub",
                camera_only=True,
                renderer="cycles",
            )
        self.assertEqual(ask.call_args_list[1].args[4], [bytes([i]) for i in (3, 4, 5, 1, 2)])
        self.assertEqual(ask.call_args.args[4], [bytes([i]) for i in (6, 7, 8, 4, 5)])
        self.assertEqual(r["calls"][-1]["previous_view_step"], 5)
        self.assertEqual(r["calls"][-1]["image_sha256"][-1], sha256(bytes([5])).hexdigest())
        self.assertNotIn("waypoint_library", ask.call_args.args[2])
        self.assertNotIn("measurements", ask.call_args.args[2])

    def test_three_images_survive_process_policy_encoding(self):
        obs = {
            k: np.full((8, 8, 3), v, np.uint8)
            for v, k in enumerate(("rgb", "rgb_side", "rgb_detail"))
        }
        for k, v in _wire_obs(obs).items():
            with Image.open(io.BytesIO(base64.b64decode(v))) as image:
                np.testing.assert_array_equal(np.asarray(image), obs[k])

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_real_inspection_views(self):
        for seed in (24, 25):
            with closing(Trial(build(TASK, seed, 3))) as t:
                t.budget = 20
                lib = joint_library(t)
                frames = []
                for batch in ([], lib["inspect"], lib["inspect_high"]):
                    for action in batch:
                        t.act(action)
                    frames.append([picture(t, view) for view in t.design.cameras])
                if seed == 24:
                    first = frames
                else:
                    self.assertEqual(
                        [
                            a == b
                            for row, other in zip(first, frames, strict=True)
                            for a, b in zip(row, other, strict=True)
                        ],
                        [True, True, True, True, False, True, True, True, False],
                    )

                def image(data):
                    return np.asarray(Image.open(io.BytesIO(data)))

                xy = locate(image(frames[1][1]), image(frames[2][2]))
                np.testing.assert_allclose(xy, layout(seed, 3)[2:4], atol=0.5)
                if os.environ.get("BENCH_CYCLES") == "1":
                    front = cameras.cycles(t, ["detail"])[0]
                    self.assertEqual(image(front).shape, (512, 512, 3))
                    self.assertAlmostEqual(
                        locate(image(frames[1][1]), image(front))[0], xy[0], delta=0.5
                    )

    def test_policy_requires_inspection(self):
        with self.assertRaisesRegex(ValueError, "rgb"):
            Policy().act({})
