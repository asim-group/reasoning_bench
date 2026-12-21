"""Sensor equivalence, physical engagement and crossed recoveries at Pendulum Dock."""

import io
import json
import os
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from balance.arm import BalanceArm
from lab import dock_damper as damper
from lab.cameras import snapshot
from lab.core import Trial
from lab.experiment import _public_state, picture, run, sense, servo_observation
from lab.pads import PadFeedback
from lab.pendulum_dock import CART_MASS, Journey, build, layout
from PIL import Image

from examples.pendulum_damper import (
    BlindCorrection,
    BlindGlide,
    Fast,
    Policy,
    RetimedGlide,
    offset_px,
)
from reasoning_bench.policies import load_policy


def synthetic(x):
    rgb = np.full((512, 512, 3), 135, np.uint8)
    rgb[235:260, 220:272] = (16, 49, 83)
    rgb[310:323, x - 12 : x + 12] = (157, 30, 11)
    return rgb


def commands(actor, frame):
    actor.reset()
    prompt = "Move the orange handle along X from -100 to 85 mm."
    path = [actor.act({"prompt": prompt})]
    for k in range(1, 7):
        path.append(actor.act({"rgb_side": frame} if k == 4 else {}))
    return path


class DamperTests(unittest.TestCase):
    def test_cycles_keeps_the_coupling_internal(self):
        snapshots = []
        for seed in damper.PAIR:
            with closing(Trial(build("pendulum-dock", seed, 3))) as t:
                self.assertEqual(t.model.ntendon, 1)
                self.assertEqual(t.data.ten_wrapnum[0], 0)
                # The relative hinge limit has no spatial cable to render.
                visible = snapshot(t)
                self.assertNotIn("drive_lugs", json.dumps(visible))
                snapshots.append(visible)
        self.assertEqual(*snapshots)

    def test_only_the_damper_pair_has_a_rotor(self):
        for seed in [0, 32, 64, 95, 100]:
            design = build("pendulum-dock", seed, 3)
            self.assertNotIn("rotor", design.world)
        a, b = damper.PAIR
        self.assertEqual(layout(a, 3), layout(b, 3))
        self.assertEqual(build("pendulum-dock", a, 3).prompt, build("pendulum-dock", b, 3).prompt)
        self.assertNotEqual(damper.DRAG[a], damper.DRAG[b])

    def test_first_probe_cannot_identify_the_hidden_drag(self):
        def probe(seed):
            actor = Policy()
            with (
                closing(Trial(build("pendulum-dock", seed, 3))) as t,
                patch.object(BalanceArm, "solve", side_effect=AssertionError("online IK")),
            ):
                t.pads = PadFeedback(t.model, t.dt)
                t.on_step = journey = Journey(t, 3, None)
                rotor = t.model.joint("rotor").id
                idx = t.model.jnt_qposadr[rotor]
                self.assertAlmostEqual(
                    t.model.dof_damping[t.model.jnt_dofadr[rotor]], damper.DRAG[seed]
                )
                self.assertAlmostEqual(
                    t.model.body("cart").mass[0] + t.model.body("damper").mass[0], CART_MASS
                )
                states = []
                for _ in range(3):
                    t.act(actor.act({"prompt": t.design.prompt}))
                    obs = {**_public_state(sense(t), True), **servo_observation(t)}
                    states.append(json.dumps(obs, sort_keys=True))
                self.assertLess(journey.peak, damper.PLAY_DEG)
                self.assertAlmostEqual(t.data.qpos[idx], 0, places=10)
                t.act(actor.act({}))
                self.assertFalse(t.error)
                self.assertFalse(t.external)
                self.assertGreater(abs(t.data.qpos[idx]), 0.25)
                self.assertLess(abs(t.data.ten_length[0]), np.deg2rad(damper.PLAY_DEG + 1))
                return states, t.observe()["swing_deg"]

        a, x = probe(96)
        b, y = probe(97)
        self.assertEqual(a, b)
        self.assertGreater(abs(x - y), 5)

    def test_direct_command_prefix_is_fixed(self):
        path = Path(__file__).resolve().parents[1] / "examples/pendulum_damper.py"
        with closing(load_policy(f"{path}:Policy")) as actor:
            a = commands(actor, synthetic(297))
            b = commands(actor, synthetic(289))
            self.assertEqual(a[:4], b[:4])
            self.assertNotEqual(a[4:6], b[4:6])
            self.assertEqual(a[-1], b[-1])
            self.assertTrue(all(len(step) == 9 for step in a + b))
            self.assertEqual(a, commands(actor, np.roll(synthetic(297), (2, -3), axis=(0, 1))))
        with self.assertRaisesRegex(ValueError, "marker"):
            offset_px(np.zeros((512, 512, 3), np.uint8))
        with self.assertRaisesRegex(ValueError, "camera"):
            commands(Policy(), None)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_swap_only_the_image_after_engagement(self):
        images = []
        for seed in damper.PAIR:
            actor = Policy()
            with closing(Trial(build("pendulum-dock", seed, 3))) as t:
                for _ in range(3):
                    t.act(actor.act({"prompt": t.design.prompt}))
                before = picture(t, "side")
                t.act(actor.act({}))
                images.append((before, np.asarray(Image.open(io.BytesIO(picture(t, "side"))))))
        self.assertEqual(images[0][0], images[1][0])
        for i, seed in enumerate(damper.PAIR):
            for j, (_, frame) in enumerate(images):
                result = run(
                    "pendulum-dock",
                    seed,
                    3,
                    interface="servo",
                    model="script",
                    camera_only=True,
                    actions=commands(Policy(), frame),
                )
                self.assertEqual(result["success"], i == j)
                self.assertTrue(result["journey"]["handle_contact"])
                self.assertFalse(result["physics"]["external"])


class BlindGlideTests(unittest.TestCase):
    def test_shorter_clock_keeps_the_same_physical_pair(self):
        for normal, fast in zip(damper.PAIR, damper.FAST_PAIR, strict=True):
            control = build("pendulum-dock", normal, 3)
            rotated = build("pendulum-dock", fast, 3)
            self.assertEqual(control.world, rotated.world)
            self.assertEqual(control.tendons, rotated.tendons)
            self.assertEqual(control.cameras, rotated.cameras)
            self.assertEqual(control.prompt.replace("1950 ms", "1720 ms"), rotated.prompt)
            for level in (1, 2):
                self.assertIsNone(build("pendulum-dock", fast, level).contact_deadline_ms)
            self.assertEqual(rotated.contact_deadline_ms, 1720)

    def test_two_blind_approaches_miss_and_a_third_solves_without_engagement(self):
        for actor in (BlindGlide(), RetimedGlide(), BlindCorrection()):
            actions = [actor.act(None) for _ in range(4)]
            self.assertEqual(actor.act(None), "stop")
            for seed in damper.FAST_PAIR:
                with self.subTest(seed=seed, actor=type(actor).__name__):
                    result = run(
                        "pendulum-dock",
                        seed,
                        3,
                        interface="servo",
                        model="script",
                        camera_only=True,
                        actions=actions,
                    )
                    self.assertLess(result["journey"]["peak_swing_deg"], damper.PLAY_DEG)
                    if isinstance(actor, BlindCorrection):
                        self.assertTrue(result["success"])
                        self.assertGreaterEqual(result["journey"]["longest_hold_ms"], 250)
                        self.assertLess(result["journey"]["elapsed_ms"], 1720)
                    else:
                        self.assertEqual(result["reason"], "transport_deadline")

    def test_fast_witness_and_its_opposite_respond_to_the_image(self):
        paths = [commands(Fast(), synthetic(x)) for x in (297, 289)]
        self.assertEqual(paths[0][:4], paths[1][:4])
        self.assertNotEqual(paths[0][4], paths[1][4])
        for i, seed in enumerate(damper.FAST_PAIR):
            for j, path in enumerate(paths):
                result = run(
                    "pendulum-dock",
                    seed,
                    3,
                    interface="servo",
                    model="script",
                    camera_only=True,
                    actions=path,
                )
                self.assertEqual(result["success"], i == j)

    def test_schedule_uses_no_observations(self):

        actor = BlindGlide()
        path = [actor.act(None) for _ in range(4)]
        self.assertEqual(actor.act(None), "stop")
        actor.reset()
        self.assertEqual(path, [actor.act({}) for _ in range(4)])
        self.assertEqual([p[-2:] for p in path], [[60, 560], [28.5, 260], [24, 1500], [54, 110]])

    def test_glide_solves_both_without_engaging_the_damper(self):

        for seed in damper.PAIR:
            for dt in (0.002, 0.001):
                with self.subTest(seed=seed, dt=dt):
                    actor = BlindGlide()
                    result = run(
                        "pendulum-dock",
                        seed,
                        3,
                        interface="servo",
                        model="script",
                        camera_only=True,
                        dt=dt,
                        actions=[actor.act(None) for _ in range(4)],
                    )
                    self.assertTrue(result["success"])
                    self.assertTrue(result["journey"]["handle_contact"])
                    self.assertLess(result["journey"]["peak_swing_deg"], damper.PLAY_DEG)
                    self.assertFalse(result["physics"]["external"])
