"""Geometric clearances, visibility and level-camera resolution for Pendulum Dock."""

import io
import os
import unittest
from contextlib import closing
from itertools import product
from unittest.mock import patch

import mujoco as mj
import numpy as np
from lab import cameras, experiment, pendulum_dock, pendulum_optics
from lab.core import Trial
from PIL import Image


def trial(seed=0):
    return closing(Trial(pendulum_dock.build("pendulum-dock", seed, 3)))


def projected(m, d, view, points):
    camera = d.camera(view)
    local = (points - camera.xpos) @ camera.xmat.reshape(3, 3)
    f = 256 / np.tan(np.deg2rad(m.camera(view).fovy[0] / 2))
    return 256 + f * local[:, :2] * [1, -1] / -local[:, 2:]


def probe(t):
    # The finger pads press the moving handle 1 mm above its centre.
    for waypoint in (
        (-100, 150, 144, 60, 560),
        (-100, 150, 144, 24, 260),
        (-88, 150, 144, 24, 180),
    ):
        t._stroke(waypoint)
        t._settle(t.design.settle_ms / 1000)


class PendulumOpticsTests(unittest.TestCase):
    def test_registration_is_a_paired_physical_translation(self):
        baseline = pendulum_optics.CAMERAS
        for seed in (*range(64), 96, 512):
            self.assertFalse(pendulum_optics.shifted(seed))
            self.assertEqual(pendulum_optics.cameras(seed), baseline)
        positions = {name: set() for name in baseline}
        for seed in range(64, 96, 2):
            self.assertTrue(pendulum_optics.shifted(seed))
            mounts = pendulum_optics.cameras(seed)
            self.assertEqual(mounts, pendulum_optics.cameras(seed + 1))
            self.assertEqual(list(mounts), list(baseline))
            for name, spec in mounts.items():
                nominal = baseline[name]
                self.assertEqual(spec, {**nominal, "pos": spec["pos"]})
                xyz = np.fromstring(spec["pos"], sep=" ")
                delta = (xyz - np.fromstring(nominal["pos"], sep=" ")) * 1000
                self.assertTrue(1 < np.linalg.norm(delta) < 4)
                self.assertGreater(abs(delta[0]), 1)
                positions[name].add(spec["pos"])
        for unique in positions.values():
            self.assertEqual(len(unique), 16)

    def test_registration_preserves_twins_dynamics_and_public_text(self):
        with trial(32) as nominal, trial(64) as a, trial(65) as b:
            original, moved = cameras.snapshot(nominal), cameras.snapshot(a)
            self.assertEqual(moved, cameras.snapshot(b))
            self.assertNotEqual(original.pop("cameras"), moved.pop("cameras"))
            self.assertEqual(original, moved)
            self.assertNotEqual(a.scene_hash, b.scene_hash)
            self.assertNotEqual(a.scene_hash, nominal.scene_hash)
            for view in a.design.cameras:
                camera = a.data.camera(view)
                xyz = np.fromstring(pendulum_optics.cameras(64)[view]["pos"], sep=" ")
                np.testing.assert_array_equal(camera.xpos, xyz)
                np.testing.assert_array_equal(camera.xmat, nominal.data.camera(view).xmat)
            for t in (nominal, a):
                probe(t)
                self.assertFalse(t.error)
                for view in t.design.cameras:
                    self.check_visibility(t, view)
            np.testing.assert_array_equal(nominal.data.qpos, a.data.qpos)
            np.testing.assert_array_equal(nominal.data.qvel, a.data.qvel)
            self.assertEqual(
                experiment.decision_request(nominal, [], "servo", None, camera_only=True),
                experiment.decision_request(a, [], "servo", None, camera_only=True),
            )

    def test_initial_inputs_match_despite_different_ballast(self):
        with trial(0) as a, trial(1) as b:
            self.assertNotEqual(a.scene_hash, b.scene_hash)
            self.assertEqual(list(a.design.cameras), ["top", "side"])
            self.assertEqual(cameras.snapshot(a), cameras.snapshot(b))

    def test_trim_does_not_change_moving_inertias_or_contacts(self):
        with (
            trial() as t,
            patch.object(pendulum_optics, "carriage", return_value=""),
            patch.object(pendulum_optics, "pendulum", return_value=""),
            trial() as bare,
        ):
            for field in ("body_mass", "body_inertia", "body_ipos", "body_iquat"):
                np.testing.assert_array_equal(getattr(t.model, field), getattr(bare.model, field))
            for current in (t, bare):
                probe(current)
                self.assertFalse(current.error)
                self.assertAlmostEqual(current.observe()["cart_mm"], -88, delta=1)
            np.testing.assert_array_equal(t.data.qpos, bare.data.qpos)
            np.testing.assert_array_equal(t.data.qvel, bare.data.qvel)

    def check_visibility(self, t, view):
        """Trace the centre, cap and corners of both halves of the signal band."""
        m, d = t.model, t.data
        bob = d.body("pendulum")
        local = [(x, -8.05, z) for x, z in product((-11, -2, 2, 11), (-83, -73))]
        local.extend([(0, -8.15, -78), (0, -9, 0)])
        points = bob.xpos + (np.array(local) * 0.001) @ bob.xmat.reshape(3, 3).T
        pixels = projected(m, d, view, points)
        self.assertTrue(((pixels > 5) & (pixels < 507)).all(), str(pixels))
        eye = d.camera(view).xpos
        hit = np.empty(1, dtype=np.int32)
        for point in points:
            ray = point - eye
            length = np.linalg.norm(ray)
            distance = mj.mj_ray(m, d, eye, ray / length, None, True, -1, hit)
            self.assertGreater(distance, 0)
            self.assertEqual(m.geom_bodyid[hit[0]], bob.id)
            self.assertLessEqual(distance, length + 1e-6)

    def test_release_arc_and_probe_visible(self):
        with trial() as t:
            m, d = t.model, t.data
            for x, angle in product((-167.9, -100, 0, 85, 167.9), (-40, -20, 0, 20, 40)):
                # Sweep a fresh calibration pose, never an evaluated episode.
                d.joint("travel").qpos[0] = (x - pendulum_dock.START_X) / 1000
                d.joint("swing").qpos[0] = np.deg2rad(angle)
                mj.mj_forward(m, d)
                self.assertEqual(d.ncon, 0)
                self.check_visibility(t, "side")
        for seed in (0, 1):
            with trial(seed) as t:
                probe(t)
                self.assertFalse(t.error)
                for view in t.design.cameras:
                    self.check_visibility(t, view)

    def test_goal_and_tip_registration_at_the_tightest_tolerance(self):
        with trial() as t:
            m, d = t.model, t.data
            target, _ = pendulum_dock.layout(0, 3)
            d.joint("travel").qpos[0] = (target - pendulum_dock.START_X) / 1000
            # Inspect the actual exposed paint on the front plane of the rule.
            ids = np.flatnonzero(m.geom_matid == m.material("teal").id)
            goal = next(i for i in ids if m.geom_size[i, 2] > 0.005)
            self.assertAlmostEqual(m.geom_size[goal, 0] * 2000, 5)
            red = np.flatnonzero(m.geom_matid == m.material("catch_finish").id)
            face = next(i for i in red if m.geom_size[i, 0] > 0.01)
            u = []
            for angle in (0, 1):
                d.joint("swing").qpos[0] = np.deg2rad(angle)
                mj.mj_forward(m, d)
                uv = projected(m, d, "side", d.geom_xpos[[goal, face]])
                u.append(uv[1, 0] - uv[0, 0])
            self.assertLess(abs(u[0]), 0.02)
            self.assertGreater(abs(u[1] - u[0]), 1.4)

    def check_markings(self, t, raw, seed):
        with Image.open(io.BytesIO(raw)) as image:
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (512, 512))
            rgb = np.asarray(image, dtype=np.int16)
        target, _ = pendulum_dock.layout(seed, 3)
        ticks = np.arange(-190, 191, 5)
        ticks = ticks[(np.abs(ticks - target) >= 10) & (abs(ticks) < 190)]

        def indices(x):
            p = np.column_stack([x, np.full_like(x, 106.0), np.full_like(x, 16.0)])
            u, v = projected(t.model, t.data, "side", p / 1000).astype(int).T
            return v, u

        gray = rgb.mean(axis=2)
        contrast = gray[indices(ticks + 2.5)] - gray[indices(ticks)]
        self.assertGreater(np.median(contrast), 45)
        self.assertGreater(np.mean(contrast > 20), 0.9)
        # No segmentation layer. Count painted pixels in the ordinary RGB.
        bob = t.data.body("pendulum")
        band = bob.xpos + bob.xmat.reshape(3, 3) @ [0, -0.00805, -0.078]
        marker = [target / 1000, 0.10585, 0.010]
        (u, v), (i, j) = projected(t.model, t.data, "side", [band, marker]).astype(int)
        r, g, b = rgb.transpose(2, 0, 1)
        red = (r - g > 60) & (r - b > 60)
        teal = (g - r > 10) & (b - r > 6)
        self.assertGreater(np.count_nonzero(red[v - 15 : v + 16, u - 16 : u + 17]), 150)
        self.assertGreater(np.count_nonzero(teal[j - 9 : j + 10, i - 6 : i + 7]), 25)

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_rendered_rule_and_tip(self):
        for seed in (0, 64):
            with trial(seed) as t:
                probe(t)
                self.check_markings(t, experiment.picture(t, "side"), seed)

    @unittest.skipUnless(os.environ.get("BENCH_CYCLES") == "1", "requires Blender")
    def test_cycles_rule_and_tip(self):
        for seed in (0, 64):
            with trial(seed) as t:
                probe(t)
                self.check_markings(t, cameras.cycles(t, ["side"])[0], seed)
