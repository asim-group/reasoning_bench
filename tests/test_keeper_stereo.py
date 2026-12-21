"""Simultaneous calibrated views of the covered Spring Latch fixture."""

import io
import itertools
import os
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
from lab import keeper, keeper_camera
from lab import keeper_stereo as stereo
from lab.core import Trial
from PIL import Image, PngImagePlugin


class KeeperStereoTests(unittest.TestCase):
    def test_one_pose_unchanged_workshop_and_clearance(self):
        with closing(Trial(keeper.build(145, 1))) as trial:
            initial = trial.data.qpos.copy()
            original = keeper_camera.snapshot(trial)
            payload = stereo.snapshot(trial)
            np.testing.assert_array_equal(initial, trial.data.qpos)
            self.assertEqual(list(payload["cameras"]), ["top", "side"])
            side = payload["cameras"].pop("side")
            self.assertEqual(payload, original)
        axes = np.reshape(side["mat"], (3, 3))
        np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-12)
        np.testing.assert_array_equal(axes[:, 0], [1, 0, 0])
        self.assertGreater(axes[2, 1], 0.99)
        focal = 320 / np.tan(np.deg2rad(side["fovy"]) / 2)

        def project(z):
            v = np.subtract([0, 0, z], side["pos"]) @ axes
            return 320 + focal * v[:2] * np.array([-1, 1]) / v[2]

        np.testing.assert_allclose(project(0.085), [320, 320])
        self.assertGreater(project(0.085)[1] - project(0.099)[1], 39)

    def test_fixture_blocks_direct_views_of_channel_lips(self):
        # Ray cast before export so concealed internal geometry is present.
        for seed in (144, 145, 160, 163):
            with closing(Trial(keeper.build(seed, 1))) as t:
                m, d = t.model, t.data
                internal = m.body("internal_keepers").id
                lips = np.flatnonzero(m.geom_bodyid == internal)
                self.assertGreater(len(lips), 0)
                for eye in (np.array(keeper_camera.EYE), np.array(stereo.SIDE_EYE)):
                    for i in lips:
                        for corner in itertools.product((-1, 0, 1), repeat=3):
                            ray = (
                                d.geom_xpos[i]
                                - eye
                                + d.geom_xmat[i].reshape(3, 3) @ (m.geom_size[i] * corner)
                            )
                            length = np.linalg.norm(ray)
                            hit = np.array([-1], dtype=np.int32)
                            dist = mj.mj_ray(m, d, eye, ray / length, None, True, -1, hit)
                            self.assertGreater(dist, 0)
                            self.assertLess(dist, length)
                            self.assertEqual(m.geom_bodyid[hit[0]], m.body("fixture").id)

    def test_identical_exposed_geometry_for_both_depths(self):
        for seeds in ((144, 145, 146), range(160, 168)):
            baseline = None
            for seed in seeds:
                with closing(Trial(keeper.build(seed, 1))) as trial:
                    scene = stereo.snapshot(trial)
                    self.assertFalse(any(o["body"] == "internal_keepers" for o in scene["objects"]))
                    if baseline is None:
                        baseline = scene
                    else:
                        self.assertEqual(scene, baseline)

    def test_one_process_ordered_rgb_only(self):
        def fake(command, cwd, **kwargs):
            info = PngImagePlugin.PngInfo()
            info.add_text("path", "private data")
            for i, name in enumerate(("top", "side")):
                Image.new("RGBA", (640, 640), (i, 1, 2, 255)).save(
                    Path(cwd) / f"{name}.png", pnginfo=info
                )
            return Mock(returncode=0)

        with (
            patch.object(stereo, "snapshot", return_value={}) as freeze,
            patch.object(stereo.shutil, "which", return_value="blender"),
            patch.object(stereo.subprocess, "run", side_effect=fake) as run,
        ):
            frames = stereo.render(None, ["top", "side"])
        freeze.assert_called_once()
        run.assert_called_once()
        self.assertEqual(len(frames), 2)
        for i, frame in enumerate(frames):
            with Image.open(io.BytesIO(frame)) as image:
                self.assertEqual(image.info, {})
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.getpixel((0, 0)), (i, 1, 2))

    def test_rejects_bad_views_or_uncovered(self):
        for views in ([], ["top"], ["side", "top"]):
            with self.assertRaisesRegex(ValueError, "top and side"):
                stereo.render(None, views)
        with self.assertRaisesRegex(ValueError, "covered Spring Latch"):
            stereo.render(Mock(design=Mock(concealed_bodies=())), ["top", "side"])

    @unittest.skipUnless(os.environ.get("BENCH_CYCLES") == "1", "requires Blender")
    def test_paired_approach_is_identical_in_both_views(self):
        shots = []
        for seed in (160, 163):
            with closing(Trial(keeper.build(seed, 1))) as t:
                t._stroke((0, 0, 108, 0, 1250))
                self.assertFalse(t.error)
                shots.append(stereo.render(t, ["top", "side"]))
        self.assertNotEqual(shots[0][0], shots[0][1])
        self.assertTrue(shots[0] == shots[1])


if __name__ == "__main__":
    unittest.main()
