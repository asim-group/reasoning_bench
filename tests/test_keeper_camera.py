"""Camera geometry, direct occlusion and independent pre-contact exposures."""

import io
import itertools
import json
import os
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
from lab import keeper
from lab import keeper_camera as workshop
from lab.core import Trial
from PIL import Image, PngImagePlugin


class KeeperCameraTests(unittest.TestCase):
    def test_alignment_and_opaque_covers(self):
        eye = np.array(workshop.EYE)
        # Inspect actual geometry, including the hidden internal bodies, before
        # any render exclusions. Trace all corners and centres of all eight lips.
        for seed in (128, 129, 130):
            with closing(Trial(keeper.build(seed, 1))) as t:
                m, d = t.model, t.data
                hidden = m.body("internal_keepers").id
                lips = np.flatnonzero(m.geom_bodyid == hidden)
                self.assertEqual(len(lips), 8)
                for i in lips:
                    for side in [*itertools.product((-1, 1), repeat=3), (0, 0, 0)]:
                        point = d.geom_xpos[i] + d.geom_xmat[i].reshape(3, 3) @ (
                            m.geom_size[i] * side
                        )
                        ray = point - eye
                        length = np.linalg.norm(ray)
                        hit = np.array([-1], dtype=np.int32)
                        dist = mj.mj_ray(m, d, eye, ray / length, None, True, -1, hit)
                        self.assertGreater(dist, 0)
                        self.assertLess(dist, length)
                        self.assertNotEqual(m.geom_bodyid[hit[0]], hidden)

    def test_no_hidden_geometry_or_dynamics_before_contact(self):
        scenes = set()
        inputs = set()
        for seed in (128, 129, 130, 144, 145, 146):
            with closing(Trial(keeper.build(seed, 1))) as t:
                before = t.data.qpos.copy()
                payload = workshop.snapshot(t)
                np.testing.assert_array_equal(before, t.data.qpos)
                scenes.add(t.scene_hash)
                inputs.add(json.dumps(payload, allow_nan=False))
                self.assertEqual(list(payload["cameras"]), ["top"])
                camera = payload["cameras"]["top"]
                axes = np.reshape(camera["mat"], (3, 3))
                np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-12)
                self.assertGreater(axes[0, 0], 0.99)
                self.assertGreater(axes[1, 1], 0.5)
                self.assertGreater(axes[2, 1], 0.4)
                self.assertTrue(all(o["body"] != "internal_keepers" for o in payload["objects"]))
                self.assertEqual(len(payload["objects"]), len(payload["frames"][0]))
        self.assertEqual(len(scenes), 6)
        self.assertEqual(len(inputs), 1)

    def test_rejects_uncovered_and_wrong_views(self):
        with self.assertRaisesRegex(ValueError, "covered Spring Latch"):
            workshop.render(Mock(design=Mock(concealed_bodies=())), ["top"])
        for views in ([], ["side"], ["top", "detail"]):
            with self.assertRaisesRegex(ValueError, "top camera"):
                workshop.render(None, views)
        with (
            patch.object(workshop, "snapshot", return_value={}),
            patch.object(workshop.shutil, "which", return_value=None),
            self.assertRaisesRegex(ValueError, "Blender"),
        ):
            workshop.render(None, ["top"])

    def test_png_contains_only_rgb(self):
        def fake(command, cwd, **kwargs):
            info = PngImagePlugin.PngInfo()
            info.add_text("path", "private data")
            Image.new("RGBA", (640, 640), (11, 52, 209, 255)).save(
                Path(cwd) / "frame.png", pnginfo=info
            )
            return Mock(returncode=0)

        with (
            patch.object(workshop, "snapshot", return_value={}),
            patch.object(workshop.shutil, "which", return_value="blender"),
            patch.object(workshop.subprocess, "run", side_effect=fake),
        ):
            (frame,) = workshop.render(None, ["top"])
        with Image.open(io.BytesIO(frame)) as image:
            self.assertEqual(image.info, {})
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.getpixel((0, 0)), (11, 52, 209))

    @unittest.skipUnless(os.environ.get("BENCH_CYCLES") == "1", "requires Blender")
    def test_paired_reset_and_cap_during_press(self):
        for seed in (128, 129):
            with closing(Trial(keeper.build(seed, 1))) as t:
                (frame,) = workshop.render(t, ["top"])
                if seed == 128:
                    reset = frame
                    for waypoint in t.design.reference_skills["seat"][:3]:
                        t._stroke(waypoint)
                    (pressed,) = workshop.render(t, ["top"])
                    self.assertNotEqual(reset, pressed)
                    with Image.open(io.BytesIO(pressed)) as image:
                        r, g, b = np.moveaxis(np.asarray(image), 2, 0)
                        self.assertGreater(
                            np.count_nonzero((r > 160) & (g > 65) & (g < 165) & (b < 50)), 200
                        )
                else:
                    self.assertEqual(reset, frame)
