"""Physical registration, pupil occlusion and delivery of the fixed focus camera pair."""

import io
import os
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from lab import keeper, keeper_stereo
from lab import keeper_benchpair as pair
from lab.core import Trial
from PIL import Image, PngImagePlugin

from tools.check_keeper_stereo import sightlines


class BenchpairTests(unittest.TestCase):
    def test_matched_geometry_and_precontact_poses(self):
        for seeds in ((144, 145), (160, 163), (168, 171), (176, 179), (192, 200)):
            reference = None
            for seed in seeds:
                with closing(Trial(keeper.build(seed, 1))) as t:
                    t._stroke((0, 0, 108, 0, 1250))
                    self.assertFalse(t.error)
                    pose = t.data.qpos.copy()
                    shot = pair.snapshot(t)
                    np.testing.assert_array_equal(pose, t.data.qpos)
                    self.assertEqual(shot, reference or shot)
                    reference = shot
                    original = keeper_stereo.snapshot(t)
                    self.assertEqual({k: shot[k] for k in original}, original)
                    self.assertFalse(any(o["body"] == "internal_keepers" for o in shot["objects"]))

    def test_physical_hood_blocks_finite_apertures(self):
        # Cast through the actual unfiltered geometry from the edge of both
        # entrance pupils. The fixed fixture must intercept every sampled ray.
        for seed in (128, 163, 168, 179, 192, 200):
            with closing(Trial(keeper.build(seed, 1))) as t:
                shot = pair.snapshot(t)
                for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                    cameras = {}
                    for view, spec in shot["cameras"].items():
                        lens = shot["lenses"][view]
                        focal = lens["sensor_mm"] / (2 * np.tan(np.deg2rad(spec["fovy"]) / 2))
                        radius = focal / (2000 * lens["fstop"])
                        axes = np.reshape(spec["mat"], (3, 3))
                        offset = axes @ [np.cos(angle), np.sin(angle), 0]
                        cameras[view] = {"pos": np.array(spec["pos"]) + radius * offset}
                    for row in sightlines(t, cameras).values():
                        self.assertGreater(row["min_interval_mm"], 2)

    def test_sweep_clears_workpiece_and_arm(self):
        with closing(Trial(keeper.build(192, 1))) as t:
            panel = pair.snapshot(t)["sweep"]
            y, r = panel["rear_y"], panel["bend_radius"]
            back = y + panel["thickness"]
            # Separate upright and foot bounds for the curved sheet.
            upright = (y, back, panel["height"])
            foot = (y - r - 0.015, back, r + panel["thickness"])
            for pose in (None, (0, 0, 108), (0, 0, 76), (0, 40, 108)):
                if pose:
                    t._stroke((*pose, 0, 1250))
                    self.assertFalse(t.error)
                rot = t.data.geom_xmat.reshape(-1, 3, 3)
                boxes = t.model.geom_aabb
                center = t.data.geom_xpos + (rot @ boxes[:, :3, None]).squeeze(-1)
                extent = (abs(rot) @ boxes[:, 3:, None]).squeeze(-1)
                for front, rear, top in (upright, foot):
                    clear = (
                        (center[:, 1] + extent[:, 1] < front)
                        | (center[:, 1] - extent[:, 1] > rear)
                        | (center[:, 2] - extent[:, 2] > top)
                    )
                    self.assertTrue(clear[t.model.geom_bodyid != 0].all())

    def test_preserves_rgb_order_and_strips_metadata(self):
        def expose(command, cwd, **kwargs):
            info = PngImagePlugin.PngInfo()
            info.add_text("path", "private")
            for i, name in enumerate(("top", "side")):
                Image.new("RGBA", (640, 640), (i, 1, 2, 255)).save(
                    Path(cwd) / f"{name}.png", pnginfo=info
                )
            return Mock(returncode=0)

        with (
            patch.object(pair, "snapshot", return_value={}) as freeze,
            patch.object(pair.shutil, "which", return_value="blender"),
            patch.object(pair.subprocess, "run", side_effect=expose) as run,
        ):
            frames = pair.render(None, ["top", "side"])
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
                pair.render(None, views)
        with self.assertRaisesRegex(ValueError, "covered Spring Latch"):
            pair.render(Mock(design=Mock(concealed_bodies=())), ["top", "side"])

    @unittest.skipUnless(os.environ.get("BENCH_CYCLES") == "1", "requires Blender")
    def test_distinct_keepers_have_identical_clear_approaches(self):
        shots = []
        for seed in (192, 200):
            with closing(Trial(keeper.build(seed, 1))) as t:
                t._stroke((0, 0, 108, 0, 1250))
                self.assertFalse(t.error)
                shots.append(pair.render(t, ["top", "side"]))
        self.assertNotEqual(shots[0][0], shots[0][1])
        self.assertTrue(shots[0] == shots[1])
        with Image.open(io.BytesIO(shots[0][1])) as front:
            # The central air gap below the pads no longer crosses the robot base.
            gap = np.asarray(front)[286:307, 278:362].mean(axis=-1)
            self.assertGreater(gap.min(), 75)
            self.assertLess(float(np.ptp(gap)), 38)


if __name__ == "__main__":
    unittest.main()
