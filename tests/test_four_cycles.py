"""Camera, geometry and hidden-inertia checks for the Four Marbles Cycles view."""

import os
import unittest
from contextlib import closing
from copy import copy
from unittest.mock import patch

import mujoco as mj
import numpy as np
from four_marbles import stagger
from four_marbles.servo import FourServoTrial
from marble_maze import cycles
from marble_maze.cycles_worker import union

from reasoning_bench.robots import select_robot
from tools.check_four_cycles import BOARDS, trial, verify
from tools.check_four_inertia import commands
from tools.compare_four_optics import state


class FourCyclesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.arm = select_robot("so101", task="four-marbles")
        cls.board = stagger.shallow(0)[0]

    def test_require_the_perspective_lens(self):
        for camera in (None, "skylight", "diffuse"):
            with self.assertRaisesRegex(ValueError, "perspective"):
                FourServoTrial(self.board, arm=self.arm, camera=camera, renderer="cycles")

    def test_preserve_calibration_integration_and_translations(self):
        with (
            trial(self.board, self.arm, "diagonal") as t,
            closing(
                FourServoTrial(
                    self.board,
                    arm=self.arm,
                    camera="perspective",
                    wrist_sensors=True,
                    union_deck=True,
                    pattern="diagonal",
                )
            ) as gl,
        ):
            self.assertEqual(t.scene_hash, gl.scene_hash)
            self.assertIsInstance(t.cycles, cycles.CyclesCamera)
            np.testing.assert_array_equal(t.data.cam_xmat, gl.data.cam_xmat)
            np.testing.assert_array_equal(t.data.cam_xpos, gl.data.cam_xpos)
            self.assertEqual(t.model.camera("top").fovy[0], 32.5)
            self.assertEqual(
                t.model.cam_projection[t.model.camera("top").id],
                mj.mjtProjection.mjPROJ_PERSPECTIVE,
            )
            initial = cycles.pose(t)
            for action in commands():
                t.step(action)
                gl.step(action)
                packet = cycles.pose(t)
                self.assertEqual(state(t), state(gl))
                np.testing.assert_array_equal(
                    np.array(packet["transforms"])[:, :3], t.data.geom_xpos
                )
            self.assertNotEqual(initial, packet)
            self.assertIsNone(t.cycles.process)
        self.assertTrue(t.cycles.closed)

    def test_equal_packets_ignore_spin_and_preserve_every_other_geometry(self):
        with (
            trial(self.board, self.arm, "diagonal") as a,
            trial(self.board, self.arm, "opposite") as b,
        ):
            self.assertNotEqual(a.scene_hash, b.scene_hash)
            self.assertEqual(cycles.pose(a), cycles.pose(b))
            # Compare actual material and mesh data, including all SO-101 links.
            scene = cycles.scene_data(a)
            self.assertEqual(scene, cycles.scene_data(b))
            self.assertTrue(scene["four_marbles"])
            self.assertEqual(len(scene["objects"]), a.model.ngeom)
            self.assertEqual(sum(it["mesh"] == "rim_brass" for it in scene["objects"]), 4)
            self.assertTrue(any("so101" in (it["mesh"] or "") for it in scene["objects"]))
            a.step(commands()[0])
            visual = copy(a)
            visual.data = copy(a.data)
            ids = [a.model.geom(f"marble_{i}").id for i in range(4)]
            visual.data.geom_xmat[ids] = np.diag([-1, -1, 1]).ravel()
            self.assertEqual(cycles.pose(a), cycles.pose(visual))
            visual.data.geom_xpos[ids[0], 0] += 1e-6
            self.assertNotEqual(cycles.pose(a), cycles.pose(visual))
            before = cycles.pose(a)
            visual.data.geom_xpos[ids] = a.data.geom_xpos[ids]
            visual.data.geom_xmat[a.model.geom("socket_1_0_1").id] = np.eye(3).ravel()
            self.assertNotEqual(cycles.pose(visual), before)
            a.model.material("enamel").texid[1] = 0
            with self.assertRaisesRegex(ValueError, "untextured"):
                cycles.pose(a)

    def test_openings_and_inclined_surfaces_are_physical(self):
        for name, make in BOARDS.items():
            board = make(0)[0]
            with self.subTest(name=name), trial(board, self.arm, "opposite") as t:
                m = t.model
                items = [{"name": m.geom(i).name, "size": m.geom_size[i]} for i in range(m.ngeom)]
                with patch.object(cycles, "geometry", return_value=items):
                    cycles.scene_data(t)
                vertices, faces = union([items[i] for i in sorted(t.deck)])
                top_area = 0.0
                for face in faces:
                    points = np.array([vertices[i] for i in face])
                    if np.all(points[:, 2] == 0):
                        a, b, _, d = points
                        top_area += np.cross(b - a, d - a)[2]
                expected = sum(4 * m.geom_size[i, 0] * m.geom_size[i, 1] for i in t.deck)
                self.assertAlmostEqual(top_area, expected, places=8)
                for k, ((x, y), depth) in enumerate(
                    zip(board.pockets, board.depths(), strict=True)
                ):
                    for axis in (0, 1):
                        for side in (-1, 1):
                            plate = m.geom(f"socket_{k}_{axis}_{side}")
                            rotation = np.empty(9)
                            mj.mju_quat2Mat(rotation, plate.quat)
                            normal = rotation.reshape(3, 3)[:, 2]
                            # All four physical top planes intersect at the true seat depth.
                            self.assertAlmostEqual(
                                ([x, y, -depth] - plate.pos) @ normal, plate.size[2], places=8
                            )

    @unittest.skipUnless(os.environ.get("BENCH_CYCLES") == "1", "requires Blender")
    def test_actual_lift_and_paired_reset(self):
        result = verify("shallow")
        self.assertEqual(result["matched_reset_cache"], {"hits": 1, "misses": 1})
        self.assertEqual(len({v["rgb_sha256"] for v in result["views"]}), 3)
        for view in result["views"]:
            self.assertLess(view["max_ball_centre_error_px"], 1)
            self.assertGreater(min(view["facet_contrast"]), 5)
            self.assertLess(max(view["facet_peak"]), 250)
            self.assertGreater(view["min_ball_ring_contrast"], 10)
