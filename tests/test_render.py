"""Opt-in camera checks. Run with BENCH_RENDER=1 and a MuJoCo OpenGL backend."""

import os
import unittest
from contextlib import closing

import numpy as np
from linked_mazes.layout import pair
from linked_mazes.sim import Trial
from linked_mazes.suites import SUITES
from marble_maze.control import MarbleTrial
from marble_maze.layout import SUITES as MARBLE_SUITES
from marble_maze.layout import pair as marble_pair

from reasoning_bench.presets import PRESETS
from reasoning_bench.protocol import BALANCE, TASKS, TRAY_TASKS, make_trial
from reasoning_bench.robots import select_robot


@unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "Set BENCH_RENDER=1 for camera tests")
class RenderTests(unittest.TestCase):
    def test_default_board_lights_repeat_without_changing_the_physics(self):
        import mujoco as mj

        for task, spec in TASKS.items():
            layout = spec.cases("smoke")[0].layout
            robot, arm = select_robot(task=task)
            with (
                self.subTest(task=task),
                closing(
                    make_trial(spec.default_track, layout, task=task, robot=robot, arm=arm)
                ) as t,
            ):
                pose = t.data.qpos.copy()
                state = t.model.light_dir.copy()
                first = t.image()
                scene = t.cameras.top.scene
                if task == BALANCE:
                    self.assertFalse(scene.flags[mj.mjtRndFlag.mjRND_REFLECTION])
                else:
                    keys = [v for v in scene.lights[: scene.nlight] if v.castshadow]
                    self.assertEqual(len(keys), 1)
                    slope = np.linalg.norm(keys[0].dir[:2]) / abs(keys[0].dir[2])
                    if task == "four-marbles":
                        self.assertGreater(slope, 0.4)
                    else:
                        self.assertLess(slope, 0.2)
                self.assertLess(np.abs(t.image().astype(float) - first).mean(), 0.1)
                np.testing.assert_array_equal(t.data.qpos, pose)
                np.testing.assert_array_equal(t.model.light_dir, state)

    def test_lab_profile_has_a_backdrop_and_preserves_simulation(self):
        import mujoco as mj
        from lab.catalog import build
        from lab.core import Trial as LabTrial
        from lab.core import frame_workbench
        from lab.optics import capture

        with closing(LabTrial(build("twin-pin", 0, 3))) as t:
            before = t.data.qpos.copy()
            count = t.model.ngeom
            with mj.Renderer(t.model, height=256, width=256) as renderer:
                renderer.update_scene(t.data, camera="side")
                original = renderer.render().copy()
                start = renderer.scene.ngeom
                # Simulate reusing the slots after a render with excluded surfaces.
                for geom in renderer.scene.geoms[start : start + 28]:
                    geom.segid = -1
                    geom.objid = 32
                    geom.objtype = mj.mjtObj.mjOBJ_BODY
                    geom.camdist = 99
                    geom.transparent = 1
                frame_workbench(renderer, t.data, "side")
                self.assertGreater(renderer.scene.ngeom, start)
                for i in range(start, renderer.scene.ngeom):
                    geom = renderer.scene.geoms[i]
                    self.assertEqual(geom.segid, i)
                    self.assertEqual(geom.objid, -1)
                    self.assertEqual(geom.objtype, mj.mjtObj.mjOBJ_UNKNOWN)
                    self.assertEqual(geom.camdist, 0)
                    self.assertEqual(geom.transparent, 0)
                profile = renderer.render()
                direction = renderer.scene.lights[1].dir.copy()
                first = capture(renderer)
                np.testing.assert_array_equal(direction, renderer.scene.lights[1].dir)
                self.assertGreater(np.abs(first.astype(float) - profile).mean(), 0.1)
                np.testing.assert_array_equal(first, capture(renderer))
            np.testing.assert_array_equal(profile[110:], original[110:])
            self.assertLess((profile[:16].max(axis=2) < 10).mean(), 0.1)
            self.assertEqual(t.model.ngeom, count)
            np.testing.assert_array_equal(t.data.qpos, before)

    def board(self, layout, mode):
        with closing(Trial(layout, occlusion=mode)) as trial:
            frame = trial.image()
            self.assertEqual(frame.shape, (352, 1056, 3))
            self.assertEqual(frame.dtype, np.uint8)
            self.assertGreater(frame.max(), frame.min())
            return frame

    def test_hard_covers_conceal_every_paired_gate(self):
        for split in ("dev", "test"):
            for seed in SUITES[split]:
                with self.subTest(split=split, seed=seed):
                    a, b = pair(seed)
                    np.testing.assert_array_equal(self.board(a, "hard"), self.board(b, "hard"))

    def test_partial_cover_changes_the_smoke_images(self):
        for layout in pair(SUITES["smoke"][0]):
            self.assertFalse(
                np.array_equal(self.board(layout, "none"), self.board(layout, "partial"))
            )

    def marble_board(self, layout, mode):
        with closing(MarbleTrial(layout, occlusion=mode)) as trial:
            frame = trial.image()
            self.assertEqual(frame.shape, (640, 640, 3))
            self.assertEqual(frame.dtype, np.uint8)
            self.assertGreater(frame.max(), frame.min())
            return frame

    def test_marble_hard_cover_conceals_every_paired_gate(self):
        for split in ("dev", "test"):
            for seed in MARBLE_SUITES[split]:
                with self.subTest(split=split, seed=seed):
                    a, b = marble_pair(seed)
                    np.testing.assert_array_equal(
                        self.marble_board(a, "hard"), self.marble_board(b, "hard")
                    )

    def test_precision_cover_hides_the_swapped_gate(self):
        a, b = marble_pair(0, maze="precision")
        self.assertFalse(np.array_equal(self.marble_board(a, "none"), self.marble_board(b, "none")))
        np.testing.assert_array_equal(self.marble_board(a, "hard"), self.marble_board(b, "hard"))

    def test_marble_cover_levels_hide_progressively_more_of_the_smoke_images(self):
        for layout in marble_pair(MARBLE_SUITES["smoke"][0]):
            clear = self.marble_board(layout, "none")
            previous = 0
            for mode in ("simple", "partial", "medium", "hard"):
                with self.subTest(mode=mode):
                    frame = self.marble_board(layout, mode)
                    changed = np.count_nonzero(np.any(frame != clear, axis=2))
                    self.assertGreater(changed, previous)
                    previous = changed

    def test_so101_marble_camera_and_replay_frame(self):
        for task in TRAY_TASKS:
            robot, arm = select_robot("so101", task=task)
            layout = TASKS[task].cases("smoke")[0].layout
            with (
                self.subTest(task=task),
                closing(make_trial("continuous", layout, task=task, robot=robot, arm=arm)) as trial,
            ):
                observation = trial.image()
                video = trial.video_frame()
                self.assertEqual(observation.shape, (640, 640, 3))
                self.assertEqual(video.shape, (640, 1280, 3))
                self.assertEqual(observation.dtype, np.uint8)
                self.assertEqual(video.dtype, np.uint8)
                # Repeated draws can round antialiased edge pixels differently.
                board = observation.astype(float)
                self.assertLess(np.abs(video[:, 640:] - board).mean(), 0.1)
                self.assertGreater(np.abs(video[:, :640] - board).mean(), 1)

    def test_arm_lighting_stays_out_of_the_policy_view(self):
        for task, spec in TASKS.items():
            layout = spec.cases("smoke")[0].layout
            arms = (
                [*PRESETS.items(), select_robot(task=task)]
                if task != BALANCE
                else [("panda", PRESETS["panda"])]
            )
            for name, arm in arms:
                with (
                    self.subTest(task=task, robot=name),
                    closing(
                        make_trial(spec.default_track, layout, task=task, robot=name, arm=arm)
                    ) as trial,
                ):
                    before = trial.image().astype(float)
                    video = trial.video_frame()
                    if task == "linked-mazes":
                        recorded = video[352:]
                    else:
                        recorded = video[:, 640:]
                    self.assertLess(np.abs(recorded - before).mean(), 0.1)
                    self.assertLess(np.abs(trial.image() - before).mean(), 0.1)
