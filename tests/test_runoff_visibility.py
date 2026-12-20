"""Isolation and reproducibility of the stopped Runoff diagnostic."""

import os
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
from marble_maze.control import MarbleTrial
from marble_maze.layout import pair

from examples.runoff_marble import separate
from examples.see_marble import floorplan, location
from reasoning_bench.workbench import Cameras
from tests.test_runoff_vision import reset_view
from tools import check_runoff_visibility as audit
from tools.check_marble_optics import pose


class RunoffVisibilityTests(unittest.TestCase):
    def test_only_low_confidence_reads_centroid_and_preserves_plan(self):
        measure = Mock(return_value=np.array([-0.09, -0.09]))
        policy = audit.Probe(measure)
        obs = {"rgb": reset_view(), "proprio": [0.0, 0.0, 0.064, 0.0, 0.0], "grasped": True}
        policy.act(obs)
        measure.assert_not_called()
        route = policy.path.copy()
        graph = {k: v.copy() for k, v in policy.graph.items()}
        obs["rgb"][482:502, 138:158] = 205
        policy.step = 1
        policy.act(obs)
        measure.assert_called_once()
        span, pits, tilt = measure.call_args.args
        self.assertIsNot(span, policy.span)
        self.assertIsInstance(pits, frozenset)
        np.testing.assert_array_equal(tilt, np.zeros(2))
        self.assertEqual((policy.first_low, policy.first_used, policy.missing), (1, 1, 0))
        self.assertEqual(policy.path, route)
        self.assertEqual(policy.graph, graph)
        np.testing.assert_array_equal(policy.position, measure.return_value)

    def test_failed_alternate_detection_retains_normal_missing_limit(self):
        policy = audit.Probe(lambda *args: None)
        obs = {"rgb": reset_view(), "proprio": [0.0, 0.0, 0.064, 0.0, 0.0], "grasped": True}
        policy.act(obs)
        obs["rgb"][482:502, 138:158] = 205
        for i in range(policy.max_hidden_steps):
            policy.step = i + 1
            self.assertNotEqual(policy.act(obs), "stop")
        self.assertEqual(policy.act(obs), "stop")
        self.assertEqual(policy.missing, 51)
        self.assertEqual(policy.used, 0)

    def test_render_exception_restores_the_detached_plate(self):
        with closing(MarbleTrial(pair(0, maze="runoff")[0], occlusion="simple")) as trial:
            initial = audit.state(trial)
            plate = SimpleNamespace(
                objtype=mj.mjtObj.mjOBJ_GEOM,
                objid=trial.model.geom("cover_0").id,
                pos=trial.data.geom("cover_0").xpos.copy(),
            )
            renderer = SimpleNamespace(
                scene=SimpleNamespace(ngeom=1, geoms=[plate]),
                render=Mock(side_effect=RuntimeError("dropped frame")),
            )
            camera = SimpleNamespace(top_scene=lambda data: renderer)
            with self.assertRaisesRegex(RuntimeError, "dropped frame"):
                audit.centroid(trial, camera, np.ones(2), set(), np.zeros(2))
            np.testing.assert_array_equal(audit.state(trial), initial)
            np.testing.assert_array_equal(plate.pos, trial.data.geom("cover_0").xpos)

    def test_exact_actions_and_length(self):
        trace = [[0.1], [0.2]]
        self.assertIsNone(audit.first_difference(trace, trace))
        self.assertEqual(audit.first_difference(trace, trace[:1]), 1)
        self.assertEqual(audit.first_difference(trace, [[0.1], [0.2 + 1e-14]]), 1)

    def test_mismatch_before_intervention_fails(self):
        case = SimpleNamespace(id="example", paired_ball="solid")
        covered = ({"first_low": 1, "result_mismatches": []}, [[0], [1]], "rgb", ())
        alternate = ({"first_low": 1, "first_used": 1}, [[2], [1]], "rgb", ())
        with patch.object(audit, "run", side_effect=[covered, alternate]):
            result = audit.compare({}, case, {"actions": [[0], [1]]})
        self.assertFalse(result["matched"])
        self.assertEqual(result["centroid"]["first_action_change"], 0)

    def test_only_stops_in_archive_are_selected(self):
        root = Path(__file__).resolve().parents[1] / "docs/research/trials/runoff-twins-002"
        seen = []

        def inspect(meta, case, row):
            self.assertEqual(row["reason"], "stopped")
            seen.append((case.seed, case.paired_ball))
            return {
                "matched": True,
                "covered": {"reason": "stopped", "missing_at_end": 51},
                "centroid": {"reason": "control_budget"},
            }

        with patch.object(audit, "compare", inspect), patch("builtins.print"):
            report = audit.audit(root)
        self.assertEqual(report["source_episodes"], 60)
        self.assertCountEqual(
            seen, [(s, k) for s in (1669, 1930, 3656, 4123) for k in ("solid", "shell")]
        )

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_real_render_leaves_state_public_rgb_and_exposure_history_intact(self):
        layout = pair(0, maze="runoff")[0]
        with (
            closing(MarbleTrial(layout, occlusion="simple", camera_only=True)) as trial,
            closing(Cameras()) as camera,
        ):
            _, pits, _, span = floorplan(separate(trial.image())[0])
            cell = (3, 2)
            before = pose(trial, (0, 0), cell)
            state = audit.state(trial)
            trial.capture()
            with self.assertRaisesRegex(ValueError, "independent"):
                audit.centroid(trial, trial.cameras, span, pits, np.zeros(2))
            with patch.object(trial, "marble", side_effect=AssertionError("simulator telemetry")):
                estimate = audit.centroid(trial, camera, span, pits, np.zeros(2))
            np.testing.assert_allclose(estimate, location(cell), atol=0.001)
            np.testing.assert_array_equal(audit.state(trial), state)
            self.assertIsNot(camera.top, trial.cameras.top)
            self.assertEqual(len(trial.exposures), 1)
            np.testing.assert_array_equal(trial.exposures[0][1], before)
            np.testing.assert_array_equal(trial.image(), before)
