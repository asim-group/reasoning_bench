"""Role boundaries, promotion, retries and audit vetoes without network access."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco as mj
import numpy as np
from lab import agents, cycle
from lab.audit import audit
from lab.catalog import TASKS, build
from lab.core import Trial
from lab.experiment import run, servo_observation

from reasoning_bench.protocol import TASKS as PAIRED


class CycleTests(unittest.TestCase):
    def setUp(self):
        cache = TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.folder = Path(cache.name)
        quiet = redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def test_servo_jacobian_matches_finite_differences(self):
        t = Trial(build("twin-pin", 0, 3))
        self.addCleanup(t.close)
        j = np.array(servo_observation(t)["jacobian_mm_rad_per_rad"])
        tip = t.arm.tip(t.data)
        q = t.data.qpos.copy()
        for i, k in enumerate(range(t.arm.axes.start, t.arm.axes.stop)):
            t.data.qpos[:] = q
            t.data.qpos[k] += 1e-6
            mj.mj_forward(t.model, t.data)
            delta = (t.arm.tip(t.data) - tip) * 1e9
            np.testing.assert_allclose(delta, j[:3, i], atol=0.002)

    def test_servo_has_no_motion_library_or_skill_names(self):
        def answer(model, role, prompt, *args, **kwargs):
            obs = json.loads(prompt)
            self.assertFalse(obs["available"])
            self.assertNotIn("waypoint_library", obs)
            self.assertNotIn("motor_paths_mm_and_ms", obs)
            self.assertIn("jacobian_mm_rad_per_rad", obs)
            return {"skills": ["lift_plug0"], "joints": []}, "actor"

        with patch.object(agents, "ask", side_effect=answer):
            record = run("twin-pin", 0, 3, interface="servo", model=agents.ASTRA, rgb=False)
        self.assertEqual(record["reason"], "invalid_action")
        self.assertFalse(record["trajectory"])

    def test_inventory_and_free_system(self):
        self.assertEqual(len(set(TASKS) | set(PAIRED)), 20)
        report = audit("twin-pin", 0, 3, interface="joints")
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["idle"]["contact_ms"], 0)
        self.assertEqual([x["step_ms"] for x in report["runs"]], [2.0, 1.0])
        self.assertEqual([x["integration_ms"] for x in report["runs"]], [1.0, 0.5])

    def test_servo_insertion_resolves_both_finger_contacts(self):
        trial = (
            Path(__file__).resolve().parents[1] / "docs/baselines/lab/development/twin-pin-servo"
        )
        row = json.loads((trial / "episode.json").read_text())
        actions = [step["action"] for step in row["trajectory"]]
        result = audit(
            "twin-pin", 0, 3, actions=actions, interface="servo", replay_completion="release"
        )
        self.assertTrue(result["passed"], result["failures"])
        self.assertTrue(all(r["peak_speed_ratio"] <= 1 for r in result["runs"]))
        with self.assertRaisesRegex(ValueError, "integration step"):
            run("twin-pin", 0, 3, actions=actions, interface="servo", replay_integration_ms=0.25)

    def test_numeric_assembly_requires_actual_retreat(self):
        trial = run("twin-pin", 2, 3, interface="joints")
        self.assertTrue(trial["success"])
        self.assertGreaterEqual(trial["final"]["tip_mm"][2], 165)
        self.assertLess(trial["support_loads"]["max_relative_residual"], 0.01)
        actions = [step["action"] for step in trial["trajectory"]]
        stopped = run("twin-pin", 2, 3, interface="joints", actions=actions[:-1])
        self.assertFalse(stopped["success"])
        self.assertEqual(stopped["physics"]["final_hand_force_n"], 0)
        self.assertLess(stopped["final"]["tip_mm"][2], 165)
        legacy = run(
            "twin-pin", 2, 3, interface="joints", actions=actions[:-1], replay_completion="release"
        )
        self.assertTrue(legacy["success"])
        with self.assertRaisesRegex(ValueError, "completion rule"):
            run("twin-pin", 2, 3, interface="joints", replay_completion="release")

    def test_supported_mass_matches_measured_reactions(self):
        from lab.designer import example

        bp = example(0, 3)
        trial = run("design", 0, 3, blueprint=bp)
        self.assertTrue(trial["success"])
        loads = trial["support_loads"]
        supported = sum(
            c["force_n"] for c in loads["vertical_contacts_n"] if c["support"].startswith("shoe")
        )
        expected = 0.00981 * sum(beam["mass_g"] for beam in bp["beams"])
        self.assertGreater(expected, 0)
        self.assertAlmostEqual(expected, loads["weight_n"], places=5)
        self.assertAlmostEqual(supported, expected, places=3)

    def test_review_is_independent_and_promotion_is_bounded(self):
        name = "twin-pin"
        strokes = build(name, 0, 3).reference
        replies = [
            ({"skills": strokes.copy(), "joints": []}, "actor"),
            (
                {"physics": 4, "visual": 4, "verdict": "pass", "limitation": "Synthetic shadows."},
                "critic",
            ),
        ]

        # Keep both physics audits real. Replace GL and the two network calls only.
        def fake_sheet(design, actions, file, **opts):
            file.write_bytes(b"frames")

        with (
            patch.object(agents, "ask", side_effect=replies) as ask,
            patch("lab.audit.sheet", fake_sheet),
            patch("lab.experiment.picture", return_value=b"rgb"),
        ):
            log = cycle.iterate(
                name, self.folder, level=3, rounds=1, model="openai/actor", reviewer="google/critic"
            )
        self.assertEqual(log["next"]["interface"], "joints")
        self.assertEqual(ask.call_count, 2)
        actor, critic = ask.call_args_list
        self.assertEqual(actor.args[0], "openai/actor")
        self.assertEqual(critic.args[0], "google/critic")
        obs = json.loads(actor.args[2])
        self.assertFalse({"seed", "scene", "reference", "blueprint", "grade"} & obs.keys())
        self.assertEqual(critic.args[4], [b"frames"])
        self.assertNotIn("reference", json.loads(critic.args[2]))
        episode = json.loads((self.folder / "round-001" / "episode.json").read_text())
        self.assertEqual(episode["calls"][0]["response"]["skills"], strokes)

    def test_no_hidden_solver_and_no_contamination_on_retry(self):
        with (
            patch.object(
                agents, "ask", return_value=({"skills": ["solve"], "joints": []}, "actor")
            ),
            patch("lab.experiment.picture", return_value=b"x"),
        ):
            r = cycle.iterate("twin-pin", self.folder, level=3, rounds=1)
        self.assertEqual(r["next"]["level"], 3)
        self.assertEqual(
            r["next"]["feedback"],
            [
                {
                    "actions": [],
                    "outcome": "invalid_action",
                    "observed": build_measurements(self.folder),
                }
            ],
        )
        with self.assertRaises(ValueError):
            cycle.iterate("twin-pin", self.folder, level=3, rounds=1)
        with self.assertRaises(ValueError):
            cycle.iterate("twin-pin", self.folder, level=2, resume=True)
        with patch("lab.cycle._attempt", return_value={"status": "accepted"}):
            log = cycle.iterate("twin-pin", self.folder, level=3, rounds=5, resume=True)
        self.assertEqual(len(log["rounds"]), 3)
        self.assertTrue(log["next"]["done"])
        self.assertFalse(log["next"]["feedback"])

    def test_inspection_rescores_the_identical_motion_without_a_second_actor_call(self):
        task = "twin-pin"

        def capture_views(design, actions, file, *, interface, inspection):
            file.write_bytes(b"close-up" if inspection else b"initial view")

        answers = [
            ({"skills": build(task, 0, 3).reference, "joints": []}, "actor"),
            (
                {"physics": 4, "visual": 3, "verdict": "inspect", "limitation": "Hidden release."},
                "critic",
            ),
            (
                {"physics": 4, "visual": 4, "verdict": "pass", "limitation": "Synthetic lighting."},
                "critic",
            ),
        ]
        with (
            patch.object(agents, "ask", side_effect=answers) as ask,
            patch("lab.audit.sheet", side_effect=capture_views) as sheet,
            patch("lab.experiment.picture", return_value=b"rgb"),
        ):
            log = cycle.iterate(
                task, self.folder, level=3, rounds=2, model="openai/actor", reviewer="google/critic"
            )
        self.assertEqual(
            [c.args[0] for c in ask.call_args_list],
            ["openai/actor", "google/critic", "google/critic"],
        )
        self.assertEqual(log["rounds"][1]["review_of"], "round-001")
        self.assertEqual(log["next"]["interface"], "joints")
        first, second = sheet.call_args_list
        self.assertEqual(first.args[1], second.args[1])
        self.assertTrue(second.kwargs["inspection"])
        self.assertFalse((self.folder / "round-002/episode.json").exists())

    def test_no_second_rating_on_identical_evidence(self):
        episode = run("twin-pin", 0, 3)
        first, second = self.folder / "round-001", self.folder / "round-002"
        first.mkdir()
        second.mkdir()
        report = {"passed": True}
        (first / "audit.json").write_text(json.dumps(report))
        for folder in (first, second):
            (folder / "review.png").write_bytes(b"same view")
        previous = {"folder": first.name, "issue": "occluded"}
        with patch("lab.cycle.audit", return_value=report), patch.object(agents, "ask") as ask:
            result = cycle._assess(episode, second, {}, True, previous)
        ask.assert_not_called()
        self.assertEqual(result["status"], "revise")

    def test_veto_and_no_reference_promotion(self):
        with self.assertRaises(ValueError):
            cycle.iterate("twin-pin", self.folder, model="reference")
        with (
            patch("lab.cycle.audit", return_value={"passed": False, "failures": ["no contact"]}),
            patch.object(agents, "ask") as model,
        ):
            log = cycle.iterate("twin-pin", self.folder, rounds=2)
        self.assertTrue(log["next"]["blocked"])
        model.assert_not_called()

    def test_critic_is_not_allowed_to_supply_actions(self):
        with (
            patch.object(agents, "ask", return_value=({"skills": ["lift_plug0"]}, "critic")),
            self.assertRaises(ValueError),
        ):
            cycle.review(agents.ASTRA, self.folder, {})

    def test_difficulty_only_increases_after_acceptance(self):
        before = {
            "task": "design",
            "inspection": False,
            "level": 1,
            "interface": "hybrid",
            "blueprint": {"trial": 1},
        }
        inspect = cycle.advance(before, {"status": "inspect", "issue": "occluded"})
        self.assertEqual(inspect["blueprint"], before["blueprint"])
        self.assertTrue(inspect["inspection"])
        redesigned = cycle.advance(inspect, {"status": "revise", "issue": "jam"})
        self.assertIsNone(redesigned["blueprint"])
        self.assertEqual(redesigned["revision"], "jam")
        self.assertEqual(redesigned["level"], 1)
        self.assertEqual(cycle.advance(inspect, {"status": "accepted"})["level"], 2)

    def test_reject_out_of_range_before_actuation(self):
        response = {"skills": [], "joints": [[9] * 7 + [60, 500]]}
        with patch.object(agents, "ask", return_value=(response, "actor")):
            episode = run("abacus", 0, 1, interface="joints", model=agents.ASTRA, rgb=False)
        self.assertFalse(episode["trajectory"])
        self.assertEqual(episode["reason"], "invalid_action")


def build_measurements(folder):
    return json.loads((folder / "round-001" / "episode.json").read_text())["initial"][
        "measurements"
    ]
