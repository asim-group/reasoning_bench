"""Verify the Balance policy boundary, paired scoring and replay through the public CLI."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from reasoning_bench.cli import main
from reasoning_bench.runner import run


def keep_probing(obs):
    return "probe 0 80"


def unmarked(obs):
    return "place 0 123"


class BalanceCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, expected=0):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            status = main(list(map(str, args)))
        self.assertEqual(status, expected, err.getvalue())
        return out.getvalue()

    def evaluate(self, folder, *flags, policy="oracle", expected=0):
        result = json.loads(
            self.cli(
                "run",
                "--task",
                "balance",
                "--policy",
                policy,
                "--json",
                "--out",
                folder,
                *flags,
                expected=expected,
            )
        )
        self.assertEqual(
            json.loads(self.cli("report", folder, "--json", expected=expected)), result
        )
        return result

    def test_default_panda_oracle_and_saved_conditions(self):
        folder = self.root / "default"
        result = self.evaluate(folder)
        self.assertEqual(
            (result["robot"], result["level"], result["track"]), ("panda", 1, "discrete")
        )
        self.assertTrue(result["privileged"])
        self.assertFalse(result["camera_only"])
        self.assertEqual(result["pairs_solved"], 1)
        self.assertEqual(result["mean_probes"], 0)
        self.assertLessEqual(result["mean_abs_final_angle_deg"], 1.5)
        self.assertNotIn("efficiency", result)
        self.assertIn("level 1", self.cli("report", folder))
        self.cli("replay", folder)
        manifest = folder / "run.json"
        record = json.loads(manifest.read_text())
        self.assertEqual(record["budget"], 4)
        for field, value in (("level", True), ("level", 2), ("camera_only", True), ("budget", 7)):
            manifest.write_text(json.dumps({**record, field: value}))
            self.cli("report", folder, expected=2)
        del record["camera_only"]
        manifest.write_text(json.dumps(record))
        self.cli("replay", folder, expected=2)

    def test_palm_profile_is_a_recorded_condition(self):
        folder = self.root / "palm"
        result = self.evaluate(folder, "--palm-profile", "segmented-v1")
        self.assertEqual(result["palm_profile"], "segmented-v1")
        self.assertEqual(result["pairs_solved"], 1)
        self.cli("replay", folder)
        manifest = folder / "run.json"
        record = json.loads(manifest.read_text())
        manifest.write_text(json.dumps({**record, "palm_profile": "unknown"}))
        self.cli("report", folder, expected=2)
        del record["palm_profile"]
        manifest.write_text(json.dumps(record))
        self.cli("replay", folder, expected=2)

    def test_explicit_urdf_reach_and_run(self):
        panda = Path(__file__).resolve().parents[1] / "reasoning_bench/assets/panda/panda.urdf"
        reach = self.cli("inspect-urdf", panda, "--task", "balance")
        self.assertIn("1212/1212", reach)
        folder = self.root / "custom"
        result = self.evaluate(folder, "--urdf", panda, "--level", 2)
        self.assertEqual(result["robot"], "urdf")
        self.assertEqual(result["pairs_solved"], 1)
        self.cli("replay", folder)

    def test_predict_comparison(self):
        folder = self.root / "compare"
        result = json.loads(
            self.cli(
                "run",
                "--task",
                "balance",
                "--policy",
                "predict",
                "--robots",
                "carriage",
                "panda",
                "--level",
                3,
                "--out",
                folder,
                "--json",
            )
        )
        self.assertEqual(result["level"], 3)
        self.assertFalse(result["camera_only"])
        self.assertFalse(result["privileged"])
        self.assertEqual(set(result["robots"]), {"carriage", "panda"})
        for robot, summary in result["robots"].items():
            self.assertEqual(summary["pairs_solved"], 1)
            self.assertGreater(summary["mean_probes"], 0)
            self.assertEqual(summary["arm_count"], int(robot == "panda"))
            self.assertEqual(
                summary, json.loads((folder / "comparison.json").read_text())["robots"][robot]
            )

    def test_public_measurements_and_camera_only(self):
        for camera_only in (False, True):
            folder = self.root / str(camera_only)
            with (
                self.subTest(camera_only=camera_only),
                patch("balance.control.BalanceTrial.image", return_value=np.zeros((4, 4, 3))),
                patch("reasoning_bench.runner.load_policy") as loader,
            ):
                act = loader.return_value.act
                act.side_effect = ["probe 0 95", "stop"] * 2
                flags = ["--camera-only"] if camera_only else []
                result = self.evaluate(
                    folder, "--level", 4, "--robot", "carriage", *flags, policy="test:act"
                )
                self.assertFalse(result["privileged"])
                self.assertIs(result["camera_only"], camera_only)
                self.assertIs(result["rgb"], camera_only)
                self.assertEqual(result["mean_probes"], 1)
                self.assertEqual(act.call_count, 4)
                for call in act.call_args_list:
                    obs = call.args[0]
                    self.assertEqual(obs["level"], 4)
                    self.assertEqual(obs["remaining"], obs["probes_left"] + 1)
                    self.assertIs("rgb" in obs, camera_only)
                    self.assertIs("needle_deg" in obs, not camera_only)
                    if not camera_only:
                        self.assertEqual(bool(obs["needle_deg"]), obs["step"] > 0)
                    hidden = {
                        "masses",
                        "trim_x",
                        "damping",
                        "counterweight",
                        "seed",
                        "variant",
                        "scene_sha256",
                        "final_angle_deg",
                        "layout",
                    }
                    self.assertTrue(hidden.isdisjoint(obs))
                mode = "camera-only" if camera_only else "numeric needle"
                self.assertIn(mode, self.cli("report", folder))
                self.cli("replay", folder)
                if camera_only:
                    manifest = folder / "run.json"
                    original = manifest.read_text()
                    forged = dict(json.loads(original), builtin="predict", policy="predict")
                    manifest.write_text(json.dumps(forged))
                    self.cli("replay", folder, expected=2)
                    manifest.write_text(original)
                log = folder / "episodes.jsonl"
                rows = [json.loads(line) for line in log.read_text().splitlines()]
                for change in (
                    {"level": 1},
                    {"camera_only": int(camera_only)},
                    {"probes": 2},
                    {"actions": ["probe 4 95"]},
                    {"final_angle_deg": True},
                ):
                    altered = [{**rows[0], **change}, rows[1]]
                    log.write_text("".join(json.dumps(row) + "\n" for row in altered))
                    self.cli("report", folder, expected=2)

    def test_explicit_termination_and_invalid_actions(self):
        for policy, reason, steps, status in (
            ("keep_probing", "probe_budget", 4, 0),
            ("unmarked", "invalid_action", 0, 1),
        ):
            folder = self.root / reason
            result = self.evaluate(
                folder, "--robot", "carriage", policy=f"{__name__}:{policy}", expected=status
            )
            self.assertEqual(result["outcomes"], {reason: 2})
            self.assertEqual(result["mean_actions"], steps)
            self.cli("replay", folder)

    def test_incompatible_options_rejected_before_start(self):
        for task, options in (
            ("balance", {"level": True}),
            ("balance", {"level": 6}),
            ("balance", {"maze": "precision"}),
            ("balance", {"occlusion": "partial"}),
            ("balance", {"track": "continuous"}),
            ("balance", {"robot": "so101"}),
            ("balance", {"robot": "taku"}),
            ("balance", {"robot": "carriage", "palm_profile": "segmented-v1"}),
            ("balance", {"palm_profile": "unknown"}),
            ("linked-mazes", {"palm_profile": "segmented-v1"}),
            ("marble-maze", {"palm_profile": "segmented-v1"}),
            ("four-marbles", {"palm_profile": "segmented-v1"}),
            ("balance", {"policy": "predict", "camera_only": True}),
            ("linked-mazes", {"level": 1}),
            ("marble-maze", {"camera_only": True}),
        ):
            with self.subTest(task=task, options=options), self.assertRaises(ValueError):
                run(task=task, out=self.root, **{"policy": "oracle", **options})
        self.assertFalse(list(self.root.iterdir()))

    def test_passive_balance_audit(self):
        report = json.loads(self.cli("check-physics", "--task", "balance", "--json"))
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["cases"]), 7)
        for case in report["cases"]:
            self.assertEqual(len(case["runs"]), 2)
            for measured in case["runs"]:
                self.assertEqual(measured["peak_external_pivot_torque_nm"], 0)
                self.assertFalse(measured["external_body_wrench"])
                self.assertAlmostEqual(measured["settled_deg"], case["predicted_deg"], delta=0.1)
