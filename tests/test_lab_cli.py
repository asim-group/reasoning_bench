"""Public CLI and replay boundary for Panda lab tasks."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from lab.catalog import TASKS
from lab.cli import _summary
from lab.core import RATED
from lab.designer import example
from lab.experiment import run

from reasoning_bench.cli import main


class LabCliTests(unittest.TestCase):
    def test_effort_limits_use_one_episode_and_leave_score_unchanged(self):
        from lab.cli import _effort

        rows = [
            {
                "seed": i,
                "physics": {"peak_hand_force_n": peak, "seconds": time},
                "normal_impulse_ns": impulse,
                "success": ok,
            }
            for i, (peak, time, impulse, ok) in enumerate(
                (
                    (15, 20, 80, True),
                    (15, 21, 79, True),
                    (16, 20, 79, True),
                    (14, 20, 81, True),
                    (10, 10, 40, False),
                )
            )
        ]
        self.assertEqual(_effort(rows, peak_n=15, sim_s=20, impulse_ns=80)["seeds"], [0])
        self.assertEqual(_effort(rows, peak_n=15)["seeds"], [0, 1, 3])
        del rows[0]["normal_impulse_ns"]
        with self.assertRaisesRegex(ValueError, "impulse"):
            _effort(rows, impulse_ns=80)
        root = Path("docs/research/trials/precision-public-001")
        for value in ("nan", "inf", "-1"):
            self.cli("report", root, "--max-hand-n", value, expected=2)
        data = json.loads(self.cli("report", root, "--max-hand-n", 15, "--max-sim-s", 0, "--json"))
        self.assertEqual(data["score"], 100)
        self.assertEqual(data["effort"]["successes"], 0)
        self.assertNotIn("effort", json.loads(self.cli("report", root, "--json")))

    @patch("lab.agents.ask", return_value=({"skills": [], "joints": []}, "stub"))
    @patch("lab.keeper_benchpair.render", return_value=[b"oblique", b"elevation"])
    def test_benchpair_matches_stereo_interface_and_is_replay_bound(self, render, ask):
        from tools.check_keeper_trials import _logs, check_frames

        flags = [
            "run",
            "--model",
            "codex/test",
            "--interface",
            "servo",
            "--camera-only",
            "--renderer",
            "benchpair",
            "--save-frames",
            "--out",
            self.folder,
        ]
        self.cli(*flags, "--task", "relay-impact", expected=2)
        self.cli(*flags, "--task", "spring-latch", "--seeds", 1, expected=2)
        self.assertFalse(self.folder.exists())
        self.cli(*flags, "--task", "spring-latch", "--seeds", 192)
        self.assertEqual(ask.call_args.args[-1], [b"oblique", b"elevation"])
        self.assertIn("two simultaneous images", ask.call_args.args[2])
        self.assertEqual(check_frames(self.folder, _logs(self.folder))["exposures"], 2)
        self.assertIn("Verified 1", self.cli("replay", self.folder))
        render.assert_called_once()
        path = self.folder / "run.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "renderer": "stereo"}))
        self.cli("report", self.folder, expected=2)

    @patch("lab.agents.ask", return_value=({"skills": [], "joints": []}, "stub"))
    @patch("lab.keeper_stereo.render", return_value=[b"oblique", b"elevation"])
    def test_double_latch_budget_camera_order_and_replay(self, render, ask):
        from tools.check_keeper_trials import _logs, check_frames

        flags = [
            "--model",
            "codex/test",
            "--camera-only",
            "--interface",
            "servo",
            "--pad-monitor",
            "guard",
            "--renderer",
            "stereo",
            "--save-frames",
            "--out",
            self.folder,
            "--json",
        ]
        run = ["run", "--task", "spring-latch", "--seeds"]
        for seed in (0, 144, 192):
            self.cli(*run, seed, 160, *flags, expected=2)
            self.assertFalse(self.folder.exists())
        summary = json.loads(self.cli(*run, 160, 161, 162, 163, 168, *flags))
        self.assertEqual(summary["quartets"], 2)
        self.assertEqual(summary["quartets_solved"], 0)
        self.assertEqual(summary["missing"], 3)
        manifest = json.loads((self.folder / "run.json").read_text())
        self.assertEqual(manifest["budget"], 20)
        self.assertEqual(manifest["max_calls"], 20)
        prompts = []
        for request in ask.call_args_list:
            _role, prompt, _, images = request.args[1:]
            prompts.append(prompt)
            packet = json.loads(prompt)
            self.assertIn("two simultaneous images", prompt)
            self.assertNotIn("waypoint_library", packet)
            self.assertNotIn("measurements", packet["observation"])
            self.assertEqual(images, [b"oblique", b"elevation"])
        self.assertEqual(len(set(prompts[:4])), 1)
        self.assertIn("fixed steel bar", prompts[4])
        self.assertIn("Verified 5", self.cli("replay", self.folder))
        self.assertEqual(render.call_count, 5)
        logs = _logs(self.folder)
        self.assertEqual(check_frames(self.folder, logs)["exposures"], 10)
        (self.folder / "spring-latch-0160/observation-0-1.png").write_bytes(b"oblique")
        with self.assertRaisesRegex(ValueError, "Changed frame"):
            check_frames(self.folder, logs)

    def test_saved_custom_stereo_action_matches_both_frames(self):
        import hashlib

        from tools.check_keeper_trials import _logs, check_frames

        root = Path("docs/research/trials/double-public-001")
        key, row = next(iter(_logs(root).items()))
        (self.root / "run.json").write_bytes((root / "run.json").read_bytes())
        row["renderer"] = "stereo"
        case = self.root / key
        case.mkdir()
        for i, call in enumerate(row["calls"]):
            call["image_sha256"] = []
            for view in range(2):
                image = bytes([i, view])
                (case / f"observation-{i}-{view}.png").write_bytes(image)
                call["image_sha256"].append(hashlib.sha256(image).hexdigest())
        audit = check_frames(self.root, {key: row})
        self.assertEqual(audit["exposures"], 2 * len(row["trajectory"]))
        row["calls"][0]["response"][2] += 0.1
        with self.assertRaisesRegex(ValueError, "Changed command"):
            check_frames(self.root, {key: row})

    def test_precision_matrices_and_peak_load_counts(self):
        from lab.cli import _logs, _summary
        from lab.keeper import cohort

        self.assertEqual(list(cohort(192, 1)), list(range(192, 201)))
        self.assertEqual(cohort(200, 1), cohort(192, 1))
        self.assertEqual(list(cohort(201, 1)), list(range(201, 210)))
        self.assertEqual(cohort(209, 1), cohort(201, 1))
        self.assertEqual(list(cohort(181, 1)), [180, 181, 182, 183])
        self.assertEqual(list(cohort(148, 1)), [147, 148, 149])
        with self.assertRaises(ValueError):
            cohort(192, 2)
        row = next(iter(_logs(Path("docs/research/trials/double-public-001")).values()))

        def result(seed, force, success=True):
            return dict(
                row,
                seed=seed,
                success=success,
                reason="success" if success else "stop",
                physics=dict(row["physics"], peak_hand_force_n=force),
            )

        rows = [result(seed, 15) for seed in range(192, 201)]
        rows += [result(201, 15.001), result(209, 1, False)]
        summary = _summary(rows)
        self.assertEqual(summary["matrices"], 2)
        self.assertEqual(summary["matrices_solved"], 1)
        self.assertEqual(summary["missing"], 7)
        self.assertEqual(summary["success_peaks_n"], [15] * 9 + [15.001])
        self.assertEqual(
            summary["successes_at_or_below_n"], {"10": 0, "15": 9, "20": 10, "30": 10, "50": 10}
        )
        with self.assertRaisesRegex(ValueError, "precision"):
            _summary(rows + [row])

    @patch("lab.agents.ask")
    @patch("lab.keeper_camera.render", return_value=[b"camera"])
    def test_guard_interrupts_one_batch_then_returns_to_the_model(self, render, ask):
        source = json.loads(
            Path("docs/research/trials/keeper-astra-001/spring-latch-0129/episode.json").read_text()
        )
        command = source["trajectory"][0]["action"]
        ask.side_effect = [
            ({"skills": [], "joints": [command, command]}, "stub"),
            ({"skills": [], "joints": []}, "stub"),
        ]
        flags = [
            "--model",
            "codex/test",
            "--camera-only",
            "--interface",
            "servo",
            "--pad-monitor",
            "guard",
            "--renderer",
            "workshop",
            "--out",
            self.folder,
        ]
        for task, seed in (("relay-impact", 0), ("spring-latch", 9), ("marble-maze", 0)):
            self.cli("run", "--task", task, "--seeds", seed, *flags, expected=2)
            self.assertFalse(self.folder.exists())
        summary = json.loads(
            self.cli("run", "--task", "spring-latch", "--seeds", 145, *flags, "--json")
        )
        self.assertEqual(summary["interruptions"], 1)
        self.assertEqual(summary["pad_monitor"], "guard")
        _role, prompt, _, images = ask.call_args.args[1:]
        packet = json.loads(prompt)
        self.assertIn("Joint servo", packet["mode"])
        self.assertNotIn("waypoint_library", packet)
        self.assertEqual(len(packet["history"]), 1)
        self.assertEqual(packet["observation"]["remaining"], 11)
        self.assertEqual(packet["observation"]["pads"]["interruption"], "cover")
        self.assertNotIn("measurements", packet["observation"])
        self.assertEqual(images, [b"camera"])
        self.assertIn("Verified 1", self.cli("replay", self.folder))
        self.assertEqual(render.call_count, 2)
        manifest = self.folder / "run.json"
        manifest.write_text(
            json.dumps({**json.loads(manifest.read_text()), "pad_monitor": "report"})
        )
        self.cli("report", self.folder, expected=2)

    def test_covered_spring_latch_separates_reference_and_direct_control(self):
        basic = ["run", "--task", "spring-latch", "--seeds", "128", "--out", self.folder]
        actor = ["--model", "codex/test"]
        for flags in (
            ["--camera-only"],
            ["--interface", "servo"],
            ["--interface", "joints", "--camera-only"],
        ):
            with self.subTest(flags=flags):
                self.cli(*basic, *flags, *actor, expected=2)
                self.assertFalse(self.folder.exists())
        self.cli(*basic, "--policy", "reference")
        manifest = json.loads((self.folder / "run.json").read_text())
        self.assertEqual(manifest["interface"], "joints")
        self.assertIn("Verified 1", self.cli("replay", self.folder))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "run"

    def cli(self, *args, expected=0):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            status = main(list(map(str, args)))
        self.assertEqual(status, expected, err.getvalue())
        return out.getvalue()

    def evaluate(self, *args, expected=0):
        return self.cli(
            "run",
            "--task",
            "relay-impact",
            "--json",
            "--out",
            self.folder,
            *args,
            expected=expected,
        )

    def test_listing_and_lab_descriptions(self):
        listing = self.cli("list")
        for slug in TASKS:
            self.assertIn(slug, listing)
            description = self.cli("describe", slug)
            self.assertIn("Panda", description)
            self.assertIn("Level 3", description)

    def test_rated_joints_round_trip_and_manifest(self):
        result = json.loads(self.evaluate("--policy", "reference", "--rated-joints", "--level", 3))
        self.assertEqual(result["joint_profile"], RATED)
        self.assertIn("Verified 1", self.cli("replay", self.folder))
        case = self.folder / "relay-impact-0000"
        self.assertIn("Verified 1", self.cli("replay", case))
        f = case / "episode.json"
        row = json.loads(f.read_bytes())
        self.assertEqual(row.pop("joint_profile"), RATED)
        with self.assertRaisesRegex(ValueError, "mixed Panda"):
            _summary([row, dict(row, joint_profile=RATED, seed=1)])
        f.write_text(json.dumps(row))
        self.cli("report", self.folder, expected=2)
        self.cli("replay", case, expected=2)
        self.cli(
            "run", "--task", "marble-maze", "--rated-joints", "--policy", "reference", expected=2
        )

    def test_rated_interpolation_and_measured_contact_limit(self):
        def replay(source, profile):
            root = Path(__file__).resolve().parents[1] / "docs/research/trials"
            row = json.loads((root / source / "episode.json").read_bytes())
            return run(
                row["task"],
                row["seed"],
                row["level"],
                interface="servo",
                joint_profile=profile,
                actions=[s["action"] for s in row["trajectory"]],
            )

        rim = "bayonet-load-rim-001/bayonet-0081"
        old = replay(rim, None)
        rated = replay(rim, RATED)
        self.assertEqual(old["reason"], "success")
        self.assertEqual(rated["reason"], "success")
        self.assertAlmostEqual(rated["physics"]["seconds"] - old["physics"]["seconds"], 0.02)
        self.assertLess(rated["physics"]["peak_speed_ratio"], old["physics"]["peak_speed_ratio"])
        contact = replay("key-feel-servo-002/keyhole-track-0160", RATED)
        self.assertEqual(contact["reason"], "speed_limit")
        self.assertGreater(contact["physics"]["peak_speed_ratio"], 1)
        with self.assertRaisesRegex(ValueError, "Unknown Panda"):
            replay(rim, "unknown")

    def test_report_and_replay_validate_physical_outcomes(self):
        result = json.loads(self.evaluate("--policy", "reference", "--seeds", 0, 1, "--level", 2))
        self.assertEqual((result["episodes"], result["successes"], result["score"]), (2, 2, 100))
        self.assertTrue(result["privileged"])
        self.assertNotIn("pairs", result)
        self.assertEqual(result, json.loads(self.cli("report", self.folder, "--json")))
        self.assertIn("Verified 2", self.cli("replay", self.folder))
        episode = self.folder / "relay-impact-0001"
        self.assertIn("Verified 1", self.cli("replay", episode))
        saved = episode / "episode.json"
        row = json.loads(saved.read_text())
        row["final"]["measurements"]["blue_mm"][0] += 1
        saved.write_text(json.dumps(row))
        self.cli("replay", self.folder, expected=2)
        self.assertIn("Verified 1", self.cli("replay", self.folder, "--case", "relay-impact-0000"))
        self.evaluate("--policy", "reference", expected=2)

    @patch("reasoning_bench.live.LiveViewer")
    def test_live_joint_track_emits_numeric_motor_commands(self, viewer):
        self.evaluate("--policy", "reference", "--interface", "joints", "--live")
        row = json.loads((self.folder / "relay-impact-0000" / "episode.json").read_text())
        self.assertGreater(len(row["trajectory"]), 1)
        for stroke in row["trajectory"]:
            self.assertIsInstance(stroke["action"], list)
            self.assertEqual(len(stroke["action"]), 9)
        viewer.return_value.begin.assert_called_once()
        viewer.return_value.end.assert_called_once()
        viewer.return_value.close.assert_called_once()
        self.assertIn("Verified 1", self.cli("replay", self.folder))

    @patch("lab.agents.ask")
    def test_remote_calls_and_replay_are_separate(self, ask):
        ask.return_value = ({"skills": ["strike_260"], "joints": []}, "stub")
        summary = json.loads(
            self.evaluate("--model", "example/stub", "--images", "never", "--max-calls", 1)
        )
        self.assertEqual(summary["calls"], 1)
        self.assertFalse(summary["privileged"])
        self.assertIn("strike_260", self.cli("transcript", self.folder))
        record = json.loads((self.folder / "relay-impact-0000" / "episode.json").read_text())
        self.assertEqual(record["calls"][0]["response"]["skills"], ["strike_260"])
        self.cli("replay", self.folder)
        ask.assert_called_once()

    @patch("lab.agents.ask")
    def test_rejected_skill_in_joint_mode_never_moves_the_arm(self, ask):
        ask.return_value = ({"skills": ["strike_260"], "joints": []}, "stub")
        result = self.evaluate(
            "--model", "example/stub", "--interface", "joints", "--images", "never", expected=1
        )
        self.assertEqual(json.loads(result)["outcomes"], {"invalid_action": 1})
        self.cli("replay", self.folder)
        ask.assert_called_once()

    def test_standalone_generated_structure_uses_the_logged_blueprint(self):
        run("design", 0, 1, blueprint=example(0, 1), folder=self.folder, rgb=False)
        self.assertIn("Verified 1", self.cli("replay", self.folder))

    def test_trusted_local_policy_and_reset_per_seed(self):
        path = self.root / "policy.py"
        path.write_text("""
class Policy:
    def reset(self):
        self.used=False
    def act(self,obs):
        assert not self.used
        self.used=True
        assert 'model' not in obs and 'reference' not in obs
        assert 'rgb' not in obs
        obs['measurements']['target_mm'][0]=1234
        return 'strike_260'
""")
        summary = json.loads(self.evaluate("--policy", f"{path}:Policy", "--seeds", 0, 1))
        self.assertEqual(summary["calls"], 2)
        self.assertFalse(summary["privileged"])
        self.assertNotIn(str(path), (self.folder / "run.json").read_text())
        self.assertIn("Verified 2", self.cli("replay", self.folder))

    def test_reject_incompatible_conditions_before_start(self):
        for args in (
            ("--level", 4),
            ("--robot", "carriage"),
            ("--seeds", 0, 0),
            ("--split", "test"),
        ):
            with self.subTest(args=args):
                self.evaluate("--policy", "reference", *args, expected=2)
                self.assertFalse(self.folder.exists())
        self.cli(
            "run", "--task", "balance", "--interface", "joints", "--policy", "predict", expected=2
        )
