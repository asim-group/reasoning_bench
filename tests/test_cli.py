"""Headless end-to-end checks for the CLI, policy boundary and physical replay."""

import io
import json
import shlex
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from reasoning_bench.cli import main
from reasoning_bench.robots import episode_identity
from reasoning_bench.runner import run

URDF = Path(__file__).resolve().parents[1] / "examples" / "cartesian.urdf"


def invalid(obs):
    return "UD" if obs["track"] == "discrete" else [0.0, float("nan"), 0.0]


def short_policy(obs):
    if obs["step"]:
        return "stop"
    if obs["task"] == "marble-maze":
        return [1.0, 1.0, -1.0, -1.0, 0.0]
    if obs["task"] == "blind-keys":
        return "tap 0"
    return "U"


def rows(folder):
    return [json.loads(line) for line in (folder / "episodes.jsonl").read_text().splitlines()]


class CliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, expected=0):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            status = main(list(map(str, args)))
        self.assertEqual(status, expected, err.getvalue())
        return out.getvalue()

    def evaluate(self, folder, *flags, policy=f"{__name__}:short_policy"):
        output = self.cli("run", "--policy", policy, "--json", "--out", folder, *flags)
        result = json.loads(output)
        self.assertEqual(json.loads(self.cli("report", folder, "--json")), result)
        return result

    def test_contact_stop_explains_the_physical_limit_in_the_terminal(self):
        run = URDF.parent / "smolvla/recordings/linked/wx250s-discrete"
        output = self.cli("report", run)
        self.assertIn("2 contact_limit", output)
        self.assertIn("20 N normal force or 0.5 mm penetration", output)
        self.assertIn("22.82 N", output)
        self.assertEqual(json.loads(self.cli("report", run, "--json"))["score"], 0)

    def test_custom_urdf_is_embedded_and_replayable_after_source_removal(self):
        folder = self.root / "custom"
        with tempfile.TemporaryDirectory() as source:
            path = Path(source) / "original.urdf"
            path.write_bytes(URDF.read_bytes())
            result = self.evaluate(
                folder,
                "--urdf",
                path,
                "--base-link",
                "base",
                "--ee-link",
                "flange",
                "--home=-0.001,0,0",
            )
        self.assertFalse(path.exists())
        self.assertEqual(result["robot"], "urdf")
        manifest = (folder / "run.json").read_text()
        self.assertNotIn(str(path), manifest)
        self.assertEqual(json.loads(manifest)["arm"]["home"], [-0.001, 0, 0])
        self.assertEqual({row["robot_sha256"] for row in rows(folder)}, {result["robot_sha256"]})
        self.cli("replay", folder)
        changed = json.loads(manifest)
        changed["arm"]["home"][0] = 0.0
        (folder / "run.json").write_text(json.dumps(changed))
        self.cli("replay", folder, expected=2)

    def test_task_specific_defaults_and_preset_validation(self):
        listing = self.cli("robots")
        for task, setup in (
            ("linked-mazes", "wx250s arm"),
            ("marble-maze", "so101 pair with passive pitch"),
            ("blind-keys", "panda arm"),
        ):
            self.assertIn(setup, listing)
            self.assertIn(f"with {setup}", self.cli("describe", task))
        self.assertEqual(episode_identity({"version": "0.1.0"})["robot"], "carriage")
        self.assertIn("marble-maze", self.cli("list"))
        folder = self.root / "marble"
        result = self.evaluate(folder, "--task", "marble-maze")
        self.assertEqual((result["robot"], result["track"]), ("urdf", "continuous"))
        self.assertEqual(result["mean_actions"], 1)
        self.assertEqual(result["sensors"], "none")
        self.cli("replay", folder)
        manifest = folder / "run.json"
        config = json.loads(manifest.read_text())
        self.assertEqual(config["arm"]["native"], "so101")
        self.assertEqual(config["arm"]["pairing"], "identical")
        self.assertIs(config["arm"]["passive_pitch"], True)
        config["arm"]["joints"][0]["axis"][0] = True
        manifest.write_text(json.dumps(config))
        self.cli("report", folder, expected=2)
        explicit = self.evaluate(self.root / "ref", "--task", "marble-maze", "--robot", "carriage")
        self.assertEqual(explicit["robot"], "carriage")

    def test_python_defaults_and_aliases_match_explicit_cli_robots(self):
        for task, name in (
            ("linked-mazes", "wx250s"),
            ("marble-maze", "so101"),
            ("blind-keys", "panda"),
        ):
            with self.subTest(task=task):
                explicit = self.root / name
                self.evaluate(explicit, "--task", task, "--robot", name)
                named = json.loads((explicit / "run.json").read_text())
                for robot in (None, name):
                    folder = self.root / task / (robot or "default")
                    run(
                        out=folder,
                        task=task,
                        robot=robot,
                        policy=f"{__name__}:short_policy",
                        progress=False,
                    )
                    actual = json.loads((folder / "run.json").read_text())
                    for field in ("robot", "arm", "robot_sha256"):
                        self.assertEqual(actual[field], named[field])
                    self.assertEqual(rows(folder), rows(explicit))

    def test_occlusion_enables_rgb_and_cannot_be_relabeled(self):
        for task, mode, camera in (
            ("linked-mazes", "hard", "linked_mazes.sim.Trial.image"),
            ("marble-maze", "simple", "marble_maze.control.MarbleTrial.image"),
            ("marble-maze", "partial", "marble_maze.control.MarbleTrial.image"),
            ("marble-maze", "medium", "marble_maze.control.MarbleTrial.image"),
            ("marble-maze", "hard", "marble_maze.control.MarbleTrial.image"),
        ):
            with self.subTest(task=task, mode=mode):
                folder = self.root / task / mode
                with patch(camera, autospec=True) as image:
                    result = self.evaluate(folder, "--task", task, "--occlusion", mode)
                    image.assert_called()
                self.assertTrue(result["rgb"])
                self.assertEqual(result["occlusion"], mode)
                self.assertEqual(result["mean_actions"], 1)
                self.cli("replay", folder)
                log = folder / "episodes.jsonl"
                log.write_text(log.read_text().replace(f'"{mode}"', '"none"'))
                self.cli("report", folder, expected=2)
                # Even consistent labels cannot change the recorded scene hash.
                for name in ("run.json", "summary.json"):
                    path = folder / name
                    data = json.loads(path.read_text())
                    data["occlusion"] = "none"
                    path.write_text(json.dumps(data))
                self.cli("replay", folder, expected=2)

    def test_blind_keys_channels_and_scores(self):
        self.assertIn("--sensors", self.cli("describe", "blind-keys"))
        folder = self.root / "sense"
        result = self.evaluate(folder, "--task", "blind-keys", policy="sense")
        self.assertEqual(result["robot"], "panda")
        self.assertEqual(result["sensors"], "both")
        self.assertFalse(result["privileged"])
        self.assertEqual(result["mean_probes"], 6)
        self.assertEqual(
            result["mean_correct_prefix"], sum(r["correct_prefix"] for r in rows(folder)) / 2
        )
        self.assertNotIn("blocked_actions", result)
        self.cli("replay", folder)
        for channel in ("audio", "touch", "none"):
            result = self.evaluate(
                self.root / channel, "--task", "blind-keys", "--sensors", channel
            )
            self.assertEqual(result["sensors"], channel)
            self.assertEqual(result["mean_probes"], 1)
        manifest = folder / "run.json"
        data = json.loads(manifest.read_text())
        data["sensors"] = "none"
        manifest.write_text(json.dumps(data))
        self.cli("replay", folder, expected=2)

    def test_incompatible_settings_fail_before_running(self):
        for flags in (
            ("--robot", "urdf"),
            ("--robot", "carriage", "--urdf", URDF),
            ("--robot", "panda", "--home=0,0"),
            ("--robot", "wx250s", "--task", "blind-keys"),
            ("--ee-link", "tip"),
            ("--urdf", URDF, "--home=nan,0,0"),
            ("--urdf", URDF, "--home=0,0"),
            ("--task", "marble-maze", "--track", "discrete"),
            ("--task", "linked-mazes", "--occlusion", "simple"),
            ("--task", "linked-mazes", "--occlusion", "medium"),
            ("--task", "blind-keys", "--occlusion", "simple"),
            ("--task", "blind-keys", "--occlusion", "medium"),
            ("--task", "blind-keys", "--occlusion", "hard"),
            ("--task", "blind-keys", "--track", "continuous"),
            ("--sensors", "audio"),
        ):
            with self.subTest(flags=flags):
                self.cli(
                    "run", "--policy", "oracle", *flags, "--out", self.root / "bad", expected=2
                )
        for task, policy in (
            ("linked-mazes", "sense"),
            ("blind-keys", "probe"),
            ("marble-maze", "greedy"),
        ):
            self.cli(
                "run", "--task", task, "--policy", policy, "--out", self.root / "bad", expected=2
            )
        self.assertFalse((self.root / "bad" / "episodes.jsonl").exists())

    def test_malformed_logs_are_rejected(self):
        folder = self.root / "logs"
        self.evaluate(folder)
        log = folder / "episodes.jsonl"
        valid = log.read_text()
        for bad in (
            valid.replace('{"id":', '{"id":"duplicate","id":', 1),
            valid.replace('"success": false', '"success": 0', 1),
            valid.replace('"actions": ["U"]', '"actions": ["bad"]', 1),
            valid.replace('"peak_force_n": 0.0', '"peak_force_n": NaN', 1),
        ):
            self.assertNotEqual(bad, valid)
            log.write_text(bad)
            self.cli("report", folder, expected=2)
            self.cli("replay", folder, expected=2)

    def test_custom_prompt_and_worker_parity(self):
        prompt = self.root / "goal.txt"
        prompt.write_text("Test the left boundary.\nThen stop.\n", encoding="utf-8")
        policy = self.root / "probe.py"
        policy.write_text(
            """import json, sys
def act(obs):
    with open(__file__ + ".log", "a", encoding="utf-8") as log:
        print(json.dumps(obs), file=log)
    return "<" if obs["step"] == 0 else "stop"

if __name__ == "__main__":
    for line in sys.stdin:
        req = json.loads(line)
        reply = {"ok": True} if req["op"] == "reset" else {"action": act(req["obs"])}
        print(json.dumps(reply), flush=True)
"""
        )
        command = "exec:" + shlex.join([sys.executable, "-u", str(policy)])
        for i, spec in enumerate((f"{policy}:act", command)):
            folder = self.root / str(i)
            self.cli("run", "--policy", spec, "--prompt-file", prompt, "--out", folder)
            config = json.loads((folder / "run.json").read_text())
            self.assertFalse(config["canonical_prompt"])
            self.assertFalse(config["privileged"])
            config["prompt"] = "Changed after the run."
            (folder / "run.json").write_text(json.dumps(config))
            self.cli("report", folder, expected=2)
        self.assertEqual(rows(self.root / "0"), rows(self.root / "1"))
        observations = [
            json.loads(s) for s in policy.with_suffix(".py.log").read_text().splitlines()
        ]
        self.assertEqual(len(observations), 8)
        self.assertEqual(observations[:4], observations[4:])
        self.assertEqual(observations[:2], observations[2:4])
        common = {"task", "track", "prompt", "instructions", "step", "remaining", "proprio"}
        for i, obs in enumerate(observations):
            self.assertEqual(set(obs), common | {"state", "moved", "robot"})
            self.assertEqual(set(obs["robot"]), {"name", "joint_names", "qpos", "qvel"})
            self.assertEqual(obs["robot"]["name"], "urdf")
            self.assertEqual(
                obs["robot"]["joint_names"],
                ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"],
            )
            for key in ("qpos", "qvel"):
                self.assertEqual(len(obs["robot"][key]), 6)
            self.assertEqual(obs["prompt"], prompt.read_text())
            self.assertEqual(obs["step"], i % 2)
            self.assertIs(obs["moved"], False if i % 2 else None)

    def test_invalid_actions_are_scored_without_applying_them(self):
        for track in ("discrete", "continuous"):
            with self.subTest(track=track):
                folder = self.root / track
                output = self.cli(
                    "run",
                    "--track",
                    track,
                    "--policy",
                    f"{__name__}:invalid",
                    "--out",
                    folder,
                    "--json",
                    expected=1,
                )
                self.assertEqual(json.loads(output)["outcomes"], {"invalid_action": 2})
                self.assertEqual([r["actions"] for r in rows(folder)], [[], []])
                self.cli("replay", folder)

    def test_both_variants_required_and_replay_checks_actions(self):
        folder = self.root / "oracle"
        summary = json.loads(self.cli("run", "--policy", "oracle", "--out", folder, "--json"))
        self.assertEqual(summary["robot"], "urdf")
        arm = json.loads((folder / "run.json").read_text())["arm"]
        self.assertEqual(arm["native"], "wx250s")
        self.assertNotIn("pairing", arm)
        self.assertNotIn("passive_pitch", arm)
        self.assertEqual(
            (summary["successes"], summary["pairs_solved"], summary["score"]), (2, 1, 100)
        )
        self.assertEqual(json.loads(self.cli("report", folder, "--json")), summary)
        self.cli("replay", folder)
        # A fixed recording solves its source maze but cannot solve the paired variant.
        original = rows(folder)
        policy = self.root / "fixed.py"
        policy.write_text(
            f"actions = {original[0]['actions']!r} + ['stop']\n"
            "def act(obs): return actions[obs['step']]\n"
        )
        result = json.loads(
            self.cli("run", "--policy", f"{policy}:act", "--out", self.root / "fixed", "--json")
        )
        self.assertEqual((result["successes"], result["pairs_solved"], result["score"]), (1, 0, 0))
        original[0]["actions"][0] = "<"
        (folder / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in original))
        self.cli("replay", folder, expected=2)

    def test_incomplete_or_duplicate_cases_cannot_be_scored(self):
        folder = self.root / "run"
        self.cli("run", "--policy", "oracle", "--seeds", "0", "0", "--out", folder, expected=2)
        self.cli("run", "--policy", f"{__name__}:invalid", "--out", folder, expected=1)
        path = folder / "episodes.jsonl"
        first = path.read_text().splitlines()[0] + "\n"
        for data in (first, first * 2):
            path.write_text(data)
            self.cli("report", folder, expected=2)
            self.cli("replay", folder, expected=2)
