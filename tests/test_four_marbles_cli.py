"""Check the public Four Marbles observations, paired arms and replay."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from reasoning_bench.cli import main
from reasoning_bench.protocol import FOUR_MARBLES, TASKS
from reasoning_bench.runner import run

SO101 = Path(__file__).resolve().parents[1] / "examples/arms/so101.urdf"


def pickup(obs):
    return "stop" if obs["step"] else [1, 1, -1, -1, 0]


class FourMarblesCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, expected=0):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            status = main(list(map(str, args)))
        self.assertEqual(status, expected, err.getvalue())
        return out.getvalue()

    def test_precision_receives_only_public_observations(self):
        spec = TASKS[FOUR_MARBLES]
        self.assertEqual([len(spec.suites[s]) for s in ("smoke", "dev", "test")], [1, 10, 30])
        self.assertIn("--policy precision", self.cli("describe", FOUR_MARBLES))
        with patch("four_marbles.predict.FourMarblesPolicy") as controller:
            act = controller.return_value.act
            act.side_effect = pickup
            result = run(out=self.root, task=FOUR_MARBLES, policy="precision", progress=False)
            self.assertEqual(controller.call_count, 2)
            controller.assert_called_with()
            self.assertEqual(act.call_count, 4)
            for call in act.call_args_list:
                obs = call.args[0]
                self.assertEqual(obs["remaining"], 1200 - obs["step"])
                self.assertEqual([len(row) for row in obs["marbles"]], [4] * 4)
                self.assertEqual([len(row) for row in obs["pockets"]], [2] * 4)
                self.assertEqual(obs["occupied"], [False] * 4)
                self.assertEqual(len(obs["proprio"]), 7)
                self.assertEqual(len(obs["grips"]), 2)
                self.assertEqual(len(obs["wrist_load_n"]), 2)
                self.assertEqual(len(obs["robot"]["qpos"]), 10)
                self.assertTrue(
                    {"id", "variant", "seed", "layout", "marble", "rgb"}.isdisjoint(obs)
                )
        self.assertFalse(result["privileged"])
        self.assertEqual(result["track"], "continuous")
        self.assertEqual(result["mean_seated"], 0)
        self.assertEqual(result["mean_best_seated"], 0)
        self.assertNotIn("maze", result)
        report = self.cli("report", self.root)
        self.assertIn("Mean seated at end 0/4", report)
        self.assertEqual(json.loads(self.cli("report", self.root, "--json")), result)
        self.assertIn("Verified 2", self.cli("replay", self.root))
        log = self.root / "episodes.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        for change in (
            {"seated": True},
            {"best_seated": 5},
            {"seated": 2, "best_seated": 1},
            {"success": True, "reason": "success"},
            {"actions": [[1, 1, -1]]},
        ):
            altered = [{**rows[0], **change}, rows[1]]
            log.write_text("".join(json.dumps(row) + "\n" for row in altered))
            self.cli("report", self.root, expected=2)

    def test_custom_urdf_and_replay(self):
        flags = ["--task", FOUR_MARBLES, "--pairing", "identical", "--passive-pitch"]
        self.assertIn("29/29", self.cli("inspect-urdf", SO101, *flags))
        self.cli(
            "run",
            *flags,
            "--urdf",
            SO101,
            "--policy",
            f"{__name__}:pickup",
            "--seeds",
            12,
            "--out",
            self.root,
        )
        record = json.loads((self.root / "run.json").read_text())
        self.assertEqual(record["arm"]["native"], "so101")
        self.assertEqual(record["arm"]["pairing"], "identical")
        self.assertTrue(record["arm"]["passive_pitch"])
        self.assertEqual(set(record["case_ids"]), {"fm-0012-A", "fm-0012-B"})
        self.cli("replay", self.root, "--case", "fm-0012-A")

    def test_task_specific_options(self):
        for options in (
            {"policy": "oracle"},
            {"maze": "precision"},
            {"occlusion": "partial"},
            {"level": 1},
            {"camera_only": True},
            {"track": "discrete"},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                run(out=self.root, task=FOUR_MARBLES, **{"policy": "precision", **options})
        self.assertFalse(list(self.root.iterdir()))
