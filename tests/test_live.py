"""Exercise live CLI runs against real simulation ticks without opening a window."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import call, patch

from reasoning_bench.cli import main


def short_policy(obs):
    return "U" if obs["step"] == 0 else "stop"


def failing_policy(obs):
    if obs["step"]:
        raise RuntimeError("test policy crashed")
    return "U"


@patch("reasoning_bench.live.LiveViewer")
class LiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def evaluate(self, folder, *flags, policy=short_policy, expected=0):
        args = [
            "run",
            "--robot",
            "carriage",
            "--policy",
            f"{__name__}:{policy.__name__}",
            "--out",
            str(folder),
            "--json",
            *flags,
        ]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            status = main(args)
        self.assertEqual(status, expected, err.getvalue())
        return err.getvalue()

    def test_viewer_receives_each_episode_without_changing_results(self, viewer_cls):
        headless, live = self.root / "headless", self.root / "live"
        self.evaluate(headless)
        viewer_cls.assert_not_called()

        viewer = viewer_cls.return_value
        times = {}

        def begin(case_id, index, trial):
            times[trial] = [trial.data.time]

        viewer.begin.side_effect = begin
        viewer.frame.side_effect = lambda trial: times[trial].append(trial.data.time)
        self.evaluate(live, "--live")
        manifest = json.loads((live / "run.json").read_text())
        viewer_cls.assert_called_once_with(manifest)
        viewer.close.assert_called_once_with()
        self.assertEqual(viewer.begin.call_count, 2)
        self.assertEqual(viewer.action.call_args_list, [call(1, "U"), call(1, "U")])
        self.assertEqual(viewer.end.call_count, 2)
        for i, case_id in enumerate(manifest["case_ids"]):
            started_id, index, trial = viewer.begin.call_args_list[i].args
            self.assertEqual((started_id, index), (case_id, i + 1))
            self.assertEqual(times[trial][0], 0)
            self.assertGreater(len(times[trial]), 2)
            self.assertEqual(times[trial], sorted(set(times[trial])))
            ended_trial, row = viewer.end.call_args_list[i].args
            self.assertIs(ended_trial, trial)
            self.assertEqual(row["id"], case_id)

        def episodes(folder):
            return [
                json.loads(line) for line in (folder / "episodes.jsonl").read_text().splitlines()
            ]

        rows = episodes(live)
        self.assertEqual([row["actions"] for row in rows], [["U"], ["U"]])
        self.assertEqual(rows, episodes(headless))
        self.assertEqual(
            json.loads((live / "summary.json").read_text()),
            json.loads((headless / "summary.json").read_text()),
        )

    def test_policy_error_closes_viewer(self, viewer_cls):
        err = self.evaluate(self.root, "--live", policy=failing_policy, expected=2)
        self.assertIn("test policy crashed", err)
        viewer_cls.return_value.frame.assert_called()
        viewer_cls.return_value.close.assert_called_once_with()
        self.assertFalse((self.root / "summary.json").exists())

    def test_frame_error_closes_viewer(self, viewer_cls):
        viewer_cls.return_value.frame.side_effect = RuntimeError("frame failed")
        err = self.evaluate(self.root, "--live", expected=2)
        self.assertIn("frame failed", err)
        viewer_cls.return_value.close.assert_called_once_with()
        self.assertFalse((self.root / "summary.json").exists())
