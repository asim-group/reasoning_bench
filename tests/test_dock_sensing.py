"""Reproduce the robot's braking choice using only the archived public inputs."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from tools.check_dock_sensing import Registered, load_probes, reconstruct

TRIALS = Path(__file__).resolve().parents[1] / "docs/research/trials"


class SensingTests(unittest.TestCase):
    def test_registered_decisions_and_crossed_exposures(self):
        for task in ("pendulum-shift-reg-001", "pendulum-shift-cycles-001"):
            probes = load_probes(TRIALS / task)
            for seed, (row, frame, pads) in probes.items():
                with self.subTest(task=task, seed=seed):
                    self.assertTrue(all(v == round(v, 1) for v in pads))
                    actions = reconstruct(Registered(), row["prompt"], frame, pads)
                    self.assertEqual(actions, [r["action"] for r in row["trajectory"]])
                    other = reconstruct(Registered(), row["prompt"], probes[seed ^ 1][1], pads)
                    self.assertEqual(actions[:3], other[:3])
                    self.assertNotEqual(actions[3], other[3])

    def test_reject_corrupt_probe_and_missing_twin(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run"
            shutil.copytree(TRIALS / "pendulum-shift-cycles-001", path)
            manifest = path / "run.json"
            meta = json.loads(manifest.read_bytes())
            (path / meta["case_ids"][0] / "observation-3-1.png").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Probe or protocol mismatch"):
                load_probes(path)
            meta["seeds"].pop()
            manifest.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "complete displaced camera pairs"):
                load_probes(path)
