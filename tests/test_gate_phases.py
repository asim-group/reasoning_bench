"""Verify that the refinement clock leaves the control cadence unchanged."""

import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from reasoning_bench.report import read_run
from tools.check_gate_phases import audit, phase, schedule
from tools.check_turnstile import start


class GatePhaseTests(unittest.TestCase):
    def test_public_sampling_and_control_clocks(self):
        meta, rows, cases = read_run(Path("docs/research/trials/gate-astra-001"))
        with ExitStack() as stack:
            trial, gate = start(stack, meta, cases[0], rows[0])
            with self.assertRaises(ValueError), phase(trial, 400):
                pass
            for step, dt in enumerate((500, 1000, 250, 125)):
                with phase(trial, dt):
                    self.assertEqual(len(trial.wrenches), 10000 // dt)
                    with patch.object(gate, "advance", wraps=gate.advance) as integrate:
                        trial.step(rows[0]["actions"][step])
                        self.assertEqual(integrate.call_count, 50000 // dt)
                    self.assertAlmostEqual(trial.data.time, (step + 1) * 0.05)
                    self.assertTrue(np.isfinite(trial.wrenches).all())
                self.assertEqual(trial.model.opt.timestep, 0.001)
            self.assertIsNone(gate.first)

    def test_feedback_requires_matching_controller(self):
        root = Path("docs/research/trials")
        with self.assertRaisesRegex(ValueError, "bundled"):
            audit(root / "gate-inspect-astra-001", feedback=True)
        with self.assertRaisesRegex(ValueError, "continuation"):
            audit(root / "escape-001")
        self.assertEqual(set(schedule(True)), {(a, b) for a in [500, 1000] for b in [500, 1000]})
        self.assertIn((1000, 125), schedule(False))
