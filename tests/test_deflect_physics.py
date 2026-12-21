"""Contact phase, state reuse and jam classification on development data only."""

import unittest
from contextlib import ExitStack, closing

import numpy as np
from four_marbles.servo import FourServoTrial

from reasoning_bench.report import read_run
from tools.check_deflect_physics import (
    ARCHIVE,
    BITS,
    Trace,
    _longest_pair,
    divergence,
    fork,
    rebound,
    stream,
)


def local_motion(meta, case, row):
    """Run recorded controls on this platform's XML for the physics tests."""
    with closing(
        FourServoTrial(
            case.layout,
            arm=meta["arm"],
            wrist_sensors=meta["wrist_sensors"],
            pattern=case.paired_ball,
        )
    ) as trial:
        return dict(row, scene_sha256=trial.scene_hash)


class DeflectPhysicsTests(unittest.TestCase):
    def test_jam_needs_slow_balls_below_the_deck_and_direct_contact(self):
        centers = np.array([[0, 0], [60, 0], [0, 60], [60, 60]])
        pos = np.full((100, 4, 3), 100.0)
        pos[:, 0] = (-6, 0, 5.6)
        pos[:, 1] = (6, 0, 5.6)
        pair = np.zeros((100, 4), dtype=np.uint8)
        trace = {"pos": pos, "pair": pair}
        self.assertIsNone(_longest_pair(trace, centers))
        pair[:, 0] = 2
        pair[:, 1] = 1
        self.assertEqual(
            _longest_pair(trace, centers),
            {"pocket": 0, "balls": [0, 1], "from_ms": 0, "duration_ms": 100, "contact_bins": 100},
        )
        pos[50, 0, 2] = 6
        self.assertIsNone(_longest_pair(trace, centers))
        pos[:, 0, 2] = 5.6
        pos[:, :, 1] += np.arange(100)[:, None] * 0.02
        self.assertIsNone(_longest_pair(trace, centers))

    def test_divergence_uses_matching_times_and_the_same_marble(self):
        def empty(n):
            return {
                "pos": np.zeros((n, 4, 3)),
                "attitude": np.zeros((n, 2)),
                "hit": np.zeros((n, 4), dtype=np.uint8),
            }

        a, b = empty(400), empty(500)
        b["pos"][:, 3, 2] = 3
        b["pos"][400:, 1, 0] = 20
        self.assertIsNone(divergence(a, b)["first_0.1_mm_ms"])
        a["hit"][20, 3] = BITS["marble"]
        b["hit"][70, 3] = BITS["guard"]
        b["pos"][300:, 3, :2] = [0.08, -0.08]
        diff = divergence(a, b)
        self.assertEqual(diff["first_0.1_mm_ms"], 300)
        self.assertEqual(diff["ball"], 3)
        self.assertEqual(diff["contacts_last_250_ms"], [[], ["guard"]])
        self.assertIsNone(diff["first_1_mm_ms"])

    def test_trace_records_pre_step_position_and_legal_deck_contacts(self):
        meta, rows, cases = read_run(ARCHIVE)
        with ExitStack() as stack:
            row = local_motion(meta, cases[0], rows[0])
            with self.assertRaisesRegex(ValueError, "Different scene"):
                stream(stack, meta, cases[0], dict(row, scene_sha256="changed"), 1000)
            t = stream(stack, meta, cases[0], row, 1000)
            trace = Trace(t, 1)
            trace.integrate()
            np.testing.assert_allclose(
                trace.pos[0, :, :2], 1000 * np.asarray(cases[0].layout.marbles), atol=1e-5
            )
            self.assertTrue(np.all(trace.hit[0] == BITS["deck"]))
            self.assertTrue(np.all(trace.load[0] == 0))

    def test_guard_substeps_reduce_launch_phase_sensitivity(self):
        a, b = rebound(1000), rebound(125)
        local = rebound(125, local=True)
        self.assertGreater(a["normal_speed_span_mm_s"], 4)
        self.assertLess(b["normal_speed_span_mm_s"], 1.5)
        self.assertLess(local["normal_speed_span_mm_s"], 1.5)
        np.testing.assert_allclose(local["normal_speed_mm_s"], b["normal_speed_mm_s"], atol=0.1)
        self.assertLess(max(a["impulse_mns"]), min(b["impulse_mns"]))

    def test_refining_only_the_strike_changes_the_next_collision(self):
        meta, rows, cases = read_run(ARCHIVE)
        i = next(i for i, c in enumerate(cases) if c.id == "fd-0000-A")
        rows = fork(meta, cases[i], local_motion(meta, cases[i], rows[i]))
        coarse, fine = rows[0], rows[3]
        self.assertEqual(coarse["until_ms"], fine["until_ms"])
        self.assertEqual(fine["part"], "guard_3_back")
        self.assertGreater(fine["normal_impulse_mns"], coarse["normal_impulse_mns"])
        self.assertLess(fine["pair_ms"], coarse["pair_ms"])
        self.assertEqual(fine["ball_2_velocity_mm_s"], rows[-1]["ball_2_velocity_mm_s"])
