"""One physical placement, visual parity, matched hidden loads and release failures."""

import json
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from lab.cli import _summary, _verify
from lab.core import Trial
from lab.experiment import decision_request, run
from lab.scale_optics import ScaleLens
from lab.scale_transfer import build, condition, load_case

EVIDENCE = Path(__file__).parents[1] / "docs/research/trials"


def play(seed, commands, dt=0.002):
    return run("scale-transfer", seed, 3, actions=commands, dt=dt, interface="servo")


def recorded(seed):
    path = EVIDENCE / "scale-transfer-rgb-001" / f"scale-transfer-{seed:04}" / "episode.json"
    return [step["action"] for step in json.loads(path.read_bytes())["trajectory"]]


class ScaleTransferTests(unittest.TestCase):
    def test_blind_reset(self):
        def initial(seed):
            with closing(Trial(build(seed, 3))) as t:
                spec = json.loads(decision_request(t, [], "servo", [], camera_only=True)[1])
                self.assertNotIn("measurements", spec["observation"])
                self.assertNotIn("waypoint_library", spec)
                self.assertNotIn("reference is", spec["goal"])
                self.assertFalse(spec["available"])
                self.assertFalse(t.design.reference)
                self.assertAlmostEqual(t.dt, 0.001)
                self.assertTrue(t.design.rate_limited)
                _, mass, offset = load_case(seed)
                block = t.model.body("cube0")
                self.assertAlmostEqual(block.mass[0], mass / 1000)
                xy = offset if isinstance(offset, tuple) else (offset, 0)
                np.testing.assert_allclose(block.ipos[:2], np.array(xy) / 1000, atol=1e-14)
                lens = ScaleLens(t, "top", 8)
                return spec, lens.snapshot(t), lens.description(t)

        self.assertEqual(initial(0), initial(1))
        first = initial(16)
        for seed in range(17, 20):
            self.assertEqual(first, initial(seed))
        first = initial(80)
        for seed in range(81, 88):
            self.assertEqual(first, initial(seed))
        first = initial(144)
        for seed in range(145, 152):
            self.assertEqual(first, initial(seed))
        moved = initial(208)
        self.assertEqual(first[:2], moved[:2])
        self.assertTrue(first[2]["satin_weights"])
        self.assertNotEqual(first[2]["top"]["pos"], moved[2]["top"]["pos"])
        self.assertEqual(first[2]["objects"], moved[2]["objects"])
        self.assertIn("reference is 240", build(0, 2).prompt)
        with self.assertRaisesRegex(ValueError, "servo"):
            run("scale-transfer", 0, 3, interface="joints")
        with self.assertRaisesRegex(ValueError, "camera-only"):
            run("scale-transfer", 0, 3, interface="servo", model="agent")

    def test_crossed_masses_and_groups(self):
        for i in range(16, 48, 4):
            cases = [load_case(n) for n in range(i, i + 4)]
            self.assertEqual(cases, [load_case(n + 32) for n in range(i, i + 4)])
            self.assertEqual(len(set(cases)), 4)
            self.assertEqual(len({case[0] for case in cases}), 1)
            self.assertEqual(
                {case[1:] for case in cases}, {(m, x) for m in (120, 200) for x in (-7, 7)}
            )
        self.assertEqual(condition(80), "gimbal")
        self.assertEqual(condition(143), "gimbal")
        self.assertEqual(condition(144), "planar")
        self.assertEqual(condition(271), "planar")
        for bad in (-1, 0.5, True):
            with self.assertRaises(ValueError):
                condition(bad)
        row = play(16, [])
        rows = [dict(row, seed=i, success=True, reason="success") for i in range(16, 20)]
        self.assertEqual(_summary(rows)["score"], 100)
        self.assertEqual(_summary(rows[1:])["score"], 0)
        self.assertEqual(_summary(rows[:-1] + [dict(rows[-1], success=False)])["score"], 0)
        with self.assertRaisesRegex(ValueError, "separately"):
            _summary([row, dict(row, seed=48)])

    def test_roll_matters_and_requires_complete_groups(self):
        axes = {(0, -7), (0, 7), (-7, 0), (7, 0)}
        for group in range(80, 144, 8):
            cases = [load_case(n) for n in range(group, group + 8)]
            self.assertEqual(len({case[0] for case in cases}), 1)
            self.assertEqual(
                {case[1:] for case in cases}, {(m, d) for m in (120, 200) for d in axes}
            )
        row = play(80, [])
        rows = [dict(row, seed=i, success=True, reason="success") for i in range(80, 88)]
        scores = _summary(rows)
        self.assertEqual(scores["score"], 100)
        self.assertNotIn("pairs", scores)
        self.assertEqual(_summary(rows[1:])["score"], 0)
        self.assertEqual(_summary(rows[:-1] + [dict(rows[-1], success=False)])["score"], 0)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            _summary(rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "three Gimbal"):
            _verify(
                "missing",
                dict(row, model="test", camera_only=True, calls=[{"image_sha256": ["a", "b"]}]),
                None,
            )

    def test_yaw_probe_and_transverse_cross_replay(self):
        # Numeric targets only. Scene serialization and GPU pixels can differ on other platforms.
        path = EVIDENCE / "gimbal-probe-001/scale-transfer-0081/episode.json"
        record = json.loads(path.read_bytes())
        self.assertTrue(all(len(c["image_sha256"]) == 3 for c in record["calls"]))
        actions = [s["action"] for s in record["trajectory"]]
        a = play(81, actions)
        b = play(82, actions)
        self.assertTrue(a["success"])
        self.assertLessEqual(a["transfer"]["dwell_peak_roll_deg"], 0.75)
        self.assertGreater(a["transfer"]["transverse_mm"], 5)
        self.assertEqual(b["reason"], "unbalanced")
        self.assertGreater(abs(b["final"]["measurements"]["roll_deg"]), 4.9)
        self.assertEqual(a["pad_history"][6]["moment_y_nm"], b["pad_history"][6]["moment_y_nm"])
        self.assertLess(a["pad_history"][7]["moment_y_nm"] * b["pad_history"][7]["moment_y_nm"], 0)

    def test_planar_loads_and_scoring(self):
        for group in [*range(144, 208, 8), 272, 328, 144 + 128 * 101]:
            loads = [load_case(i) for i in range(group, group + 8)]
            self.assertEqual(loads, [load_case(i + 64) for i in range(group, group + 8)])
            fresh = [load_case(i + 128) for i in range(group, group + 8)]
            self.assertEqual(loads[0][0], fresh[0][0])
            self.assertNotEqual(set(loads), set(fresh))
            self.assertEqual(len({case[0] for case in loads}), 1)
            xs, ys = (set(axis) for axis in zip(*(case[2] for case in loads)))
            for axis in (xs, ys):
                self.assertEqual(len(axis), 2)
                self.assertTrue(-6 <= min(axis) <= -1.5 and 1.5 <= max(axis) <= 6)
            self.assertEqual(
                {case[1:] for case in loads},
                {(m, (x, y)) for m in (120, 200) for x in xs for y in ys},
            )
        base = play(144, [])
        rows = [dict(base, seed=i, success=True, reason="success") for i in range(144, 152)]
        self.assertEqual(_summary(rows)["score"], 100)
        self.assertEqual(_summary(rows[:-1])["score"], 0)
        self.assertEqual(_summary(rows + [dict(base, seed=208)])["score"], 50)
        with self.assertRaisesRegex(ValueError, "separately"):
            _summary(rows + [dict(base, seed=80)])
        self.assertEqual(build(144, 3).prompt, build(272, 3).prompt)
        self.assertEqual(build(144, 3).cameras, build(272, 3).cameras)

    def test_quadrant_inertia_and_joint_limits(self):
        # Sum four 25 x 25 x 50 mm boxes about the COM independently of the scene builder.
        with closing(Trial(build(144, 3))) as t:
            _, mass, offset = load_case(144)
            com = np.r_[offset, 0] / 1000
            inertia = np.zeros((3, 3))
            lengths = np.array([0.025, 0.025, 0.05])
            local = np.diag((lengths @ lengths - lengths**2) / 12)
            for i in (-1, 1):
                for j in (-1, 1):
                    fraction = (1 + i * com[0] / 0.0125) * (1 + j * com[1] / 0.0125) / 4
                    delta = np.array([i, j, 0]) * 0.0125 - com
                    shifted = local + (delta @ delta) * np.eye(3) - np.outer(delta, delta)
                    inertia += mass / 1000 * fraction * shifted
            cube = t.model.body("cube0")
            np.testing.assert_allclose(np.diag(cube.inertia), inertia, atol=1e-14)
            self.assertEqual(t.model.material("oak").reflectance[0], 0)
            pitch, roll = t.data.joint("pivot"), t.data.joint("roll")
            pitch.qvel[0] = roll.qvel[0] = 0
            for p, r, accepted in [(0.59, 0.44, True), (0.61, 0, False), (0, -0.46, False)]:
                pitch.qpos[0], roll.qpos[0] = np.deg2rad([p, r])
                self.assertEqual(t.success(), accepted)
            roll.qpos[0] = 0
            roll.qvel[0] = np.deg2rad(1.01)
            self.assertFalse(t.success())

    def test_planar_commands_across_camera_and_load_changes(self):
        path = EVIDENCE / "planar-probe-002/scale-transfer-0144/episode.json"
        commands = [s["action"] for s in json.loads(path.read_bytes())["trajectory"]]
        a = play(144, commands)
        self.assertTrue(a["success"])
        self.assertEqual(a["transfer"]["after_landing_ms"], 6000)
        self.assertEqual(a["transfer"]["dwell_ms"], 600)
        self.assertEqual(a["transfer"], play(208, commands)["transfer"])
        other_y = play(146, commands)
        other_x = play(149, commands)
        self.assertEqual(other_y["reason"], "unbalanced")
        self.assertEqual(other_x["reason"], "unbalanced")
        self.assertGreater(abs(other_y["final"]["measurements"]["roll_deg"]), 4)
        self.assertGreater(abs(other_x["final"]["measurements"]["angle_deg"]), 2)

    def test_terminal_hold_rejects_transient_and_ends_long_motion(self):
        root = EVIDENCE / "planar-audit-001"
        # A near miss can hover within tolerance for 600 ms and then drift out.
        transient = json.loads((root / "boundary.json").read_bytes())["cases"][0]
        long_command = json.loads((root / "deadline.json").read_bytes())
        for case, reason in [(transient, "unbalanced"), (long_command, "success")]:
            r = play(case["seed"], case["actions"])
            self.assertEqual(r["reason"], reason)
            self.assertEqual(r["transfer"]["after_landing_ms"], 6000)
            self.assertEqual(r["transfer"]["dwell_ms"], 600 if reason == "success" else 0)

    def test_full_lift_release_and_rest_at_two_steps(self):
        for seed, dt in [(0, 0.002), (1, 0.001)]:
            commands = recorded(seed)
            # Only initialization may ask the arm for a Cartesian solution.
            with (
                closing(Trial(build(seed, 3))) as t,
                patch.object(t.arm, "solve", side_effect=AssertionError),
            ):
                t.act(commands[0])
            r = play(seed, commands, dt)
            self.assertEqual(r["reason"], "success")
            self.assertFalse(r["physics"]["external"])
            self.assertLessEqual(r["physics"]["peak_speed_ratio"], 1)
            transfer = r["transfer"]
            self.assertTrue(transfer["lifted"])
            self.assertGreaterEqual(transfer["dwell_ms"], 600)
            self.assertGreater(transfer["flight_ms"], 0)
            self.assertLess(transfer["release_gap_mm"], 6)
            self.assertLess(transfer["peak_mat_20ms_n"], 5)
            self.assertGreater(transfer["mat_impulse_ns"], 0)
        r["transfer"]["dwell_ms"] = 0
        with self.assertRaisesRegex(ValueError, "transfer"):
            _verify("scale-transfer-0001", r, None)

    def test_reject_shortcuts(self):
        audit = json.loads((EVIDENCE / "scale-transfer-audit-001/mechanics.json").read_bytes())
        self.assertEqual(play(0, audit["dial"]["commands"])["reason"], "arm_collision")
        actions = recorded(0)
        early = [*actions[11][:7], 79, 300]
        self.assertEqual(play(0, actions[:12] + [early])["reason"], "release_gap")
        self.assertFalse(play(0, actions[:-1])["success"])
        for seed in (1, 18):
            self.assertFalse(play(seed, actions)["success"])

    def test_moment_contract(self):
        def readings(seed):
            with (
                patch("lab.experiment.picture", return_value=b"frame"),
                patch(
                    "lab.experiment.Image.open", return_value=np.zeros((1, 1, 3), dtype=np.uint8)
                ),
            ):

                class Probe:
                    def __init__(self):
                        self.actions = iter(recorded(0)[:7])

                    def act(self, obs):
                        self.obs = obs
                        return next(self.actions, "stop")

                actor = Probe()
                run(
                    "scale-transfer",
                    seed,
                    3,
                    interface="servo",
                    camera_only=True,
                    policy=actor,
                    model="probe",
                    calls=8,
                )
                self.assertNotIn("measurements", actor.obs)
                return actor.obs["pad_history"][-1]

        self.assertNotIn("moment_y_nm", readings(16))
        a, b = readings(48), readings(49)
        self.assertEqual(a["downward_n"], b["downward_n"])
        self.assertLess(a["moment_y_nm"] * b["moment_y_nm"], 0)
