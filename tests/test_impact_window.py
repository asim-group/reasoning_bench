"""Deflect geometry, detector cadence and an isolated physical impact sweep.

Run python -m unittest tests.test_impact_window for the entire check or
python -m tests.test_impact_window to print the 19-phase sweep on its own.
"""

import json
import unittest
from contextlib import closing
from itertools import combinations
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from four_marbles.guards import guards
from four_marbles.inertia import set_inertias
from four_marbles.servo import FourServoTrial
from four_marbles.stagger import deflect, shallow

from reasoning_bench.impact_window import WINDOW_MS, ImpactWindow
from reasoning_bench.robots import select_robot
from tools.check_deflect_physics import rebound
from tools.check_four_rolling import fixture


def _stationary():
    layout = deflect(0)[0]
    m, d, surface = fixture(layout, "union", 1)
    set_inertias(m, "diagonal")
    trial = SimpleNamespace(
        model=m, board=m.body("carriage").id, guarded=True, local=d.qpos.reshape(4, 7)[:, :3]
    )
    return trial, d, surface


def phase_sweep():
    """Match the audit's launch conditions, driving substeps with the real detector."""
    trial, d, surface = _stationary()
    m = trial.model
    _, p, n, t = next(g for g in guards(deflect(0)[0]) if g[0] == 3)
    bumper = m.geom("guard_3_back").id
    marble = m.geom("marble_2").id
    v = np.array([0.08264, 0.0044])
    speeds = []
    spans = []
    for offset in np.arange(19) / 19:
        m.opt.timestep = 0.001
        mj.mj_resetData(m, d)
        pos = trial.local
        pos[2] = [*((p - 31 * n - 15 * t) / 1000 - (0.010 + offset * 0.001) * v), 0.006]
        surface.select(pos)
        mj.mj_step(m, d, nstep=30)
        vel = d.qvel.reshape(4, 6)
        vel[2, :2] = v
        vel[2, 3:5] = [-v[1] / 0.006, v[0] / 0.006]
        detector = ImpactWindow(trial)
        first = hit = None
        for ms in range(35):
            fine = detector.sample(trial)
            if first is None and fine:
                first = ms
            steps = 8 if fine else 1
            m.opt.timestep = 0.001 / steps
            for _ in range(steps):
                surface.select(pos)
                mj.mj_step(m, d)
                if hit is None and any(bumper in c.geom and marble in c.geom for c in d.contact):
                    hit = ms
        if d.warning.number.any() or not (first is not None and hit is not None and first < hit):
            raise ValueError(f"Missed the onset at phase {offset}")
        spans.append(detector.refined_ms)
        speeds.append(float(-1000 * vel[2, :2] @ n))
    return {
        "phases": len(spans),
        "refined_ms": [min(spans), max(spans)],
        "normal_speed_mm_s": [round(x, 5) for x in (min(speeds), max(speeds))],
        "normal_speed_span_mm_s": round(float(np.ptp(speeds)), 5),
    }


class ImpactWindowTests(unittest.TestCase):
    def test_deflect_only_and_read_only(self):
        _, arm = select_robot("so101", task="four-marbles")
        with closing(FourServoTrial(shallow(0)[0], arm=arm)) as t, self.assertRaises(ValueError):
            ImpactWindow(t)
        with closing(FourServoTrial(deflect(0)[0], arm=arm)) as t:
            d, m = t.data, t.model
            original = [
                a.copy()
                for a in (d.qpos, d.qvel, d.ctrl, t.local, m.geom_contype, m.geom_conaffinity)
            ]
            window = ImpactWindow(t)
            for _ in range(40):
                self.assertIs(window.sample(t), False)
            self.assertEqual((window.samples, window.refined_ms, window.triggers), (40, 0, 0))
            for a, b in zip(
                original,
                (d.qpos, d.qvel, d.ctrl, t.local, m.geom_contype, m.geom_conaffinity),
                strict=True,
            ):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(m.opt.timestep, 0.001)
            self.assertEqual(d.time, 0.0)

    def test_all_46_gaps_match_mujoco_on_a_tilted_tray(self):
        _, arm = select_robot("so101", task="four-marbles")
        layout = deflect(0)[0]
        with closing(FourServoTrial(layout, arm=arm)) as trial:
            m, d = trial.model, trial.data
            w = ImpactWindow(trial)
            boxes = [
                i
                for prefix in ("guard_", "wall_")
                for i in range(m.ngeom)
                if m.geom(i).name.startswith(prefix)
            ]
            balls = [m.geom(f"marble_{i}").id for i in range(4)]
            pairs = [(b, g) for b in balls for g in boxes] + list(combinations(balls, 2))
            _, p, n, t = next(g for g in guards(layout) if g[0] == 3)
            # One close to a rail, one close to the backplate corner, one
            # close to its face and one slightly above the rolling plane.
            xyz = (
                np.array(
                    [
                        [100.3, 1, 6],
                        [*(p - 29.4 * n + 27.4 * t), 6],
                        [*(p - 31.1 * n), 6],
                        [0, 0, 8],
                    ]
                )
                * 0.001
            )
            q = d.qpos
            q[:3] = [0.001, -0.002, 0.058]
            mj.mju_euler2Quat(q[3:7], np.array([-0.05, 0.07, 0.02]), "xyz")
            rotation = np.empty(9)
            mj.mju_quat2Mat(rotation, q[3:7])
            q[7:35].reshape(4, 7)[:, :3] = q[:3] + xyz @ rotation.reshape(3, 3).T
            mj.mj_fwdPosition(m, d)
            expected = [mj.mj_geomDistance(m, d, a, b, 1, None) for a, b in pairs]
            self.assertEqual(len(expected), 46)
            np.testing.assert_allclose(w._distances(trial._local()), expected, atol=1e-10, rtol=0)

    def test_rail_lookahead_and_rest(self):
        t, _, _ = _stationary()
        t.local[0] = [0.09985, 0, 0.006]
        w = ImpactWindow(t)
        t.local[0, 0] = 0.1001  # 0.4 mm gap and 0.25 mm travel in a millisecond
        self.assertIs(w.sample(t), True)
        t.local[0, 0] = 0.10035
        self.assertTrue(all(w.sample(t) for _ in range(15)))
        self.assertIs(w.sample(t), False)
        self.assertEqual((w.triggers, w.refined_ms), (1, 16))
        t.local[0, 0] += 0.00001
        self.assertIs(w.sample(t), False)
        t.local[0, 0] -= 0.00009
        self.assertIs(w.sample(t), False)

    def test_guard_corner_and_followup_pair_extend_one_window(self):
        trial, _, _ = _stationary()
        _, p, n, t = next(g for g in guards(deflect(0)[0]) if g[0] == 3)
        corner = p - 25 * n + 23 * t
        xyz = trial.local
        xyz[0] = [0, -0.030, 0.006]
        xyz[1] = [0, -0.0176, 0.006]
        xyz[2, :2] = (corner + 5.8 * (t - n)) / 1000
        w = ImpactWindow(trial)
        xyz[2, :2] = (corner + 5.5 * (t - n)) / 1000
        self.assertFalse(w.sample(trial))
        xyz[2, :2] = (corner + 4.33 * (t - n)) / 1000
        self.assertTrue(all(w.sample(trial) for _ in range(8)))
        xyz[1, 1] -= 0.0003
        self.assertTrue(all(w.sample(trial) for _ in range(16)))
        self.assertFalse(w.sample(trial))
        self.assertEqual((w.refined_ms, w.triggers), (24, 2))

    def test_ball_separation_includes_height(self):
        t, _, _ = _stationary()
        t.local[:2] = [[0, -0.030, 0.006], [0, -0.0176, 0.011]]
        w = ImpactWindow(t)
        t.local[1, 1] -= 0.00025
        self.assertFalse(w.sample(t))
        t.local[1, 2] = 0.006
        self.assertTrue(w.sample(t))

    def test_static_backplate_sweep(self):
        observed = phase_sweep()
        self.assertEqual(observed["phases"], 19)
        self.assertEqual(observed["refined_ms"], [WINDOW_MS, WINDOW_MS])
        self.assertLess(observed["normal_speed_span_mm_s"], 1.5)
        np.testing.assert_allclose(
            observed["normal_speed_mm_s"], rebound(125)["normal_speed_mm_s"], atol=0.1
        )


if __name__ == "__main__":
    print(json.dumps(phase_sweep(), indent=2))
