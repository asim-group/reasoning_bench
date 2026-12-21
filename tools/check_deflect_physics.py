"""Trace recorded Deflect contacts and identify the first divergent ball.

    python -m tools.check_deflect_physics --out runs/deflect-contacts.json

Frozen motion sensitivity only. Simulation starts from reset with identical
increment streams at 1 ms and 0.5 ms. The command clock, servo setpoints,
wrist windows and scoring cadence remain unchanged. No RGB or new decisions.
"""

import argparse
import hashlib
import itertools
import json
from contextlib import ExitStack
from copy import copy
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from reasoning_bench.report import read_run
from tools.check_four_feedback import stream
from tools.check_gate_phases import phase

ARCHIVE = Path("docs/research/trials/four-deflect-stalled-001")
BITS = {"deck": 1, "socket": 2, "guard": 4, "wall": 8, "marble": 16}


class Trace:
    """Measure contacts active during integration, before mj_forward replaces them."""

    def __init__(self, t, budget):
        self.t = t
        self.advance = t._integrate
        m = t.model
        self.balls = [m.geom(f"marble_{i}").id for i in range(4)]
        self.index = {g: i for i, g in enumerate(self.balls)}
        self.names = [m.geom(i).name for i in range(m.ngeom)]
        self.codes = [BITS.get(name.split("_")[0], 0) for name in self.names]
        self.force = np.empty(6)
        self.pos = np.zeros((budget, 4, 3))
        self.attitude = np.zeros((budget, 2))
        self.hit = np.zeros((budget, 4), dtype=np.uint8)
        self.pair = np.zeros((budget, 4), dtype=np.uint8)
        self.load = np.zeros((budget, 4))
        self.depth = np.zeros((budget, 4))
        self.steps = 0
        self.count = 1

    def integrate(self):
        self.advance()
        m, d = self.t.model, self.t.data
        tick = self.steps // self.count
        if self.steps % self.count == 0:
            rotation = d.xmat[self.t.board].reshape(3, 3)
            self.pos[tick] = 1000 * (d.geom_xpos[self.balls] - d.xpos[self.t.board]) @ rotation
            self.attitude[tick] = rotation[2, :2]
        self.steps += 1
        for k, contact in enumerate(d.contact):
            a, b = contact.geom
            if b in self.index:
                a, b = b, a
            if a not in self.index:
                continue
            ball = self.index[a]
            self.hit[tick, ball] |= self.codes[b]
            if b in self.index:
                other = self.index[b]
                self.hit[tick, other] |= self.codes[a]
                self.pair[tick, ball] |= 1 << other
                self.pair[tick, other] |= 1 << ball
            mj.mj_contactForce(m, d, k, self.force)
            self.depth[tick, ball] = max(self.depth[tick, ball], -1000 * contact.dist)
            if self.codes[b] != BITS["deck"]:
                self.load[tick, ball] = max(self.load[tick, ball], self.force[0])

    def report(self):
        n = self.steps // self.count
        return {
            key: getattr(self, key)[:n]
            for key in ("pos", "attitude", "hit", "pair", "load", "depth")
        }


def replay(meta, case, row, us):
    if case.seed not in (0, 1, 2) or not case.layout.guarded or not case.paired_ball:
        raise ValueError("Use paired development captures for Deflect seeds 0 to 2")
    with ExitStack() as stack:
        trial = stream(stack, meta, case, row, 1000)
        trace = Trace(trial, len(row["actions"]) * 50)
        trace.count = 1000 // us
        stack.enter_context(patch.object(trial, "_integrate", trace.integrate))
        stack.enter_context(phase(trial, us))
        for action in row["actions"]:
            trial.step(action)
            if trial.done:
                break
        result = trial.result()
        if trial.data.warning.number.any() or trial.reason == "invalid_physics":
            raise ValueError(f"Invalid dynamics in {case.id}")
        if us == 1000 and any(row[key] != value for key, value in result.items()):
            raise ValueError(f"Nominal replay differs in {case.id}")
        return result, trace.report()


def fork(meta, case, row):
    """Refine the first guard impact alone, then the whole local event chain.

    Seed 0-A's first guard hit falls inside the 3550-3600 ms command. Start
    each branch at the same solver state before it. All other conditions,
    including materials, servo interpolation and subsequent commands, match.
    """

    if case.id != "fd-0000-A":
        raise ValueError("The fixed contact window is specific to development case 0-A")
    with ExitStack() as stack:
        t = stream(stack, meta, case, row, 1000)
        actions = row["actions"]
        for a in actions[:71]:
            t.step(a)
        saved = copy(t.data)
        advance = t._integrate
        balls = [t.model.geom(f"marble_{i}").id for i in range(4)]
        names = [t.model.geom(i).name for i in range(t.model.ngeom)]
        support = {i for i, name in enumerate(names) if name.startswith("guard_")}
        force = np.empty(6)
        branches = []

        def sample():
            advance()
            d, m = t.data, t.model
            at = round(1000 * (d.time - m.opt.timestep), 4)
            for k, c in enumerate(d.contact):
                a, b = c.geom
                if b == balls[2]:
                    a, b = b, a
                if a != balls[2]:
                    continue
                if b in support and at < 3600:
                    mj.mj_contactForce(m, d, k, force)
                    impact.setdefault("hit_ms", at)
                    impact.setdefault("part", names[b])
                    impact["normal_impulse_mns"] += float(force[0]) * m.opt.timestep * 1000
                if b == balls[1]:
                    impact.setdefault("pair_ms", at)

        with patch.object(t, "_integrate", sample):
            for us, end in (
                (1000, 72),
                (500, 72),
                (250, 72),
                (125, 72),
                (500, 83),
                (250, 83),
                (125, 83),
            ):
                mj.mj_copyData(t.data, t.model, saved)
                t.union_deck.update()
                t.local = t._local()
                t.steps = 71
                impact = {"step_us": us, "until_ms": end * 50, "normal_impulse_mns": 0.0}
                with phase(t, us):
                    for a in actions[71:end]:
                        t.step(a)
                        if t.steps == 72:
                            impact["ball_2_velocity_mm_s"] = (
                                (1000 * t.velocity[2]).round(5).tolist()
                            )
                for a in actions[end:83]:
                    t.step(a)
                if t.done or t.data.warning.number.any() or "pair_ms" not in impact:
                    raise ValueError("Unexpected trajectory inside the contact window")
                impact["ball_1_xy_mm"] = (1000 * t.local[1, :2]).round(5).tolist()
                impact["normal_impulse_mns"] = round(impact["normal_impulse_mns"], 7)
                branches.append(impact)
        return branches


def rebound(us, *, local=False):
    """Probe the same backplate on a stationary tray at 19 launch phases.

    Ball 2 is a shell, initially rolling without slip. Positions span less
    than one millisecond of travel at its recorded approach speed. Nineteen
    is coprime to every refinement factor, avoiding repeated impact phases.
    """
    from four_marbles.guards import guards
    from four_marbles.inertia import set_inertias
    from four_marbles.stagger import deflect

    from tools.check_four_rolling import fixture

    layout = deflect(0)[0]
    _, p, n, t = next(g for g in guards(layout) if g[0] == 3)
    m, d, surface = fixture(layout, "union", 1)
    set_inertias(m, "diagonal")
    g = m.geom("guard_3_back").id
    key = m.geom("marble_2").id
    if us not in (1000, 500, 250, 125, 62.5):
        raise ValueError("Expected a divisor of a millisecond down to 62.5 microseconds")
    dt = us * 1e-6
    base = 0.001 if local else dt
    speeds, impulses = [], []
    v = np.asarray([0.08264, 0.0044])
    force = np.empty(6)
    for offset in np.arange(19) / 19:
        m.opt.timestep = base
        mj.mj_resetData(m, d)
        pos = d.qpos.reshape(4, 7)[:, :3]
        pos[2] = [*((p - 31 * n - 15 * t) / 1000 - (0.010 + offset * 0.001) * v), 0.006]
        # All spheres remain on their initial flat slabs throughout this
        # 65 ms assay. Settle normal compression before applying the roll.
        surface.select(pos)
        mj.mj_step(m, d, nstep=round(0.030 / base))
        vel = d.qvel.reshape(4, 6)
        vel[2, :2] = v
        vel[2, 3:5] = [-v[1] / 0.006, v[0] / 0.006]
        impulse = 0
        until = 0
        for ms in range(35):
            if local and ms >= until:
                # The outer back face lies at -25 mm, with a 6 mm ball.
                # This trigger is specific to the controlled approach here.
                gap_mm = -31 - (1000 * pos[2, :2] - p) @ n
                if gap_mm < 0.2 and vel[2, :2] @ n > 0.020:
                    until = ms + 16
            step = dt if ms < until else base
            m.opt.timestep = step
            for _ in range(round(0.001 / step)):
                mj.mj_step(m, d)
                for j, contact in enumerate(d.contact):
                    if g in contact.geom and key in contact.geom:
                        mj.mj_contactForce(m, d, j, force)
                        impulse += force[0] * step * 1000
        if local and not 16 <= until < 35:
            raise ValueError("Local window did not finish inside the probe")
        if not impulse or d.warning.number.any():
            raise ValueError("Invalid isolated impact")
        speeds.append(float(-1000 * vel[2, :2] @ n))
        impulses.append(float(impulse))
    return {
        "step_us": us,
        "normal_speed_mm_s": [round(x, 5) for x in (min(speeds), max(speeds))],
        "normal_speed_span_mm_s": round(float(np.ptp(speeds)), 5),
        "impulse_mns": [round(x, 6) for x in (min(impulses), max(impulses))],
    }


def _longest_pair(trace, centers):
    """Longest slow pair in one opening, requiring direct sphere contact there."""
    pos = trace["pos"]
    slow = np.linalg.norm(np.gradient(pos[:, :, :2], axis=0), axis=2) < 0.01
    inside = np.max(abs(pos[:, None, :, :2] - centers[None, :, None, :]), axis=3) < 13
    near = inside & slow[:, None, :] & (pos[:, None, :, 2] < 5.7)
    best = None
    for i, j in itertools.combinations(range(4), 2):
        for seat in range(4):
            mask = near[:, seat, i] & near[:, seat, j]
            spans = np.flatnonzero(np.diff(mask.astype(int), prepend=0, append=0)).reshape(-1, 2)
            for start, end in spans:
                if end - start < 80 or (best and end - start <= best["duration_ms"]):
                    continue
                contact = int(np.count_nonzero(trace["pair"][start:end, i] & (1 << j)))
                if contact:
                    best = {
                        "pocket": seat,
                        "balls": [i, j],
                        "from_ms": int(start),
                        "duration_ms": int(end - start),
                        "contact_bins": contact,
                    }
    return best


def _first(mask):
    return int(mask.argmax()) if mask.any() else None


def summary(result, trace, pockets):
    return {
        "reason": result["reason"],
        "seated": result["seated"],
        "guard_ms": _first((trace["hit"] & BITS["guard"]).any(1)),
        "pair_ms": _first(trace["pair"].any(1)),
        "peak_non_deck_n": round(float(trace["load"].max()), 5),
        "peak_depth_mm": round(float(trace["depth"].max()), 6),
        "jam": _longest_pair(trace, np.asarray(pockets) * 1000),
    }


def divergence(native, fine):
    n = min(len(native["pos"]), len(fine["pos"]))
    gap = np.linalg.norm(native["pos"][:n, :, :2] - fine["pos"][:n, :, :2], axis=2)
    tilt = np.linalg.norm(native["attitude"][:n] - fine["attitude"][:n], axis=1)
    start = _first((gap > 0.1).any(1))
    row = {
        "max_pickup_gap_mm": round(float(gap[:1450].max()), 6),
        "first_0.1_mm_ms": start,
        "first_1_mm_ms": _first((gap > 1).any(1)),
        "first_6_mm_ms": _first((gap > 6).any(1)),
    }
    if start is not None:
        i = int(gap[start].argmax())
        row["ball"] = i
        row["max_pre_tilt_difference_mrad"] = round(float(1000 * tilt[: start + 1].max()), 6)
        row["contacts_last_250_ms"] = []
        for trace in (native, fine):
            flags = np.bitwise_or.reduce(trace["hit"][max(0, start - 249) : start + 1, i])
            row["contacts_last_250_ms"].append([name for name, bit in BITS.items() if flags & bit])
    return row


def audit(folder=ARCHIVE):
    meta, rows, cases = read_run(folder)
    if {c.id for c in cases} != {f"fd-{i:04d}-{s}" for i in (0, 1, 2) for s in "AB"}:
        raise ValueError("Expected the six paired Deflect development captures for seeds 0 to 2")
    trials = []
    for c, r in zip(cases, rows, strict=True):
        coarse, a = replay(meta, c, r, 1000)
        fine, b = replay(meta, c, r, 500)
        trials.append(
            {
                "case": c.id,
                "commands": len(r["actions"]),
                "1000_us": summary(coarse, a, c.layout.pockets),
                "500_us": summary(fine, b, c.layout.pockets),
                "divergence": divergence(a, b),
            }
        )
        if c.id == "fd-0000-A":
            branches = fork(meta, c, r)
            nominal = branches[0]["ball_1_xy_mm"]
            if not np.allclose(nominal, a["pos"][4150, 1, :2], atol=1e-5, rtol=0):
                raise ValueError("Baseline fork differs from uninterrupted motor replay")
    return {
        "mujoco": mj.__version__,
        "episodes_sha256": hashlib.sha256((folder / "episodes.jsonl").read_bytes()).hexdigest(),
        "scope": "Identical archived commands until exhausted. No new camera feedback, hold or score. Positions are relative to the tray at whole milliseconds. Contacts include all substeps in each millisecond.",
        "jam_definition": "Longest interval of at least 80 ms with two balls inside one 26 mm square aperture, both centers below 5.7 mm and speeds under 10 mm/s, including direct ball contact. Contact bins count occupied milliseconds.",
        "trials": trials,
        "fork": "Same state at 3550 ms on 0-A. Change only the integration step until the stated time. Stop at 4150 ms. The first 50 ms contain the guard strike. Report ball 2 velocity at 3600 ms.",
        "branches": branches,
        "rebound": "Stationary 0-A tray. Shell 2 rolling toward guard 3 at (82.64,4.4) mm/s. Vary start along travel by 0 to 18/19 ms. Measure normal rebound at 35 ms across 19 launch phases.",
        "phase_sweep": [rebound(us) for us in (1000, 500, 250, 125, 62.5)],
        "local_probe": "Same isolated shot, using 1 ms except for 16 ms upon closing within 0.2 mm faster than 20 mm/s. This only tests the backplate at this approach speed.",
        "local_rebound": rebound(125, local=True),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        cli.error("Choose a new report")
    data = audit()
    with args.out.open("x") as handle:
        print(json.dumps(data, indent=2, allow_nan=False), file=handle)
