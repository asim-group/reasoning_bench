"""Find a physical witness for Pendulum Dock with privileged simulator access.

    python -m tools.plan_pendulum --seeds 0 1 2 3 --out runs/pendulum-witness.json

The search estimates the local response of the swing angle and rate to
timing and reversal distance. Each candidate starts from the same probe.
Only a fresh replay through the benchmark at both steps can certify a plan.
"""

import argparse
import json
from contextlib import closing
from copy import copy
from pathlib import Path

import numpy as np
from lab.core import Trial
from lab.experiment import run
from lab.pendulum_dock import build, layout, pendulum_inertia

from examples.pendulum_dock import stroke

TASK = "pendulum-dock"


def plan(seed):
    goal, depth = layout(seed, 3)
    z, inertia = pendulum_inertia(depth)
    lever = z * 0.001
    omega = np.sqrt(0.09 * 9.81 * lever / (inertia[1] + 0.09 * lever**2))
    prefix = [stroke(-100, 560, 60), stroke(-100, 260), stroke(-88, 180)]
    cache = {}

    def commands(ms, offset, brake):
        return [stroke(goal + offset, ms), stroke(goal, brake), stroke(goal, 240, 54, True)]

    with closing(Trial(build(TASK, seed, 3))) as t:
        for action in prefix:
            t.act(action)
        if t.error:
            raise RuntimeError(t.error)

        def residual(ms, offset, brake):
            key = (int(ms), round(float(offset), 4), int(brake))
            if key not in cache:
                # This search minimizes residual swing only. The full
                # experiment checks timing, forbidden contacts and dwell.
                s = copy(t)
                s.data = copy(t.data)
                s.arm = copy(t.arm)
                s.arm.ik = copy(t.arm.ik)
                s.arm.ik.scratch = copy(t.arm.ik.scratch)
                for action in commands(*key):
                    s.act(action)
                    if s.error:
                        break
                cache[key] = (
                    np.array([s.data.qpos[1], s.data.qvel[1] / omega]) * 180 / np.pi
                    if not s.error
                    else np.full(2, 1e3)
                )
            return cache[key]

        long = depth > 42
        for brake in [130, 110, 150, 180] if long else [160, 190, 130, 220]:
            ms = round((810 if long else 690) * (12 if long else 16.7) / omega / 10) * 10
            offset = (35 if long else -5.5) * (goal + 88) / 173
            for _ in range(5):
                ms = int(np.clip(ms, 450, 960 - brake))
                f = residual(ms, offset, brake)
                if np.linalg.norm(f) < 0.43:
                    break
                # Estimate along the clock grid. Work entirely inside the
                # transport budget even at the last admissible grid point.
                tick = 10 if ms + brake < 960 else -10
                jac = np.column_stack(
                    (
                        (residual(ms + tick, offset, brake) - f) / tick,
                        (residual(ms, offset + 0.5, brake) - f) / 0.5,
                    )
                )
                step = np.linalg.lstsq(jac, -f, rcond=None)[0]
                ms += round(np.clip(step[0], -60, 60) / 10) * 10
                offset = float(np.clip(offset + np.clip(step[1], -12, 12), -45, 50))
            if min(np.linalg.norm(v) for v in cache.values()) < 0.57:
                break
    best = min(cache, key=lambda k: np.linalg.norm(cache[k]))
    actions = prefix + commands(*best)
    rows = []
    for dt in (0.002, 0.001):
        trial = run(TASK, seed, 3, interface="joints", actions=actions, dt=dt)
        rows.append(
            {
                "integration_ms": trial["integration_ms"],
                "reason": trial["reason"],
                "final": trial["final"]["measurements"],
                "journey": trial["journey"],
                "peak_n": trial["physics"]["peak_hand_force_n"],
            }
        )
    return {
        "seed": seed,
        "target_mm": goal,
        "core_depth_mm": depth,
        "attempts": len(cache),
        "actions": actions,
        "replays": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new report")
    trials = []
    for seed in args.seeds:
        row = plan(seed)
        trials.append(row)
        print(seed, row["attempts"], [r["reason"] for r in row["replays"]], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(
            {
                "scope": "Privileged level 3 trajectory search and independent full replays. No policy scores.",
                "trials": trials,
            },
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
