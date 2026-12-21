"""Probe both channels with one sensor stream, or attempt a blind mechanical bypass.

Run each command sequence until it ends, the actuator budget expires, or a fault
occurs. Score the final release only. This prevents a blind sweep from using an
early success signal to skip any of its later regrips.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from lab.core import Trial
from lab.double_keeper import build, ceiling_loads
from lab.keeper import PadMonitor

from examples import double_keeper as controls

INPUTS = {
    controls.Policy: "opposition_y_n",
    controls.NormalOnly: "normal_n",
    controls.RepeatFirst: "opposition_y_n",
    controls.Reversed: "opposition_y_n",
    controls.FixedShallow: None,
    controls.ShallowDeep: None,
    controls.DeepShallow: None,
    controls.FixedDeep: None,
    controls.BlindSweep: None,
    controls.BlindRegrip: None,
    controls.BlindRim: None,
}


def measure(case):
    seed, dt, cls = case
    actor = cls()
    field = INPUTS[cls]
    commands, history, interruptions = [], [], []
    with closing(Trial(build(seed, 1), dt=dt)) as t:
        t.pads = t.pad_monitor = PadMonitor(t, "guard")
        while not t.error and t.used < t.budget:
            action = actor.act({"pad_history": history} if field else {})
            if action == "stop":
                break
            if not isinstance(action, list) or len(action) != 9:
                raise ValueError("A direct Panda joint command is required")
            commands.append(action)
            t.act(action)
            if t.pads.interruption:
                interruptions.append([t.used, t.pads.interruption])
            if field:
                history.append({field: t.pads.history[-1][field].copy()})

        def clear():
            return t.contacts > 0 and t.success() and t.arm.tip(t.data)[2] >= 0.08

        held = clear()
        if held:
            for _ in range(round(0.25 / dt)):
                t._step()
                if not clear():
                    held = False
                    break
        if t.external or t.data.warning.number.any():
            raise ValueError(f"Unreliable physics for {case}")
        return {
            "seed": seed,
            "dt_ms": round(dt * 1000),
            "actor": cls.__name__,
            "input": field,
            "commands": t.used,
            "actions_sha256": sha256(json.dumps(commands, allow_nan=False).encode()).hexdigest(),
            "interruptions": interruptions,
            "peak_n": round(float(t.peak_force), 3),
            "travel_mm": round(float(t.data.joint("track_A").qpos[0] * 1000), 3),
            "final_ceiling_n": ceiling_loads(t.data).round(3).tolist(),
            "reason": t.error or ("success" if held else "unseated"),
        }


def check(groups, out):
    cases = [
        (seed, dt, cls)
        for start in groups
        for dt in (0.002, 0.001)
        for cls in INPUTS
        for seed in range(start, start + 8)
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with out.open("x") as stream, ProcessPoolExecutor(2) as pool:
        for row in pool.map(measure, cases):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            key = row["seed"] // 8 * 8, row["dt_ms"], row["actor"]
            counts[key] += row["reason"] == "success"
            if row["seed"] % 8 == 7:
                print(*key, f"{counts[key]}/8", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--groups", type=int, nargs="+", choices=(160, 168, 176), default=[160, 168, 176]
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    check(args.groups, args.out)
