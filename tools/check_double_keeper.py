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
from lab.double_keeper import ceiling_loads
from lab.keeper import PadMonitor, build

from examples import double_keeper as controls
from examples import gentle_sweep, precision_keeper, precision_sweep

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
PRECISION_INPUTS = {
    precision_keeper.Policy: "opposition_y_n",
    precision_keeper.NormalOnly: "normal_n",
    precision_keeper.RepeatFirst: "opposition_y_n",
    precision_keeper.Reversed: "opposition_y_n",
    precision_keeper.FixedMiddle: None,
    precision_sweep.BlindSweep: None,
}
EFFORT_INPUTS = {
    precision_keeper.Policy: "opposition_y_n",
    precision_sweep.BlindSweep: None,
    gentle_sweep.GentleSweep: None,
}


def measure(case, *, effort=False):
    seed, dt, cls = case
    actor = cls()
    inputs = PRECISION_INPUTS if seed >= 192 else INPUTS
    field = (EFFORT_INPUTS if effort else inputs)[cls]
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
        row = {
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
        if effort:
            row.update(
                sim_s=round(float(t.data.time), 3),
                impulse_ns=round(float(t.normal_impulse), 6),
                contact_ms=round(t.contacts * t.dt * 1000),
            )
        return row


def check(groups, out, *, effort=False):
    from functools import partial

    cases = []
    for start in groups:
        width = 8 if start < 192 else 9
        actors = PRECISION_INPUTS if width == 9 else INPUTS
        if effort:
            if width != 9:
                raise ValueError("Compare effort on the precision matrices 192 and 201")
            actors = EFFORT_INPUTS
        cases.extend(
            (seed, dt, cls)
            for dt in (0.002, 0.001)
            for cls in actors
            for seed in range(start, start + width)
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with out.open("x") as stream, ProcessPoolExecutor(2) as pool:
        for row in pool.map(partial(measure, effort=effort), cases):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            width = 8 if row["seed"] < 192 else 9
            start = row["seed"] - (row["seed"] - 192) % width
            key = start, row["dt_ms"], row["actor"]
            counts[key] += row["reason"] == "success"
            if row["seed"] == start + width - 1:
                print(*key, f"{counts[key]}/{width}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--groups", type=int, nargs="+", choices=(160, 168, 176, 192, 201), default=[160, 168, 176]
    )
    cli.add_argument(
        "--effort",
        action="store_true",
        help="Compare impulse, duration and peak force on --groups 192 201",
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    check(args.groups, args.out, effort=args.effort)
