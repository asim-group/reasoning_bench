"""Replay the aborted pickup in Moving Catch 145, separate from scoring."""

import argparse
import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.core import Trial
from lab.moving_catch import Ride, build
from lab.pads import PadFeedback


def inspect(row, dt, substeps, *, relaxation=4, slower=False):
    design = replace(build(row["task"], row["seed"], row["level"]), substeps=substeps)
    with closing(Trial(design, dt=dt)) as t:
        if t.scene_hash != row["scene"]:
            raise ValueError("The baseline rig changed")
        t.on_step = Ride(t, row["level"], None)
        m, d = t.model, t.data
        t.pads = PadFeedback(m, t.dt)
        for side in ("left", "right"):
            pad = m.geom(f"pad_{side}")
            if not np.isclose(pad.solref[0], 0.004):
                raise ValueError("Unexpected baseline pad relaxation")
            pad.solref[0] = relaxation / 1000
        actions = [step["action"].copy() for step in row["trajectory"]]
        if slower:
            actions[1][-1] = 2400
        for command in actions:
            t.act(command)
            if t.error:
                break
        contacts = {}
        wrench = np.zeros(6)
        for i, c in enumerate(d.contact):
            if 16 not in m.geom_contype[c.geom]:
                continue
            mj.mj_contactForce(m, d, i, wrench)
            bodies = sorted(m.body(j).name for j in m.geom_bodyid[c.geom])
            pair = " + ".join(bodies)
            contacts[pair] = contacts.get(pair, 0) + float(wrench[0])
        return {
            "integration_ms": 1000 * t.dt,
            "pad_relaxation_ms": relaxation,
            "descent_ms": actions[1][-1],
            "outcome": t.error or "completed",
            "end_s": round(d.time, 7),
            "tip_mm": (1000 * t.arm.tip(d)).round(4).tolist(),
            "contact_ms_before_abort": round(t.contacts * t.dt * 1000, 5),
            "peak_hand_n": round(t.peak_force, 4),
            "end_normal_n": {pair: round(f, 4) for pair, f in contacts.items()},
        }


def audit():
    path = Path("docs/research/trials/catch-burst-servo-001/moving-catch-0145/episode.json")
    row = json.loads(path.read_bytes())
    if row["reason"] != "overload" or len(row["trajectory"]) != 2:
        raise ValueError("Expected the two-command pickup failure")
    steps = [(0.002, 4), (0.001, 4), (0.001, 8), (0.001, 16)]
    return {
        "scope": "Aborted pickup only. Peak force ends at the first overload sample.",
        "source": str(path),
        "baseline": [inspect(row, *step) for step in steps],
        "slower": [inspect(row, *step, slower=True) for step in steps[:2]],
        "softer": [inspect(row, *step, relaxation=r) for step in steps[:2] for r in (8, 12)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
