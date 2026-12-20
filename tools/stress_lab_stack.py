"""Measure sensitivity to placement errors in isolated copies of a completed structure."""

import argparse
import copy
import json
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.catalog import build
from lab.cli import _verify
from lab.core import Trial
from lab.experiment import dump


def measure(source):
    row = json.loads((source / "episode.json").read_text())
    if row["task"] != "design" or not row["success"]:
        raise ValueError("Choose a completed design episode")
    _verify(source.name, row, None)
    bp = row["blueprint"]
    design = build("design", row["seed"], row["level"], bp)
    samples = []
    with closing(Trial(design, dt=row["step_ms"] / 1000)) as trial:
        if row["interface"] != "hybrid":
            trial.budget *= max(map(len, design.skills.values()))
        for step in row["trajectory"]:
            trial.act(step["action"])
        trial._settle(0.25)
        if not trial.success() or trial.arm.tip(trial.data)[2] < 0.165:
            raise ValueError("The gripper must have withdrawn from a stable structure")
        m, rest = trial.model, trial.data
        names = [beam["finish"] for beam in bp["beams"]]
        highest = max(rest.body(n).xpos[2] for n in names)
        for part in names:
            if highest - rest.body(part).xpos[2] > 0.002:
                continue
            j = m.jnt_qposadr[m.body(part).jntadr[0]]
            for offset in (-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10):
                # This is an unscored perturbation, never an action or part of replay.
                state = copy.copy(rest)
                state.qpos[j + 1] += offset / 1000
                state.qvel[:] = 0
                state.qacc_warmstart[:] = 0
                mj.mj_forward(m, state)
                mj.mj_step(m, state, nstep=round(2.0 / trial.dt))
                if state.warning.number.any():
                    raise ValueError("Warning during stability test")
                tilt = max(
                    float(np.degrees(np.arccos(np.clip(state.body(n).xmat[8], -1, 1))))
                    for n in names
                )
                drop = (
                    max(float(rest.body(n).xpos[2] - state.body(n).xpos[2]) for n in names) * 1000
                )
                samples.append(
                    {
                        "part": part,
                        "offset_y_mm": offset,
                        "max_tilt_deg": round(tilt, 3),
                        "max_drop_mm": round(drop, 3),
                        "upright": tilt < 5 and drop < 5,
                    }
                )
    return {
        "test": "isolated_top_beam_offset",
        "seconds": 2,
        "scene": row["scene"],
        "samples": samples,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a new file")
    report = measure(args.source)
    dump(args.out, report)
    for sample in report["samples"]:
        if not sample["upright"]:
            print(sample)
