"""Export a measured Lab state to Cycles. No generated motion or hand posing."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from export_studio import geometry
from lab.catalog import build
from lab.core import Trial
from lab.pucks import FINE_CONTACT


def export(source, path, seconds=None):
    row = json.loads((source / "episode.json").read_text())
    design = build(row["task"], row["seed"], row["level"], row.get("blueprint"))
    commands = [s["action"] for s in row["trajectory"]]
    if (row["task"] == "twin-pin" or row["task"] in FINE_CONTACT) and row.get(
        "integration_ms", row["step_ms"]
    ) == row["step_ms"]:
        design.substeps = 1
    with closing(Trial(design, dt=row["step_ms"] / 1000)) as t:
        if row["scene"] != t.scene_hash:
            raise ValueError("This episode needs a different scene revision")
        if row["interface"] != "hybrid":
            t.budget *= max(map(len, design.skills.values()))
        pose = np.zeros((t.model.ngeom, 7))

        def capture(trial):
            d = trial.data
            if seconds is None or d.time <= seconds + 0.001:
                pose[:, :3] = d.geom_xpos
                for q, mat in zip(pose[:, 3:], d.geom_xmat, strict=True):
                    mj.mju_mat2Quat(q, mat)

        t.on_frame = capture
        capture(t)
        for action in commands:
            t.act(action)
        t._settle(0.25)
        if not t.success() or not row["success"]:
            raise ValueError("Cannot reproduce the successful placement")
        objs = geometry(t.model)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as f:
            json.dump({"task": "lab", "objects": objs, "frames": [pose.tolist()], "fps": 25}, f)
        print(row["task"], round(t.data.time, 3), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("episode", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seconds", type=float)
    args = cli.parse_args()
    export(args.episode, args.out, args.seconds)
