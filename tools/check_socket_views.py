"""Intervene on one saved inspection view at a time for the public RGB controller."""

import argparse
import io
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np
from lab.catalog import build
from lab.cli import _logs
from lab.core import Trial
from lab.experiment import dump, joint_options, run
from PIL import Image

from examples.offset_socket import interpolate, locate

TASK = "offset-socket"


def observations(folder):
    """Read only the two observations used to plan the descent."""
    rows = {}
    for case, row in _logs(folder).items():
        if (
            row["task"] != TASK
            or row["level"] != 3
            or row["seed"] < 24
            or row["interface"] != "joints"
            or not row["camera_only"]
            or len(row["calls"]) < 7
        ):
            raise ValueError("Use the public Offset Socket RGB policy on screened level 3 pairs")
        images = []
        for step, index in ((5, 1), (6, 2)):
            data = (folder / case / f"observation-{step}-{index}.png").read_bytes()
            if sha256(data).hexdigest() != row["calls"][step]["image_sha256"][index]:
                raise ValueError("Image evidence mismatch")
            with Image.open(io.BytesIO(data)) as image:
                images.append(np.asarray(image.convert("RGB")))
        rows[row["seed"]] = (row, images)
    return rows


def compare(folder):
    rows = observations(folder)
    results = []
    for seed, (row, images) in sorted(rows.items()):
        if seed ^ 1 not in rows:
            raise ValueError("Supply both members of each pair")
        twin, other = rows[seed ^ 1]
        if (
            row["prompt"] != twin["prompt"]
            or row["trajectory"][:6] != twin["trajectory"][:6]
            or row["renderer"] != twin["renderer"]
        ):
            raise ValueError("The initial motions, renderer and target must match")
        with closing(Trial(build(TASK, seed, 3))) as t:
            # Each public library is solved from the current arm configuration.
            t.budget *= max(map(len, t.design.skills.values()))
            prefix = joint_options(t)["waypoint_library"]["inspect"]
            for action in prefix:
                t.act(action)
            prefix += joint_options(t)["waypoint_library"]["inspect_high"]
            t.act(prefix[-1])
            public = joint_options(t)
        paths = public["waypoint_library"]
        for mode, side, front in (
            ("matched", images[0], images[1]),
            ("swap_low_right", other[0], images[1]),
            ("swap_high_front", images[0], other[1]),
            ("swap_both", other[0], other[1]),
        ):
            dx, dy = locate(side, front)
            actions = prefix + interpolate(paths, public["waypoint_xyz_mm"], dx, dy)
            if mode == "matched" and actions != [r["action"] for r in row["trajectory"]]:
                raise ValueError("The reconstructed actions differ from the recorded controller")
            outcomes = []
            for dt in (0.002, 0.001):
                result = run(TASK, seed, 3, interface="joints", actions=actions, dt=dt)
                if result["physics"]["warnings"] or result["physics"]["external"]:
                    raise ValueError("Invalid physics")
                outcomes.append(result["reason"])
            results.append(
                {
                    "seed": seed,
                    "mode": mode,
                    "estimate_mm": [round(dx, 3), round(dy, 3)],
                    "outcomes": outcomes,
                }
            )
    return {
        "scope": "Public RGB controller. Reuse frames from a 1 ms trajectory for both integrations.",
        "integration_ms": [1, 0.5],
        "trials": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new file")
    data = compare(args.folder)
    dump(args.out, data)
    for r in data["trials"]:
        print(r["seed"], r["mode"], *r["outcomes"])
