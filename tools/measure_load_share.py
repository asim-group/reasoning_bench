"""Static bearing sweep for Load Share. These are mechanics checks, never policy scores."""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.ballast_bridge import reactions
from lab.catalog import build
from lab.core import Trial
from lab.experiment import dump


def _placement(trial, d, distance, dx, yaw, pier_yaw):
    """Set up each fixture once and let both free bodies settle without intervention."""
    m = trial.model
    mj.mj_resetData(m, d)
    d.qpos[:] = trial.data.qpos
    d.ctrl[:] = trial.data.ctrl
    pedestal = m.body("pedestal")
    cap = int(pedestal.geomadr[0] + pedestal.geomnum[0] - 1)
    x, y, z = trial.data.geom_xpos[cap] * 1000
    height = z + m.geom_size[cap, 2] * 1000
    sign = np.sign(m.body("beam").ipos[0])
    for name, pos, angle in (
        ("beam", (x + sign * dx, y, height + 9.1), yaw),
        ("pier", (x + sign * distance, y, height / 2), pier_yaw),
    ):
        start = m.jnt_qposadr[m.body(name).jntadr[0]]
        half = math.radians(angle) / 2
        d.qpos[start : start + 3] = np.asarray(pos) / 1000
        d.qpos[start + 3 : start + 7] = [math.cos(half), 0, 0, math.sin(half)]
    mj.mj_forward(m, d)
    mj.mj_step(m, d, nstep=round(0.35 / trial.dt))
    if d.warning.number.any() or not np.isfinite(d.qpos).all():
        raise ValueError("Invalid fixture dynamics")
    if not trial.design.grade(d):
        return None
    loads = reactions(d)
    return float(loads["pier"] / sum(loads.values()))


def sweep(args):
    seed, dt, distances = args
    if type(seed) is not int or seed < 4:
        raise ValueError("Use a level 3 transfer seed of at least 4")
    angles = [(0, 0), (0.99, 0), (0, 0.99), (0.99, 0.99), (0.99, -0.99), (0, 90)]
    passing, aligned = set(), set()
    fractions = []
    with closing(Trial(build("load-share", seed, 3), dt=dt)) as trial:
        d = mj.MjData(trial.model)
        for distance, dx, (yaw, pier_yaw) in product(distances, (-0.68, 0, 0.68), angles):
            share = _placement(trial, d, distance, dx, yaw, pier_yaw)
            if share is None:
                continue
            if pier_yaw == 90:
                raise ValueError("A rotated pier was accepted")
            passing.add(distance)
            fractions.append(share)
            if dx == yaw == pier_yaw == 0:
                aligned.add(distance)
    return {
        "seed": seed,
        "step_ms": dt * 1000,
        "placements": len(distances) * len(angles) * 3,
        "accepted": len(fractions),
        "aligned_distances_mm": sorted(aligned),
        "all_distances_mm": sorted(passing),
    }


def comparisons(rows):
    """Compare support distances possible in any sampled pose at either resolution."""
    groups = {}
    for row in rows:
        if not row["aligned_distances_mm"]:
            raise ValueError("No centered placement found")
        groups.setdefault(row["seed"], set()).update(row["all_distances_mm"])
    result = []
    for seed, distances in sorted(groups.items()):
        for offset, label in ((1, "ballast"), (4, "goal")):
            partner = ((seed - 4) ^ offset) + 4
            if partner > seed and partner in groups:
                result.append(
                    {
                        "seeds": [seed, partner],
                        "changed": label,
                        "common_distances_mm": sorted(distances & groups[partner]),
                        "smallest_gap_mm": min(
                            abs(x - y) for x in distances for y in groups[partner]
                        ),
                    }
                )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=4)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.start < 4 or (args.start - 4) % 8 or args.out.exists():
        parser.error("Use a new output file and the start of a transfer group (4, 12, 20, ...)")
    jobs = product(range(args.start, args.start + 8), (0.002, 0.001), [range(55, 91)])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(sweep, jobs))
    data = {
        "scope": "Static fixture after 350 ms of free settling. The lift and the robot are not scored.",
        "fixtures": sum(row["placements"] for row in rows),
        "comparisons": comparisons(rows),
        "rows": rows,
    }
    dump(args.out, data)
    print(
        data["fixtures"],
        "fixtures,",
        sum(bool(row["common_distances_mm"]) for row in data["comparisons"]),
        "overlaps",
    )


if __name__ == "__main__":
    main()
