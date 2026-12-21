"""Check both covered latch sightlines and frozen rendering inputs before contact.

    python -m tools.check_keeper_stereo --out runs/keeper-stereo.json

Requires MuJoCo only. Run BENCH_CYCLES=1 python -m unittest tests.test_keeper_stereo
for a separate end-to-end comparison of rendered pixels.
"""

import argparse
import itertools
import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from lab import keeper, keeper_stereo
from lab.core import Trial

APPROACH = ((0, 0, 156, 0, 1250), (0, 0, 108, 0, 740))
GRID = np.array(list(itertools.product((-1, -0.5, 0, 0.5, 1), repeat=3)))


def fixture_groups():
    """Keep overlays separate and reject incomplete eight-seed blocks."""
    yield "single", (*range(128, 134), *range(144, 150))
    for start, label in ((160, "double"), (168, "double_with_bar"), (176, "double_with_cheeks")):
        seeds = tuple(range(start, start + 8))
        enabled = [keeper.covered(seed, 1) for seed in seeds]
        if not all(enabled):
            raise ValueError(f"Incomplete fixture family starting at {start}")
        yield label, seeds
    yield "precision", tuple(range(192, 210))


def sightlines(trial, cameras):
    """Trace the physical scene, including the internals omitted by the renderer."""
    m, d = trial.model, trial.data
    fixture = m.body("fixture").id
    lips = np.flatnonzero(m.geom_bodyid == m.body("internal_keepers").id)
    if not len(lips) or np.any(m.geom_type[lips] != mj.mjtGeom.mjGEOM_BOX):
        raise ValueError("Expected box-shaped keeper lips")
    points = np.concatenate(
        [d.geom_xpos[i] + (GRID * m.geom_size[i]) @ d.geom_xmat[i].reshape(3, 3).T for i in lips]
    )
    hits = np.empty(1, dtype=np.int32)
    result = {}
    for view in keeper_stereo.VIEWS:
        eye = np.array(cameras[view]["pos"])
        minimum = float("inf")
        for ray in points - eye:
            length = np.linalg.norm(ray)
            distance = mj.mj_ray(m, d, eye, ray / length, None, True, -1, hits)
            if not 0 < distance < length or m.geom_bodyid[hits[0]] != fixture:
                raise ValueError(f"{view} sightline does not intersect the fixed fixture first")
            minimum = min(minimum, length - distance)
        result[view] = {"rays": len(points), "min_interval_mm": round(1000 * minimum, 4)}
    return result


def digest(scene):
    if any(item["body"] == "internal_keepers" for item in scene["objects"]):
        raise ValueError("Hidden geometry in exported camera input")
    return sha256(json.dumps(scene, allow_nan=False, sort_keys=True).encode()).hexdigest()


def audit():
    groups = {}
    for label, seeds in fixture_groups():
        hashes = set()
        totals = {}
        for seed in seeds:
            with closing(Trial(keeper.build(seed, 1))) as t:
                initial = keeper_stereo.snapshot(t)
                names = {item["name"] for item in initial["objects"]}
                if ("nose_bar" in names) != (label == "double_with_bar"):
                    raise ValueError(f"Unexpected fixture for seed {seed}")
                if any(
                    (f"cheek_{side}" in names) != (label == "double_with_cheeks")
                    for side in ("front", "rear")
                ):
                    raise ValueError(f"Unexpected cheek geometry for seed {seed}")
                for view, stats in sightlines(t, initial["cameras"]).items():
                    total = totals.setdefault(view, {"rays": 0, "min_interval_mm": float("inf")})
                    total["rays"] += stats["rays"]
                    total["min_interval_mm"] = min(
                        total["min_interval_mm"], stats["min_interval_mm"]
                    )
                for waypoint in APPROACH:
                    t._stroke(waypoint)
                if t.error or t.data.joint("spring_A").qpos[0] < -1e-4:
                    raise ValueError(f"Approach did not stop clear of the cap for seed {seed}")
                hashes.add((digest(initial), digest(keeper_stereo.snapshot(t))))
                if len(hashes) != 1:
                    raise ValueError(f"Different visible inputs in {label} at seed {seed}")
        reset, approach = hashes.pop()
        if reset == approach:
            raise ValueError("Camera input did not change after approach")
        groups[label] = {
            "seeds": seeds,
            "views": totals,
            "reset_sha256": reset,
            "approach_sha256": approach,
        }
    return {
        "scope": "Sampled reset rays and pre-contact scene exports. No pixel or task score.",
        "min_interval_mm": "Shortest distance along a sampled ray from fixture hit to lip sample.",
        "mujoco": mj.__version__,
        "points_per_lip": len(GRID),
        "approach": APPROACH,
        "groups": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
