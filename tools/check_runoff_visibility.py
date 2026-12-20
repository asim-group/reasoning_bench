"""Diagnose early stops in a frozen Runoff visual policy run.

    python -m tools.check_runoff_visibility docs/research/trials/runoff-twins-002 \
        --out runs/visibility.json

Run with a working MuJoCo OpenGL backend. This is a privileged offline
intervention. Do not mix the results with benchmark scores.
"""

import argparse
import hashlib
import json
import platform
from collections import Counter, deque
from contextlib import closing
from functools import partial
from pathlib import Path

import mujoco as mj
import numpy as np
from marble_maze.control import MarbleTrial

from examples.runoff_marble import Policy, separate
from examples.see_marble import Policy as Tracker
from examples.see_marble import location
from reasoning_bench.protocol import MARBLE
from reasoning_bench.report import read_run
from reasoning_bench.workbench import Cameras
from tools.check_runoff_twins import readings

LOW = 0.00082  # Partial silhouette threshold used by see_marble.Policy.act.


def state(trial):
    """Include cover pose as well as integrator state to catch direct xpos writes."""
    spec = mj.mjtState.mjSTATE_INTEGRATION
    values = np.empty(mj.mj_stateSize(trial.model, spec))
    mj.mj_getState(trial.model, trial.data, values, spec)
    return np.r_[values, trial.model.geom("cover_0").pos, trial.data.geom("cover_0").xpos]


def centroid(trial, camera, span, pits, tilt):
    """Measure only the ball in a second renderer. Never modify model or data."""
    if camera is trial.cameras:
        raise ValueError("The diagnostic camera must be independent")
    before = state(trial)
    renderer = camera.top_scene(trial.data)
    scene = renderer.scene
    plate_id = trial.model.geom("cover_0").id
    (plate,) = [
        g
        for g in scene.geoms[: scene.ngeom]
        if g.objtype == mj.mjtObj.mjOBJ_GEOM and g.objid == plate_id
    ]
    # Move only the render copy beyond both the view and shadow map.
    original = plate.pos.copy()
    try:
        plate.pos[0] += 2.0
        frame = renderer.render()
    finally:
        plate.pos[:] = original
    if not np.array_equal(before, state(trial)):
        raise RuntimeError("The diagnostic exposure changed physics or cover state")
    reader = Tracker()
    reader.span, reader.pits = span, pits
    position = reader.observe(separate(frame)[0], tilt)
    # No RGB, mask, hidden geometry, confidence magnitude or velocity is returned.
    return position if reader.fraction >= LOW else None


class Probe(Policy):
    """Run the same planner on covered RGB in both arms of the comparison."""

    def __init__(self, measure=None):
        super().__init__()
        self.measure = measure
        self.step = 0
        self.first_low = self.first_used = None
        self.low = self.used = 0

    def observe(self, rgb, tilt):
        covered = super().observe(rgb, tilt)
        if self.fraction >= LOW:
            return covered
        if not self.low:
            self.first_low = self.step
        self.low += 1
        if self.measure is None:
            return covered
        point = self.measure(self.span.copy(), frozenset(self.pits), tilt.copy())
        if point is None:
            return covered
        if not self.used:
            self.first_used = self.step
        self.used += 1
        self.fraction = LOW  # Mark this one centroid as usable.
        return point


def first_difference(a, b):
    for i, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def tail_stats(tail):
    """Use only the controller's estimates to describe a persistent stall."""
    if not tail:
        return {}
    targets, positions = zip(*tail, strict=True)
    target = targets[-1]
    return {
        "target": [int(v) for v in target],
        "same_target": len(set(targets)) == 1,
        "span_mm": round(float(np.linalg.norm(np.ptp(positions, axis=0)) * 1000), 2),
        "target_error_mm": round(float(np.linalg.norm(location(target) - positions[-1]) * 1000), 2),
    }


def run(meta, case, row, reveal):
    with (
        closing(
            MarbleTrial(
                case.layout,
                arm=meta["arm"],
                occlusion="simple",
                camera_only=True,
                ball=case.paired_ball,
            )
        ) as t,
        closing(Cameras()) as camera,
    ):
        t.robot = meta["robot"]
        if t.scene_hash != row["scene_sha256"]:
            raise ValueError(f"{case.id} scene differs from archive")
        policy = Probe(partial(centroid, t, camera) if reveal else None)
        actions = []
        tail = deque(maxlen=20)
        while not t.done:
            image, obs = readings(t, meta)
            policy.step = t.steps
            action = policy.act(
                {"rgb": image, "proprio": obs["proprio"], "grasped": obs["grasped"]}
            )
            if t.steps == 0:
                reset = hashlib.sha256(image.tobytes()).hexdigest()
                route = tuple(policy.path)
            if isinstance(action, str) and action == "stop":
                break
            if policy.position is not None:
                tail.append((policy.points[policy.index], policy.position.copy()))
            t.step(action)
            actions.append(np.asarray(action).tolist())
        result = t.result()
        metrics = {k: result[k] for k in ("reason", "steps", "contact_steps", "goal_error_mm")}
        metrics.update(
            first_low=policy.first_low,
            low=policy.low,
            missing_at_end=policy.missing,
            replans=policy.replans,
        )
        if reveal:
            metrics.update(
                first_used=policy.first_used, centroids=policy.used, last_20=tail_stats(tail)
            )
        else:
            metrics["result_mismatches"] = [k for k, v in result.items() if v != row[k]]
        return metrics, actions, reset, route


def compare(meta, case, row):
    covered, original, reset, route = run(meta, case, row, False)
    alternate, intervention, reset2, route2 = run(meta, case, row, True)
    covered["first_archive_difference"] = first_difference(original, row["actions"])
    change = first_difference(original, intervention)
    alternate["first_action_change"] = change
    first = alternate["first_used"]
    matched = (
        covered["first_archive_difference"] is None
        and not covered["result_mismatches"]
        and reset == reset2
        and route == route2
        and covered["first_low"] == alternate["first_low"]
        and (change is None or first is not None and change >= first)
    )
    return {
        "id": case.id,
        "ball": case.paired_ball,
        "same_reset_rgb": reset == reset2,
        "same_initial_route": route == route2,
        "covered": covered,
        "centroid": alternate,
        "matched": matched,
    }


def audit(folder):
    meta, rows, cases = read_run(folder)
    required = {
        "task": MARBLE,
        "track": "continuous",
        "maze": "runoff",
        "camera_only": True,
        "occlusion": "simple",
        "ball": "paired",
        "policy": "runoff_marble.py:Policy",
        "lighting": None,
    }
    if any(meta.get(k) != v for k, v in required.items()):
        raise ValueError(
            "Expected the camera-only paired Runoff policy with simple cover and direct lighting"
        )
    results = []
    for case, row in zip(cases, rows, strict=True):
        if row["reason"] != "stopped":
            continue
        r = compare(meta, case, row)
        results.append(r)
        print(
            case.id,
            r["matched"],
            r["covered"]["missing_at_end"],
            r["centroid"]["reason"],
            flush=True,
        )
    if not results:
        raise ValueError("No stopped episodes to diagnose")
    return {
        "scope": "Offline diagnostic on stopped episodes only. No scores. Both planners see covered RGB. "
        "Only the alternate tracker can request a centroid from a separate render without the cover. "
        "The simulator and public render retain the physical scene. Steps are zero-based. "
        "Last 20 describes estimated motion, in millimetres, before the final 20 actions.",
        "source_sha256": hashlib.sha256((folder / "episodes.jsonl").read_bytes()).hexdigest(),
        "versions": {
            "python": platform.python_version(),
            "mujoco": mj.__version__,
            "numpy": np.__version__,
        },
        "low_fraction": LOW,
        "max_hidden_steps": Policy.max_hidden_steps,
        "source_episodes": len(rows),
        "matched": all(r["matched"] for r in results),
        "counts": {
            kind: dict(Counter(r[kind]["reason"] for r in results))
            for kind in ("covered", "centroid")
        },
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose an unused output path")
    data = audit(args.folder)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        print(json.dumps(data, allow_nan=False, separators=(",", ":")), file=stream)
    print(data["counts"])
    if not data["matched"]:
        raise SystemExit("Replay or intervention mismatch, see output")


if __name__ == "__main__":
    main()
