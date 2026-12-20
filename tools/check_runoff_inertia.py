"""Measure sensitivity to rolling inertia on a fixed SO-101 runoff route.

From the repository root with the simulation environment active, run

    python -m tools.check_runoff_inertia --out runs/runoff-inertia.json --seeds 0

Each layout uses the same mass, radius and visible surface twice. The reset
check uses actual overhead RGB. The diagnostic reference knows the route and
reads the simulated marble position and velocity at 20 Hz. It is privileged.
Replays send the recorded wrist actions at the original rate, retaining
low-level joint control but discarding feedback from the marble. The half-step
check keeps the servo, grip checks and dwell clock at their original 1 kHz.
"""

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from marble_maze.control import MarbleReference, MarbleTrial
from marble_maze.layout import cases
from marble_maze.runoff import apertures

from reasoning_bench.protocol import MARBLE
from reasoning_bench.robots import select_robot

BALLS = ("solid", "shell")


def digest(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def inspect_reset(trial):
    body = trial.model.body("ball")
    radius = trial.model.geom("marble").size[0]
    mass = body.mass[0]
    return {
        "scene_sha256": trial.scene_hash,
        "rgb_sha256": digest(trial.image()),
        "mass_g": float(mass * 1000),
        "radius_mm": float(radius * 1000),
        "inertia_over_mr2": round(float(body.inertia[0] / (mass * radius**2)), 9),
    }


def run(case, arm, ball, subdivisions, commands=None, inspect=False):
    """Refresh IK once per millisecond, also when taking two physics substeps."""
    with closing(MarbleTrial(case.layout, arm=arm, camera_only=True, ball=ball)) as trial:
        if not np.isclose(trial.model.opt.timestep, 0.001):
            raise ValueError("This diagnostic assumes a nominal 1 ms integration step")
        nominal_dt = trial.model.opt.timestep
        reset = inspect_reset(trial) if inspect else None
        controller = MarbleReference(case.layout) if commands is None else None
        step = mj.mj_step

        def integrate(model, data):
            # loaded_command uses model.opt.timestep for the actuator filters.
            # Expose a smaller timestep only to the integrator itself.
            model.opt.timestep = nominal_dt / subdivisions
            try:
                step(model, data, nstep=subdivisions)
            finally:
                model.opt.timestep = nominal_dt

        actions = []
        # MarbleTrial updates the tray target, IK, feedback and score every millisecond.
        # Only subdivide the call to MuJoCo, leaving those clocks unchanged.
        with patch.object(mj, "mj_step", integrate):
            while not trial.done:
                if commands is None:
                    action = controller.act(
                        {
                            "grasped": trial.grasped,
                            "proprio": trial.proprio(),
                            "marble": trial.marble(),
                        }
                    )
                elif len(actions) < len(commands):
                    action = commands[len(actions)]
                else:
                    break
                trial.step(action)
                actions.append([float(a) for a in action])
        result = trial.result()
        row = {
            k: result[k]
            for k in (
                "success",
                "reason",
                "steps",
                "time_s",
                "goal_error_mm",
                "dwell_ms",
                "contact_steps",
            )
        }
        x, y, z = trial.local
        if row["reason"] == "fell_through":
            row["fall_xyz_mm"] = [round(float(v) * 1000, 3) for v in (x, y, z)]
            row["inside_cut"] = any(
                a <= x <= c and b <= y <= d for a, b, c, d in apertures(case.layout.runoff)
            )
        if commands is None:
            row["actions_sha256"] = digest(np.asarray(actions, dtype="<f8"))
        return row, actions, reset


def evaluate(case, arm, half_step):
    reset = {}
    output = {"id": case.id, "reset": reset, "resolutions": []}
    nominal = {}
    for subdivisions in (1, 2) if half_step else (1,):
        feedback, recorded = {}, {}
        data = {"physics_ms": 1 / subdivisions, "feedback": feedback, "matched": {}, "crossed": {}}
        output["resolutions"].append(data)
        for ball in BALLS:
            feedback[ball], recorded[ball], first = run(
                case, arm, ball, subdivisions, inspect=subdivisions == 1
            )
            if first is not None:
                reset[ball] = first
        data["first_different_action"] = next(
            (i for i, (a, b) in enumerate(zip(recorded["solid"], recorded["shell"])) if a != b),
            None,
        )
        for ball, other in (("solid", "shell"), ("shell", "solid")):
            for condition, source in (("matched", ball), ("crossed", other)):
                result, _, _ = run(case, arm, ball, subdivisions, recorded[source])
                data[condition][ball] = result
            if subdivisions == 1:
                nominal[ball] = recorded[ball]
            else:
                result, _, _ = run(case, arm, ball, subdivisions, nominal[ball])
                data.setdefault("nominal_actions", {})[ball] = result
        print(
            case.id,
            data["physics_ms"],
            "ms",
            {
                mode: [data[mode][ball]["reason"] for ball in BALLS]
                for mode in ("feedback", "matched", "crossed", "nominal_actions")
                if mode in data
            },
            flush=True,
        )
    output["reset_rgb_equal"] = reset["solid"]["rgb_sha256"] == reset["shell"]["rgb_sha256"]
    return output


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--nominal-only", action="store_true", help="Skip the half-step experiment")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose an unused output path")
    _, arm = select_robot("so101", task=MARBLE)
    suite = sorted(cases(seeds=tuple(args.seeds), maze="runoff"), key=lambda c: c.id)
    data = {
        "mujoco": mj.__version__,
        "maze": "runoff",
        "robot": "so101",
        "servo_ms": 1,
        "action_ms": 50,
        "scope": "Known-route reference with exact marble state. RGB used for reset comparison only.",
        "conditions": {
            "feedback": "Recompute wrist actions every 50 ms.",
            "matched": "Replay own wrist actions from this integration step.",
            "crossed": "Replay the other ball's wrist actions on the same layout at this step. Keys name the receiving ball.",
            "nominal_actions": "Replay 20 Hz actions recorded with 1 ms physics at 0.5 ms, keeping the 1 kHz servo.",
        },
        "cases": [evaluate(c, arm, not args.nominal_only) for c in suite],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        print(json.dumps(data, allow_nan=False, separators=(",", ":")), file=stream)


if __name__ == "__main__":
    main()
