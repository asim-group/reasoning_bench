"""Audit the four original smoke pairs and save their unmodified policy reset frames.

Run serially. The diagnostic half-step run holds each actuator command over two
MuJoCo steps. Control updates, measurements and grading retain the normal cadence.
The nominal references receive RGB at reset only and do not depend on image content.
"""

import argparse
import json
from contextlib import ExitStack, closing, contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from lab import palm
from lab.experiment import dump
from PIL import Image

from reasoning_bench.protocol import (
    BALANCE,
    FOUR_MARBLES,
    MARBLE,
    TASK,
    TASKS,
    TRAY_TASKS,
    apply,
    default_prompt,
    finish,
    make_trial,
    observation,
    task_cases,
)
from reasoning_bench.robots import default_robot, robot_config, select_robot
from reasoning_bench.runner import _baseline

POLICIES = {TASK: "oracle", MARBLE: "oracle", BALANCE: "oracle", FOUR_MARBLES: "precision"}
NOTES = {
    TASK: "Privileged discrete planner on the default paired mazes.",
    MARBLE: "Privileged route planner with marble position and velocity feedback.",
    BALANCE: "Privileged level 1 placement oracle. Both Panda palms use the same commands.",
    FOUR_MARBLES: "Precision controller using public marble positions and velocities.",
}


def mat_load(trial, wrench):
    """Measure loose cube loads without updating Balance's controller-rate force window."""
    contacts = trial.data.contact.geom
    total = 0.0
    for index, side in zip(*np.nonzero(contacts == trial.mat), strict=True):
        if contacts[index, 1 - side] in trial.cube_ids:
            mj.mj_contactForce(trial.model, trial.data, index, wrench)
            total += max(0.0, float(wrench[0]))
    return total


@contextmanager
def half_step(trial, task):
    """Split integration while retaining the SO-101 arm filter's usual clock."""
    model = trial.model
    period = model.opt.timestep
    advance = mj.mj_step
    start = trial.data.time
    ticks = 0
    loads = []
    wrench = np.zeros(6)

    def integrate(m, d):
        nonlocal ticks
        if m is not model:
            raise RuntimeError("Run one simulation at a time during half-step checks")
        if task == BALANCE:
            # The first contact peak can fall between controller samples.
            for _ in range(2):
                advance(m, d)
                loads.append(mat_load(trial, wrench))
        else:
            advance(m, d, nstep=2)
        ticks += 1

    with ExitStack() as stack:
        if task in TRAY_TASKS:
            servo = trial.drive.loaded_command

            def loaded(data, target):
                # The integral and velocity filters run once per command, even
                # when the contact solver takes two steps per command.
                model.opt.timestep = period
                try:
                    return servo(data, target)
                finally:
                    model.opt.timestep = period / 2

            stack.enter_context(patch.object(trial.drive, "loaded_command", loaded))
        stack.enter_context(patch.object(mj, "mj_step", integrate))
        model.opt.timestep = period / 2
        try:
            yield loads
            if not ticks or abs(trial.data.time - start - ticks * period) > 1e-8:
                raise ValueError("Half-step integration changed the control clock")
        finally:
            model.opt.timestep = period


def rollout(task, case, config, *, refined, profile=None):
    track = TASKS[task].default_track
    prompt = default_prompt(task, "classic")
    act = _baseline(POLICIES[task], case, track, task)
    trial = make_trial(
        track,
        case.layout,
        task=task,
        robot=config["robot"],
        arm=config["arm"],
        palm_profile=profile,
    )
    with closing(trial), ExitStack() as stack:
        loads = stack.enter_context(half_step(trial, task)) if refined else None
        if task == BALANCE:
            m = trial.model
            ids = np.flatnonzero((m.geom_bodyid == m.body("hand").id) & (m.geom_contype != 0))
            names = [m.mesh(m.geom_dataid[i]).name for i in ids]
            expected = [f"palm_segment_{i}" for i in range(34)] if profile else ["collision_hand"]
            if names != expected:
                raise ValueError(f"{case.id} loaded the wrong palm geometry")
        actions, moved, reset = [], None, None
        while not trial.done:
            obs = observation(
                trial, track, prompt, len(actions), moved, not actions and not refined, task=task
            )
            if "rgb" in obs:
                reset = obs["rgb"].copy()
            action = act(obs)
            if isinstance(action, str) and action == "stop":
                break
            value, moved = apply(trial, track, action, task=task)
            actions.append(value)
        result = finish(case, trial, track, actions, task=task)
        keys = ("id", "success", "reason", "steps", "time_s", "scene_sha256")
        row = {key: result[key] for key in keys}
        row.update(
            gravity_m_s2=trial.model.opt.gravity.tolist(),
            step_ms=1000 * trial.model.opt.timestep,
            warnings=int(trial.data.warning.number.sum()),
            commands_sha256=sha256(json.dumps(actions, allow_nan=False).encode()).hexdigest(),
        )
        if task == BALANCE:
            row.update(
                palm_profile=profile or "urdf",
                final_angle_deg=result["final_angle_deg"],
                controller_peak_mat_normal_n=result["peak_mat_normal_n"],
                controller_peak_mat_20ms_n=result["peak_mat_20ms_n"],
                peak_mat_normal_n=result["peak_mat_normal_n"],
                peak_mat_20ms_n=result["peak_mat_20ms_n"],
            )
            if loads is not None:
                width = round(0.020 / trial.model.opt.timestep)
                row["peak_mat_normal_n"] = round(max(loads, default=0.0), 4)
                row["peak_mat_20ms_n"] = None
                if len(loads) >= width:
                    means = np.convolve(loads, np.ones(width) / width, mode="valid")
                    row["peak_mat_20ms_n"] = round(float(means.max()), 4)
        return row, reset


def check(task, out):
    config = robot_config(*select_robot(task=task), task=task)
    cases = sorted(task_cases(task, "smoke", None), key=lambda case: case.variant)
    if [case.variant for case in cases] != ["A", "B"] or cases[0].seed != cases[1].seed:
        raise ValueError(f"{task} smoke must contain a single pair")
    report = {
        "task": task,
        "robot": default_robot(task),
        "robot_sha256": config["robot_sha256"],
        "track": TASKS[task].default_track,
        "policy": POLICIES[task],
        "privileged": POLICIES[task] == "oracle",
        "mujoco": mj.__version__,
        "seed": cases[0].seed,
        "episodes": len(cases),
        "notes": NOTES[task] + " Half step reruns the controller at its original cadence.",
        "runs": {},
    }
    profiles = (None, palm.PROFILE) if task == BALANCE else (None,)
    for profile in profiles:
        for refined in (False, True):
            prefix = ("segmented_" if profile else "") + ("half_step_" if refined else "")
            label = prefix.rstrip("_") or "stock"
            rows = []
            for case in cases:
                row, rgb = rollout(task, case, config, refined=refined, profile=profile)
                if not refined:
                    if (
                        rgb.dtype != np.uint8
                        or rgb.ndim != 3
                        or rgb.shape[2] != 3
                        or not np.ptp(rgb)
                    ):
                        raise ValueError(f"{case.id} returned an invalid reset image")
                    row["reset_pixels_sha256"] = sha256(rgb.tobytes()).hexdigest()
                    if profile is None and case.variant == "A":
                        path = out / f"{task}.png"
                        Image.fromarray(rgb).save(path)
                        report["reset_rgb_sha256"] = sha256(path.read_bytes()).hexdigest()
                rows.append(row)
            report["runs"][label] = rows
            report[prefix + "successes"] = sum(int(r["success"]) for r in rows)
            report[prefix + "warnings"] = sum(r["warnings"] for r in rows)

    runs = report["runs"]
    first = runs["stock"][0]
    report["gravity_m_s2"] = first["gravity_m_s2"]
    report["step_ms"] = first["step_ms"]
    report["half_step_ms"] = runs["half_step"][0]["step_ms"]
    for label, rows in runs.items():
        dt = first["step_ms"] / (2 if label.endswith("half_step") else 1)
        reference = runs["segmented" if label.startswith("segmented") else "stock"]
        for i, row in enumerate(rows):
            if row["gravity_m_s2"] != first["gravity_m_s2"] or row["step_ms"] != dt:
                raise ValueError(f"Inconsistent physics settings for {task} {label}")
            if row["scene_sha256"] != reference[i]["scene_sha256"]:
                raise ValueError(f"Different scenes at the two integration steps for {row['id']}")
            if task == BALANCE and row["commands_sha256"] != runs["stock"][i]["commands_sha256"]:
                raise ValueError(f"Different placement commands for {row['id']}")
    if task == BALANCE:
        report["same_reset_pixels"] = all(
            stock["reset_pixels_sha256"] == segmented["reset_pixels_sha256"]
            for stock, segmented in zip(runs["stock"], runs["segmented"], strict=True)
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    reports = []
    failed = False
    for task in POLICIES:
        row = check(task, out)
        reports.append(row)
        if row["gravity_m_s2"] != [0.0, 0.0, -9.81]:
            print(f"{task} unexpected gravity {row['gravity_m_s2']}", flush=True)
            failed = True
        for label, rows in row["runs"].items():
            successes = sum(int(r["success"]) for r in rows)
            warnings = sum(r["warnings"] for r in rows)
            failed |= successes != len(rows) or warnings > 0
            print(f"{task} {label} {successes}/{len(rows)} warnings {warnings}", flush=True)
    dump(out / "pairs.json", reports)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
