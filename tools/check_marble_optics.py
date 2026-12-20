"""Audit SO-101 precision Marble Maze RGB and save matched policy frames.

Run python tools/check_marble_optics.py --out runs/marble-optics.json.
Requires a working MuJoCo renderer. No model or network access is needed.
"""

import argparse
import json
import platform
from contextlib import closing
from hashlib import sha256
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np
import PIL
from marble_maze.control import LIFT, MAX_TILT, MarbleReference, MarbleTrial, camera_readings
from marble_maze.layout import START, xy
from marble_maze.precision import precision_pair
from marble_maze.scene import RADIUS
from PIL import Image

from reasoning_bench import __version__
from reasoning_bench.protocol import MARBLE
from reasoning_bench.robots import select_robot

SEEDS = (0, 1, 2, 364, 401, 500, 833, 53, 249, 686, 1141)
ANGLES = [(0, 0), *product((-MAX_TILT, MAX_TILT), repeat=2)]


def save(folder, name, rgb):
    Image.fromarray(rgb).save(folder / name)
    return {"file": f"{folder.name}/{name}", "rgb_sha256": sha256(rgb.tobytes()).hexdigest()}


def difference(a, b):
    delta = np.abs(a.astype(np.int16) - b).max(axis=2)
    return {"different_pixels": int(np.count_nonzero(delta)), "max_channel_delta": int(delta.max())}


def motion(arm, mode, folder):
    """Drive both simulations with the same actions, including pickup and braking."""
    layout = precision_pair(0)[0]
    controller = MarbleReference(layout)
    samples = []
    with (
        closing(MarbleTrial(layout, arm=arm, occlusion=mode)) as old,
        closing(MarbleTrial(layout, arm=arm, occlusion=mode, camera_only=True)) as new,
    ):
        errors = []
        for step in range(35):
            if step in (0, 26, 34):
                sensors = {"proprio": new.proprio(), "wrist_load_n": new.wrist_loads()}
                before, after = old.image(), camera_readings(new, sensors)["rgb"]
                samples.append(
                    {
                        "step": step,
                        "before": save(folder, f"{mode}-{step}-before.png", before),
                        "after": save(folder, f"{mode}-{step}-after.png", after),
                        **difference(before, after),
                    }
                )
            action = controller.act(
                {"grasped": old.grasped, "proprio": old.proprio(), "marble": old.marble()}
            )
            old.step(action)
            new.step(action)
            for field in ("qpos", "qvel"):
                if not np.array_equal(getattr(old.data, field), getattr(new.data, field)):
                    errors.append([step + 1, field])
        return {
            "same_scene_xml": old.scene_hash == new.scene_hash,
            "steps": new.steps,
            "state_mismatches": errors,
            "samples": samples,
        }


def pose(trial, angles, cell=START):
    """Static optical probe only. No robot action is scored at this pose."""
    tray = trial.data.joint("tray").qpos
    tray[2] = LIFT
    mj.mju_euler2Quat(tray[3:], np.array([*angles, 0.0]), "xyz")
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, tray[3:])
    trial.data.joint("marble").qpos[:3] = tray[:3] + rotation.reshape(3, 3) @ [*xy(cell), RADIUS]
    mj.mj_forward(trial.model, trial.data)
    return trial.image()


def occlusion(arm, folder):
    def camera(layout, mode):
        return closing(MarbleTrial(layout, arm=arm, occlusion=mode, camera_only=True))

    gates, ball = [], []
    for seed in SEEDS:
        a, b = precision_pair(seed)
        with camera(a, "hard") as left, camera(b, "hard") as right:
            for angles in ANGLES:
                rgb = pose(left, angles)
                diff = difference(rgb, pose(right, angles))
                gates.append({"seed": seed, "tilt_rad": angles, **diff})
                if seed == 0 and angles == (MAX_TILT, MAX_TILT):
                    extreme = save(folder, "hard-extreme.png", rgb)

    layout = precision_pair(0)[0]
    for mode in ("simple", "partial", "medium", "hard"):
        cells = ((3, 3), (4, 3)) if mode == "hard" else ((2, 2), (3, 2))
        with camera(layout, mode) as t:
            for angles in ANGLES:
                diff = difference(pose(t, angles, cells[0]), pose(t, angles, cells[1]))
                ball.append({"mode": mode, "cells": cells, "tilt_rad": angles, **diff})
    # A stale or blank renderer would pass the hidden-object comparisons.
    with camera(layout, "none") as t:
        visible = difference(pose(t, (0, 0), (2, 2)), pose(t, (0, 0), (3, 2)))
    return {
        "hard_gate_pairs": gates,
        "hidden_ball": ball,
        "visible_ball": visible,
        "sample": extreme,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    folder = out.with_name(out.stem + "-samples")
    if out.exists() or folder.exists():
        parser.error("Choose a new report and sample directory")
    folder.mkdir(parents=True)
    _, arm = select_robot("so101", task=MARBLE)
    trials = {mode: motion(arm, mode, folder) for mode in ("none", "medium", "hard")}
    checks = occlusion(arm, folder)
    passed = (
        all(t["same_scene_xml"] and not t["state_mismatches"] for t in trials.values())
        and all(s["different_pixels"] for t in trials.values() for s in t["samples"])
        and checks["visible_ball"]["different_pixels"] > 0
        and not any(
            s["different_pixels"] for s in checks["hard_gate_pairs"] + checks["hidden_ball"]
        )
    )
    report = {
        "scope": "Paired SO-101 arms on precision 0A for motion and ball checks. "
        "Before uses legacy RGB, after uses camera-only RGB. Gate checks compare A/B. "
        "All occlusion probes are static poses, not rollouts. Hashes cover raw RGB bytes.",
        "versions": {
            "reasoning_bench": __version__,
            "python": platform.python_version(),
            "mujoco": mj.__version__,
            "numpy": np.__version__,
            "pillow": PIL.__version__,
        },
        "motion": trials,
        "occlusion": checks,
        "passed": passed,
    }
    with out.open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
    print("Marble optics", "passed" if passed else "failed")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
