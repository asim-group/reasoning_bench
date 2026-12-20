"""Audit panel lighting in the SO-101 camera-only Marble Maze.

Run python tools/check_panel_light.py --out runs/panel.json with working MuJoCo GL.
The adjacent panel-samples directory contains unedited 640 by 640 policy images.
"""

import argparse
import json
import platform
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from marble_maze.control import MarbleReference, MarbleTrial, camera_readings
from marble_maze.precision import precision_pair

from reasoning_bench import __version__
from reasoning_bench.protocol import MARBLE
from reasoning_bench.robots import select_robot

if __package__:
    from .check_marble_optics import ANGLES, SEEDS, difference, pose, save
else:
    from check_marble_optics import ANGLES, SEEDS, difference, pose, save


def state(trial):
    spec = mj.mjtState.mjSTATE_INTEGRATION
    values = np.empty(mj.mj_stateSize(trial.model, spec))
    mj.mj_getState(trial.model, trial.data, values, spec)
    return values


def key(trial):
    scene = trial.cameras.top.scene
    (light,) = [light for light in scene.lights[: scene.nlight] if light.castshadow]
    return light


def profile(rgb, clear):
    """Measure the upper rail shadow on oak, normalizing out grain and exposure."""
    strip = np.s_[:, 210:420]
    attenuation = (1 - rgb[strip].astype(float) / np.maximum(clear[strip], 1)).mean(axis=(1, 2))
    attenuation -= attenuation[45:56].mean()
    alpha = attenuation / attenuation[87:92].mean()
    rows = []
    for fraction in (0.1, 0.5, 0.9):
        i = np.flatnonzero(alpha[45:94] >= fraction)[0] + 45
        row = i - 1 + (fraction - alpha[i - 1]) / (alpha[i] - alpha[i - 1])
        rows.append(round(float(row), 2))
    return {"center_px": rows[1], "width_10_90_px": round(rows[2] - rows[0], 2)}


def shadow(trial, direct, panel):
    # The rail top is 13 mm above the tray origin, the oak plane is at -60 mm.
    # The light's y slope is .09 with uniform panel offsets of ±.04.
    d = trial.data
    rail = d.xpos[trial.board] + d.xmat[trial.board].reshape(3, 3) @ [0, 0.1175, 0.013]
    height = rail[2] + 0.06
    scale = 640 / 0.335
    expected_y = 319.5 - scale * (rail[1] + 0.09 * height)
    expected_width = scale * height * 0.08 * 0.8
    # A diagnostic exposure in the direct trial only, never delivered to the policy.
    light = key(trial)
    try:
        light.castshadow = False
        clear = trial.cameras.top.render()
    finally:
        light.castshadow = True
    before, after = profile(direct, clear), profile(panel, clear)
    return {
        "direct": before,
        "panel": after,
        "expected_center_px": round(float(expected_y), 2),
        "expected_width_px": round(float(expected_width), 2),
        "passed": bool(
            before["width_10_90_px"] < after["width_10_90_px"]
            and abs(after["width_10_90_px"] - expected_width) <= 2
            and abs(after["center_px"] - expected_y) <= 2
        ),
    }


def motion(arm, mode, step, folder):
    layout = precision_pair(0)[0]
    controller = MarbleReference(layout)
    options = {"arm": arm, "camera_only": True, "occlusion": mode}
    mismatch = []
    with (
        closing(MarbleTrial(layout, **options)) as direct,
        closing(MarbleTrial(layout, **options, lighting="panel")) as panel,
    ):
        for i in range(35):
            if i == step:
                start = state(panel)
                before = direct.image()
                sensors = {"proprio": panel.proprio(), "wrist_load_n": panel.wrist_loads()}
                after = camera_readings(panel, sensors)["rgb"]
                repeat = difference(after, panel.image())
                a, b = key(direct), key(panel)
                restored = np.array_equal(np.r_[a.dir, a.pos], np.r_[b.dir, b.pos])
                same_state = np.array_equal(start, state(panel))
                measurement = shadow(direct, before, after)
            action = controller.act(
                {"grasped": direct.grasped, "proprio": direct.proprio(), "marble": direct.marble()}
            )
            direct.step(action)
            panel.step(action)
            if not np.array_equal(state(direct), state(panel)):
                mismatch.append(i + 1)
        same_xml = direct.scene_hash == panel.scene_hash
        return {
            "sample_step": step,
            "direct": save(folder, f"{mode}-{step}-direct.png", before),
            "panel": save(folder, f"{mode}-{step}-panel.png", after),
            "same_xml": same_xml,
            "actions_compared": panel.steps,
            "state_mismatches": mismatch,
            "unchanged_on_render": same_state,
            "key_light_restored": restored,
            "repeat": repeat,
            "shadow": measurement,
            "passed": same_xml
            and not mismatch
            and same_state
            and restored
            and not repeat["different_pixels"]
            and measurement["passed"],
        }


def hidden(arm, folder):
    def camera(layout, mode):
        return closing(
            MarbleTrial(layout, arm=arm, occlusion=mode, camera_only=True, lighting="panel")
        )

    failures = []
    gates = balls = 0
    for seed in SEEDS:
        a, b = precision_pair(seed)
        with camera(a, "hard") as left, camera(b, "hard") as right:
            for angles in ANGLES:
                rgb = pose(left, angles)
                diff = difference(rgb, pose(right, angles))
                gates += 1
                if diff["different_pixels"]:
                    failures.append({"seed": seed, "tilt_rad": angles, **diff})
                if seed == 0 and angles == ANGLES[-1]:
                    sample = save(folder, "hard-extreme-panel.png", rgb)

    layout = precision_pair(0)[0]
    cells = {
        mode: ((3, 3), (4, 3)) if mode == "hard" else ((2, 2), (3, 2))
        for mode in ("simple", "partial", "medium", "hard")
    }
    for mode, (a, b) in cells.items():
        with camera(layout, mode) as t:
            for angles in ANGLES:
                diff = difference(pose(t, angles, a), pose(t, angles, b))
                balls += 1
                if diff["different_pixels"]:
                    failures.append({"mode": mode, "tilt_rad": angles, **diff})
    with camera(layout, "none") as t:
        visible = difference(pose(t, (0, 0), (2, 2)), pose(t, (0, 0), (3, 2)))
    return {
        "hard_gate_seeds": SEEDS,
        "tilt_rad": ANGLES,
        "hidden_ball_cells": cells,
        "hard_gate_pairs": gates,
        "hidden_ball_pairs": balls,
        "failures": failures,
        "visible_ball": visible,
        "sample": sample,
        "passed": not failures and visible["different_pixels"] > 0,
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
    trials = {
        mode: motion(arm, mode, step, folder) for mode, step in (("none", 26), ("medium", 34))
    }
    occlusion = hidden(arm, folder)
    passed = all(t["passed"] for t in trials.values()) and occlusion["passed"]
    report = {
        "scope": "SO-101 precision 0A motion and ball checks. Both trials use camera-only RGB. "
        "Occlusion probes use static poses. Shadow tolerance is 2 px on center and width. "
        "Hashes cover raw RGB bytes.",
        "versions": {
            "reasoning_bench": __version__,
            "python": platform.python_version(),
            "mujoco": mj.__version__,
            "numpy": np.__version__,
        },
        "motion": trials,
        "occlusion": occlusion,
        "passed": passed,
    }
    with out.open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
    print("Panel light", "passed" if passed else "failed")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
