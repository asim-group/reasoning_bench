"""Reproduce the two calibrated Four Marbles observations on fixed joint histories.

    python -m tools.compare_four_optics --union-deck --frames views --out comparison.json

The rim and seated starts are synthetic calibration poses. Simulated positions
are only used to locate the image patches offline, never to control the robot.
"""

import argparse
import json
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from four_marbles.layout import pair
from four_marbles.scene import HALF_WIDTH
from four_marbles.servo import FourServoTrial
from PIL import Image

from examples.servo_marble import CARRY, PITCH, ROLL, pickup
from reasoning_bench.robots import select_robot


def state(trial):
    spec = mj.mjtState.mjSTATE_INTEGRATION
    data = np.empty(mj.mj_stateSize(trial.model, spec))
    mj.mj_getState(trial.model, trial.data, data, spec)
    h = sha256(data.tobytes())
    for arr in (trial.wrenches, trial.model.geom_contype, trial.model.geom_conaffinity):
        h.update(arr.tobytes())
    return h.hexdigest()


def measure(t, rgb, layout):
    """Report support shadows and facet brightness on the level, empty-pocket view."""
    cam = t.data.camera("top")
    scale = len(rgb) / t.model.camera("top").fovy[0]
    gray = rgb.mean(axis=2)

    def xy(world):
        p = (world - cam.xpos) @ cam.xmat.reshape(3, 3)
        return np.floor(len(rgb) / 2 + scale * np.array([p[0], -p[1]])).astype(int)

    shadows, facets = [], []
    for i, pocket in enumerate(layout.pockets):
        u, v = xy(t.data.geom(f"marble_{i}").xpos)
        # The ball radius is 11.46 pixels. Compare opposing clear-deck strips.
        lit = gray[v - 15 : v - 12, u - 3 : u + 4]
        shade = gray[v + 12 : v + 15, u - 3 : u + 4]
        shadows.append(round(float(lit.mean() - shade.mean()), 2))
        # Sample each of the four physical slopes at 5.2 mm from the apex.
        values = []
        z = -layout.depth * (1 - 0.0052 / HALF_WIDTH)
        for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            local = [pocket[0] + 0.0052 * dx, pocket[1] + 0.0052 * dy, z]
            x, y = xy(t.data.xpos[t.board] + t.data.xmat[t.board].reshape(3, 3) @ local)
            values.append(gray[y - 1 : y + 2, x - 1 : x + 2].mean())
        facets.append(round(float(np.ptp(values)), 2))
    return {"ball_shadow_gray": shadows, "seat_facet_range_gray": facets}


def capture(t, layout, label, frames):
    before = state(t)
    t.capture()
    stamp, rgb = t.exposures[-1]
    if state(t) != before or rgb.shape != (640, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Unexpected camera result for {label}")
    if frames:
        Image.fromarray(rgb).save(frames / f"{label}-{t.camera or 'classic'}.png")
    result = {
        "step": t.steps,
        "time_ms": stamp,
        "state_sha256": before,
        "rgb_sha256": sha256(rgb.tobytes()).hexdigest(),
        "clipped_channels": int(np.count_nonzero(rgb == 255)),
        "occupied": sum(t.occupied()),
    }
    if label == "pickup":
        result.update(measure(t, rgb, layout))
    return result


def compare(seed=0, variant="A", union_deck=False, frames=None):
    board = pair(seed)[("A", "B").index(variant)]
    rim = tuple((x - np.copysign(HALF_WIDTH, x), y) for x, y in board.pockets)
    _, arm = select_robot("so101", task="four-marbles")
    if frames:
        frames.mkdir(exist_ok=True, parents=True)
    views = {}
    for kind, layout, count in (
        ("cluster", board, 49),
        ("rim", replace(board, marbles=rim), 0),
        ("seated", replace(board, marbles=board.pockets), 32),
    ):
        commands = []
        for camera in (None, "skylight"):
            with closing(
                FourServoTrial(
                    layout, arm=arm, camera=camera, wrist_sensors=True, union_deck=union_deck
                )
            ) as t:
                for k in range(count + 1):
                    if kind == "cluster" and t.done:
                        raise ValueError(f"Failed pickup or tilt at step {k}: {t.reason}")
                    if k == count or t.done:
                        if kind == "seated" and not all(t.occupied()):
                            raise ValueError("Calibration marbles did not settle")
                        label = "tilt" if kind == "cluster" else kind
                    elif kind == "cluster" and k in (0, 32):
                        label = "reset" if k == 0 else "pickup"
                    else:
                        label = None
                    if label:
                        item = capture(t, layout, label, frames)
                        samples = views.setdefault(label, {})
                        if camera and item["state_sha256"] != samples["classic"]["state_sha256"]:
                            raise ValueError(f"Camera dynamics changed at {label}")
                        samples[camera or "classic"] = item
                    if t.done or k == count:
                        break
                    if not camera:
                        target = (
                            pickup(k)
                            if k < 32
                            else (CARRY + min(1.0, (k - 31) / 12) * (0.033 * PITCH + 0.034 * ROLL))
                        )
                        commands.append([1, 1, *(target - t.data.ctrl)])
                    t.step(commands[k])
    return {
        "scope": "Offline RGB calibration only. Rim and seated poses use diagnostic starts.",
        "seed": seed,
        "variant": variant,
        "union_deck": union_deck,
        "mujoco": mj.__version__,
        "views": views,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variant", choices=("A", "B"), default="A")
    parser.add_argument("--union-deck", action="store_true")
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.seed, args.variant, args.union_deck, args.frames)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
