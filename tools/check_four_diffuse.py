"""Separate changes in ball centres from unobservable sphere rotation.

    python -m tools.check_four_diffuse --out results.json --frames images

Uses OpenGL. The two diagnostic substitutions affect a copy of the visual
poses only. Saved frames always come from unmodified physical trajectories.
"""

import argparse
import json
from contextlib import ExitStack, closing
from copy import copy
from pathlib import Path

import mujoco as mj
import numpy as np
from four_marbles import layout, stagger
from four_marbles.inertia import SHELLS
from four_marbles.servo import FourServoTrial
from PIL import Image

from examples.four_servo import ASSIGNMENTS, marbles
from reasoning_bench.robots import select_robot
from tools.check_four_inertia import commands
from tools.compare_four_optics import state

PIXELS_PER_M = 640 / 0.335


def difference(a, b):
    delta = np.abs(a.astype(np.int16) - b).max(axis=2)
    return {
        "pixels": int(np.count_nonzero(delta)),
        "over_8": int(np.count_nonzero(delta > 8)),
        "peak": int(delta.max()),
    }


def substitute(trial, other, field, ids):
    """Replace only the visual centres or only the visual rotations at this instant."""
    view = copy(trial)
    view.data = copy(trial.data)
    getattr(view.data, field)[ids] = getattr(other.data, field)[ids]
    return view.image()


def track(rgb, centres):
    """Fit the public orange mask using the known overhead calibration.

    Match unlabeled detections to projected centres offline, after segmentation.
    """
    axes = np.diag([1, -1]) / PIXELS_PER_M
    points = marbles(rgb, np.zeros(2), lambda _: (320.0, axes))
    if points is None:
        raise ValueError("Four orange discs could not be fitted")
    assignments = points[ASSIGNMENTS]
    cost = ((assignments - centres) ** 2).sum(axis=(1, 2))
    return assignments[np.argmin(cost)]


def max_distance(a, b):
    return float(np.linalg.norm(a - b, axis=-1).max())


def measure(twins, frames, label):
    a, b = twins
    before = [state(t) for t in twins]
    ids = [a.model.geom(f"marble_{i}").id for i in range(4)]
    centres, fits, images = [], [], []
    for t, pattern in zip(twins, SHELLS, strict=True):
        t.capture()
        stamp, image = t.exposures[-1]
        if stamp != 50 * a.steps or image.shape != (640, 640, 3) or image.dtype != np.uint8:
            raise ValueError("Unexpected frame calibration or time")
        if frames:
            Image.fromarray(image).save(frames / f"{label}-{a.steps}-{pattern}.png")
        cam = t.data.camera("top")
        xy = ((t.data.geom_xpos[ids] - cam.xpos) @ cam.xmat.reshape(3, 3))[:, :2]
        centres.append(xy)
        fits.append(track(image, xy))
        images.append(image)
    result = {
        "step": a.steps,
        "true_shift_px": round(PIXELS_PER_M * max_distance(*centres), 6),
        "max_fit_error_mm": round(1000 * max_distance(np.array(centres), fits), 6),
        "fit_shift_px": round(PIXELS_PER_M * max_distance(*fits), 6),
        "twins": difference(*images),
    }
    if a.steps:
        for name, field in (("spin_only", "geom_xmat"), ("centres_only", "geom_xpos")):
            result[name] = difference(images[0], substitute(a, b, field, ids))
        if a.camera == "diffuse" and result["spin_only"]["pixels"]:
            raise ValueError(f"Sphere orientation changed the diffuse exposure at {a.steps}")
    elif result["twins"]["pixels"]:
        raise ValueError("The matched reset leaked the pattern")
    if before != [state(t) for t in twins]:
        raise ValueError("Observation changed physical state")
    return result


def compare(board, name, frames=None, cameras=(None, "skylight", "diffuse")):
    _, arm = select_robot("so101", task="four-marbles")
    views = {}
    reference = None
    for camera in cameras:
        label = camera or "classic"
        history = []
        views[label] = []
        with ExitStack() as stack:
            twins = [
                stack.enter_context(
                    closing(
                        FourServoTrial(
                            board,
                            arm=arm,
                            camera=camera,
                            wrist_sensors=True,
                            union_deck=True,
                            pattern=pattern,
                        )
                    )
                )
                for pattern in SHELLS
            ]
            for k, action in enumerate([None, *commands()]):
                if action is not None:
                    for t in twins:
                        t.step(action)
                        if t.done or t.data.warning.number.any():
                            raise ValueError(f"Invalid trajectory at {k}")
                history.append([state(t) for t in twins])
                if k in (0, 1, 29, 41):
                    views[label].append(measure(twins, frames, f"{name}-{label}"))
        if reference is not None and history != reference:
            raise ValueError("Optical settings changed the trajectory or wrist signals")
        reference = history
    return views


def audit(frames=None):
    if frames:
        frames.mkdir(parents=True, exist_ok=True)
    return {
        "mujoco": mj.__version__,
        "conditions": "Matched shell patterns with identical controls. Pickup through 29, pitch through 41.",
        "metrics": "Peak is maximum absolute RGB channel difference. Over 8 counts pixels above 8 levels. The spin and centre substitutions are independent and are not additive.",
        "pixel_pitch_mm": 1000 / PIXELS_PER_M,
        "corners_2A": compare(layout.pair(2)[0], "corners", frames),
        "stagger_0A": compare(stagger.pair(0)[0], "stagger", frames),
        "shallow_0A": compare(stagger.shallow(0)[0], "shallow", frames),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--frames", type=Path)
    args = cli.parse_args()
    report = audit(args.frames)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
