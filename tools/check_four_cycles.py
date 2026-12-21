"""Measure registration, reflections and reset parity on actual Cycles policy RGB.

    python -m tools.check_four_cycles --maze all --frames views --out results.json

The pose is used offline to locate calibration patches. Neither the projected
points nor the diagnostic results enter the camera, policy or motion stream.
"""

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from four_marbles import layout, stagger
from four_marbles.scene import HALF_WIDTH
from four_marbles.servo import FourServoTrial
from marble_maze import cycles
from PIL import Image

from reasoning_bench.robots import select_robot
from tools.check_four_inertia import commands
from tools.compare_four_optics import state

BOARDS = {
    "stagger": stagger.pair,
    "classic": layout.pair,
    "shallow": stagger.shallow,
    "deflect": stagger.deflect,
}


def project(t, points):
    """Project world points into the square RGB sensor using MuJoCo calibration."""
    camera = t.data.camera("top")
    x, y, z = np.moveaxis((points - camera.xpos) @ camera.xmat.reshape(3, 3), -1, 0)
    focal = (cycles.WIDTH / 2) / np.tan(np.deg2rad(t.model.camera("top").fovy[0] / 2))
    return cycles.WIDTH / 2 + np.stack((x, -y), axis=-1) * (focal / -z)[..., None]


def metrics(t, board, rgb):
    d = t.data
    xyz = np.stack([d.geom(f"marble_{i}").xpos for i in range(4)])
    errors, shadows = [], []
    y, x = np.mgrid[-13:14, -13:14]
    for u, v in project(t, xyz):
        i, j = int(u), int(v)
        patch = rgb[j - 13 : j + 14, i - 13 : i + 14].astype(float)
        du, dv = x + i + 0.5 - u, y + j + 0.5 - v
        r, g, b = patch.transpose(2, 0, 1)
        ball = (r - g > 45) & (r - b > 55)
        if ball.sum() < 70:
            raise ValueError("Missing orange ball at the expected location")
        errors.append(np.hypot(du[ball].mean(), dv[ball].mean()))
        ring = (np.hypot(du, dv) >= 10) & (np.hypot(du, dv) <= 12)
        shadows.append(np.ptp(np.percentile(patch[ring].mean(axis=-1), (10, 90))))
    h = layout.WIDE_HALF_WIDTH if board.shallow_pair else HALF_WIDTH
    offsets = h * 0.58 * np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
    ranges, peaks = [], []
    for centre, depth in zip(board.pockets, board.depths(), strict=True):
        local = np.column_stack((centre + offsets, np.full(4, -depth * 0.42)))
        xy = project(t, local @ d.xmat[t.board].reshape(3, 3).T + d.xpos[t.board])
        samples = np.stack([rgb[j - 1 : j + 2, i - 1 : i + 2] for i, j in xy.astype(int)])
        ranges.append(np.ptp(samples.mean(axis=(1, 2, 3))))
        peaks.append(int(samples.max()))
    return {
        "max_ball_centre_error_px": round(float(max(errors)), 4),
        "min_ball_ring_contrast": round(float(min(shadows)), 2),
        "facet_contrast": np.round(ranges, 2).tolist(),
        "facet_peak": peaks,
        "clipped_channels": int((rgb == 255).sum()),
    }


def trial(board, arm, pattern):
    return closing(
        FourServoTrial(
            board,
            arm=arm,
            camera="perspective",
            renderer="cycles",
            wrist_sensors=True,
            union_deck=True,
            pattern=pattern,
        )
    )


def verify(name, frames=None):
    """Replay the same pickup and pitch and verify an exact matched reset."""
    _, arm = select_robot("so101", task="four-marbles")
    board = BOARDS[name](0)[0]
    views = []
    with cycles.exposure_cache() as stats:
        with trial(board, arm, "diagonal") as t:
            for k, action in enumerate([None, *commands()]):
                if action is not None:
                    t.step(action)
                if t.done or t.data.warning.number.any():
                    raise ValueError("Invalid physical trajectory")
                if k not in (0, 29, 41):
                    continue
                before = state(t)
                t.capture()
                stamp, rgb = t.exposures[-1]
                if not k:
                    reset = rgb.copy()
                if state(t) != before or t.cameras.top is not None or stamp != 50 * k:
                    raise ValueError("Changed state, time or renderer")
                if frames:
                    Image.fromarray(rgb).save(frames / f"{name}-{k}.png")
                views.append(
                    dict(
                        step=k,
                        state_sha256=before,
                        rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                        **metrics(t, board, rgb),
                    )
                )
        with trial(board, arm, "opposite") as twin:
            # Cache hits require exact scene bytes and a byte-identical pose.
            if not np.array_equal(reset, twin.image()) or stats != {"hits": 1, "misses": 1}:
                raise ValueError("The matched reset changed the optical inputs")
    return {"matched_reset_cache": stats, "views": views}


def audit(maze="shallow", frames=None):
    if frames:
        frames.mkdir(exist_ok=True, parents=True)
    return {
        "mujoco": mj.__version__,
        "width": cycles.WIDTH,
        "samples": cycles.SAMPLES,
        "seed": cycles.SEED,
        "scope": "Seed 0A. Same 29 pickup ticks then 12 pitch ticks. Paired resets use the exact-input cache. No bitwise repeatability claim for fresh renders.",
        "metrics": "Orange-mask centroid error near projected centres. Contrast uses mean RGB, 90th minus 10th percentile on a 10 to 12 px ring, and brightest minus darkest of four facet patches.",
        "boards": {name: verify(name, frames) for name in (BOARDS if maze == "all" else [maze])},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--frames", type=Path)
    cli.add_argument("--maze", choices=(*BOARDS, "all"), default="shallow")
    args = cli.parse_args()
    report = audit(args.maze, args.frames)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
