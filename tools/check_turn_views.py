"""Measure the effect of replacing one photograph of a lifted offset key."""

import argparse
import io
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np
from lab import cameras
from lab.core import Trial
from lab.experiment import completion_prompt, decision_request, picture
from lab.keyhole_track import build, eccentricity
from lab.pads import PadFeedback
from PIL import Image

from examples.turn_key import Policy
from tools.check_keyhole import TASK, replay


def collect(seed, renderer, save=None):
    """Use only the initial public options and the two views after command five."""
    design = build(TASK, seed, 3)
    design.prompt = completion_prompt(design.prompt, "withdraw-165mm")
    with closing(Trial(design)) as t:
        t.budget *= max(map(len, design.skills.values()))
        t.pads = PadFeedback(t.model, t.dt)
        public = decision_request(t, [], "joints", None, camera_only=True)[1]
        initial = json.loads(public)
        obs = {k: initial[k] for k in ("waypoint_library", "waypoint_xyz_mm")}
        obs["prompt"] = initial["goal"]
        for cmd in obs["waypoint_library"]["lift"]:
            t.act(cmd)
            if t.error:
                raise ValueError(f"Failed pickup at {seed}")
        views = ("side", "detail")
        frames = (
            cameras.cycles(t, views) if renderer == "cycles" else [picture(t, v) for v in views]
        )
        if save is not None:
            save.mkdir(parents=True, exist_ok=True)
            for view, frame in zip(views, frames, strict=True):
                with (save / f"{seed}-5-{view}.png").open("xb") as file:
                    file.write(frame)
        return obs, frames


def controller(initial, side, front):
    actor = Policy()
    history = []
    lift = initial["waypoint_library"]["lift"]
    for i in range(25):
        obs = initial if i == 0 else {}
        if i == len(lift):
            obs = {
                "prompt": initial["prompt"],
                "rgb_side": np.asarray(Image.open(io.BytesIO(side))),
                "rgb_detail": np.asarray(Image.open(io.BytesIO(front))),
            }
        action = actor.act(obs)
        if action == "stop":
            break
        history.append(action)
    if history[: len(lift)] != lift or len(history) != 17:
        raise ValueError("Unexpected action count or initial probe")
    return actor, history


def cases(base, renderer, save=None):
    scenes = {i: collect(i, renderer, save) for i in range(base, base + 4)}
    for seed, (initial, frames) in scenes.items():
        if any(other != initial for other, _ in scenes.values()):
            raise ValueError("Prompt or public calibration grid reveals the hidden configuration")
        for mode, side_idx, front_idx in (
            ("matched", seed, seed),
            ("swap-flange", seed ^ 2, seed),
            ("swap-gates", seed, seed ^ 1),
        ):
            side, front = scenes[side_idx][1][0], scenes[front_idx][1][1]
            if mode != "matched" and [side, front] == list(frames):
                raise ValueError("Images did not change")
            actor, commands = controller(initial, side, front)
            info = {
                "renderer": renderer,
                "side_source": side_idx,
                "front_source": front_idx,
                "side_sha256": sha256(side).hexdigest(),
                "front_sha256": sha256(front).hexdigest(),
                "actions_sha256": sha256(json.dumps(commands).encode()).hexdigest(),
                "estimate_mm": actor.eccentricity,
                "sill_side": actor.raised_side,
                "midpoint_mm": actor.midpoint,
            }
            for dt in (0.002, 0.001):
                yield seed, 3, dt, mode, commands, info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--start", type=int, default=128)
    cli.add_argument("--groups", type=int, default=1)
    cli.add_argument("--renderer", choices=("mujoco", "cycles"), default="mujoco")
    cli.add_argument("--save", type=Path)
    args = cli.parse_args()
    stop = args.start + 4 * args.groups
    if (
        args.groups < 1
        or args.start % 4
        or not eccentricity(args.start)
        or not eccentricity(stop - 1)
    ):
        cli.error("Use complete quartets within seeds 128–143")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream, ProcessPoolExecutor(2) as pool:
        for base in range(args.start, stop, 4):
            for row in pool.map(replay, cases(base, args.renderer, args.save)):
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
