"""Intervene on one photograph or one measured force pair on the enclosed rig."""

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
from lab.experiment import completion_prompt, decision_request, picture, sense
from lab.keyhole_track import Passage, build, enclosed, transient
from lab.pads import PadFeedback, TransientPads
from PIL import Image

from examples.feel_key import IgnoreTouch, Policy
from tools.check_keyhole import TASK, replay


def fingerprint(obj):
    return sha256(json.dumps(obj, allow_nan=False).encode()).hexdigest()


def collect(seed, renderer, save=None):
    """Measure a real probe and check everything available before it."""
    design = build(TASK, seed, 3)
    design.prompt = completion_prompt(design.prompt, "withdraw-165mm")
    if list(design.cameras) != ["side"]:
        raise ValueError("Expected one oblique camera")
    with closing(Trial(design)) as t:
        t.budget *= max(map(len, design.skills.values()))
        pads = TransientPads if transient(seed) else PadFeedback
        t.pads = pads(t.model, t.dt)
        t.on_step = Passage(t, seed, 3, None)
        history, requests, scenes, frames = [], [], [], {}
        actor = Policy()
        for i in range(10):
            if i < 9:
                public = [
                    decision_request(t, history, m, None, camera_only=True)
                    for m in ("joints", "servo")
                ]
                requests.append(fingerprint(public))
                scenes.append(fingerprint(cameras.snapshot(t)))
            if i in (0, 5, 8) or (i == 9 and save is not None):
                frames[i] = (
                    cameras.cycles(t, ["side"])[0] if renderer == "cycles" else picture(t, "side")
                )
                if save is not None:
                    save.mkdir(parents=True, exist_ok=True)
                    with (save / f"{seed}-{i}-side.png").open("xb") as file:
                        file.write(frames[i])
            if i == 9:
                probe = json.loads(
                    decision_request(t, history, "joints", None, camera_only=True)[1]
                )
                break
            obs = {}
            if i == 0:
                spec = json.loads(public[0][1])
                initial = {k: spec[k] for k in ("waypoint_library", "waypoint_xyz_mm")}
                initial["prompt"] = spec["goal"]
                obs = initial
            if i == 5:
                obs = {"rgb_side": np.asarray(Image.open(io.BytesIO(frames[i])))}
            cmd = actor.act(obs)
            t.act(cmd)
            if t.error:
                raise ValueError(f"{seed} failed on command {i + 1} with {t.error}")
            history.append({"action": cmd, "after": sense(t)})
        return {
            "initial": initial,
            "requests": requests,
            "scenes": scenes,
            "prefix": [h["action"] for h in history],
            "frames": frames,
            "pads": probe["pad_history"][-1]["normal_n"],
        }


def controller(initial, frame, normals, mode):
    """Give the actor only the variables under test, in chronological order."""
    actor = IgnoreTouch() if mode == "ignore-touch" else Policy()
    obs = {
        0: initial,
        5: {"rgb_side": np.asarray(Image.open(io.BytesIO(frame)))},
        9: {"pad_history": [{"normal_n": normals}]},
    }
    commands = []
    for i in range(25):
        if i == 9 and mode == "swap-flange":
            # Never invent a force reading after the misaligned insertion.
            break
        cmd = actor.act(obs.get(i, {}))
        if cmd == "stop":
            break
        commands.append(cmd)
    if len(commands) != (9 if mode == "swap-flange" else 20):
        raise ValueError("Unexpected motor budget")
    return actor, commands


def cases(base, renderer, save=None):
    if base % 4 or not enclosed(base):
        raise ValueError("Expected a complete enclosed quartet")
    samples = {i: collect(i, renderer, save) for i in range(base, base + 4)}
    for seed, sample in samples.items():
        twin = samples[seed ^ 1]
        if sample["initial"] != samples[base]["initial"]:
            raise ValueError("Different initial public options")
        if sample["requests"][:6] != samples[base]["requests"][:6]:
            raise ValueError(f"Flange offset leaked through pickup telemetry at {seed}")
        for field in ("requests", "scenes", "prefix"):
            if sample[field] != twin[field]:
                raise ValueError(f"Gate order visible before probe in {field} at {seed}")
        if any(sample["frames"][i] != twin["frames"][i] for i in (0, 5, 8)):
            raise ValueError(f"Gate order changes camera image at {seed}")
        if sample["pads"] == twin["pads"]:
            raise ValueError("Probe produced identical normal readings")
        if sample["frames"][5] == samples[seed ^ 2]["frames"][5]:
            raise ValueError("Cannot distinguish the flange offsets")
        for mode in ("matched", "swap-flange", "swap-touch", "ignore-touch"):
            image_seed = seed ^ (2 if mode == "swap-flange" else 0)
            touch_seed = (
                seed ^ int(mode == "swap-touch") if mode in ("matched", "swap-touch") else None
            )
            normals = samples[touch_seed]["pads"] if touch_seed is not None else None
            image_case = samples[image_seed]
            frame = image_case["frames"][5]
            actor, commands = controller(sample["initial"], frame, normals, mode)
            if commands[:9] != image_case["prefix"]:
                raise ValueError("Probe differs from the measured prefix")
            info = {
                "renderer": renderer,
                "preprobe_requests_sha256": fingerprint(sample["requests"]),
                "preprobe_scenes_sha256": fingerprint(sample["scenes"]),
                "side_source": image_seed,
                "side_sha256": sha256(frame).hexdigest(),
                "touch_source": touch_seed,
                "normal_n": normals,
                "estimate_mm": actor.eccentricity,
                "sill_side": actor.raised_side,
                "actions_sha256": fingerprint(commands),
            }
            for dt in (0.002, 0.001):
                yield seed, 3, dt, mode, commands, info


def check(args):
    record = replay(args)
    if record["mode"] == "swap-flange" and record["outcome"] not in ("overload", "gate_limit"):
        raise ValueError("The wrong image reached the probe. Measure a new reading before grading.")
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--start", type=int, default=160)
    cli.add_argument("--groups", type=int, default=1)
    cli.add_argument("--renderer", choices=("mujoco", "cycles"), default="mujoco")
    cli.add_argument("--save", type=Path)
    args = cli.parse_args()
    stop = args.start + 4 * args.groups
    if (
        args.groups < 1
        or args.start % 4
        or not all(enclosed(i) for i in range(args.start, stop, 4))
    ):
        cli.error("Use complete quartets within seeds 160–175, 192–207 or 224–239")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream, ProcessPoolExecutor(2) as pool:
        for base in range(args.start, stop, 4):
            for row in pool.map(check, cases(base, args.renderer, args.save)):
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
