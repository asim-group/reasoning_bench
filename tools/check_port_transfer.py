"""Vary only the camera reading of the port or the photographed carriage motion."""

import argparse
import io
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np
from lab.cameras import cycles
from lab.catch_transfer import START, STOP, resistance, settings
from lab.core import Trial
from lab.experiment import decision_request, picture, sense
from lab.moving_catch import Ride, build
from lab.pads import PadFeedback
from PIL import Image

from examples.port_catch import Policy
from tools.check_moving_catch import TASK, replay


def collect(seed, renderer):
    """Run the same public probe on every rig, without the private reference."""
    with closing(Trial(build(TASK, seed, 3))) as t:
        t.budget = 15
        t.pads = PadFeedback(t.model, t.dt)
        t.on_step = Ride(t, 3, None)
        history = []

        def capture(source, *views):
            if renderer == "cycles":
                return cycles(source, views)
            return [picture(source, view) for view in views]

        def public():
            return decision_request(t, history, "joints", None, camera_only=True)[1]

        initial = public()
        top, front = capture(t, "top", "detail")
        pickup = json.loads(initial)["waypoint_library"]["lift"]
        probes = [*pickup, [*pickup[-1][:-1], Policy.hold_ms]]
        for action in probes:
            t.act(action)
            history.append({"action": action, "after": sense(t)})
        if t.error or len(t.on_step.frames) != 2 or t.on_step.frames[-1].ticks != t.ticks:
            raise ValueError(f"Unusable sampling schedule for seed {seed}")
        images = [top, front, *(capture(f, "detail")[0] for f in t.on_step.frames)]
        return (initial, public()), images, probes


def command_plan(spec, images, *, omit_loss=False):
    actor = Policy()
    initial = json.loads(spec)
    obs = {k: initial[k] for k in ("waypoint_library", "waypoint_xyz_mm")}
    top, front, early, late = [np.asarray(Image.open(io.BytesIO(f))) for f in images]
    obs.update(task=TASK, prompt=initial["goal"], rgb=top, rgb_detail=front)
    commands = []
    for step in range(15):
        if step in (5, 6):
            obs = {"rgb_detail": early if step == 5 else late}
        action = actor.act(obs)
        if step == 0 and omit_loss:
            if not actor.resistance:
                raise ValueError("This control requires a dry track")
            actor.resistance = False
        if action == "stop":
            break
        commands.append(action)
        obs = {}
    return commands, actor


def cases(start, groups, renderer):
    for base in range(start, start + 4 * groups, 4):
        scenes = {i: collect(i, renderer) for i in range(base, base + 4)}
        for seed, (spec, images, probe) in scenes.items():
            if any(s != spec or p != probe for s, _, p in scenes.values()):
                raise ValueError("The public prompt, joint library, probe or sensors leaked a cue")
            dry = resistance(seed)
            other_port = scenes[seed ^ 2][1]
            other_speed = scenes[seed ^ 1][1]
            if images[:2] != other_speed[:2] or images[0] == other_port[0]:
                raise ValueError("Unexpected reset images")
            if images[2:] == other_speed[2:]:
                raise ValueError("The brake change produced no visible motion difference")
            # On the dry track the first quartet crosses distinct drag
            # distributions. Isolate modeling error with exactly the same images.
            for mode, inputs in [
                ("matched", images),
                ("omit-loss", images) if dry else ("swap-port", [other_port[0], *images[1:]]),
                ("swap-motion", [*images[:2], *other_speed[2:]]),
            ]:
                actions, actor = command_plan(spec[0], inputs, omit_loss=mode == "omit-loss")
                if actions[:6] != probe:
                    raise ValueError("Commands before the last observation changed")
                info = {
                    "seed": seed,
                    "mode": mode,
                    "renderer": renderer,
                    "port_mm": settings(seed)[2],
                    "estimated_port_mm": round(actor.port, 4),
                    "transfer_ms": actions[6][-1],
                    "images_sha256": [sha256(f).hexdigest() for f in inputs],
                    "actions_sha256": sha256(json.dumps(actions).encode()).hexdigest(),
                }
                for dt in (0.002, 0.001):
                    yield seed, dt, actions, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=160)
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--renderer", choices=("mujoco", "cycles"), default="mujoco")
    args = parser.parse_args()
    end = args.start + 4 * args.groups - 1
    valid = START <= args.start <= end < STOP or (resistance(args.start) and resistance(end))
    if args.groups < 1 or args.start % 4 or not valid:
        parser.error("Choose complete quartets within 160–223 or 240–247")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream, ProcessPoolExecutor(2) as pool:
        for row in pool.map(replay, cases(args.start, args.groups, args.renderer)):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
