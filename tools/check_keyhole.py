"""Measure Keyhole Track sensitivity to a single initial camera image."""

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
from lab.experiment import completion_prompt, decision_request, picture, run
from lab.keyhole_track import build, eccentricity, offset
from lab.pads import PadFeedback
from PIL import Image

from examples.keyhole_track import FixedCenter, FixedHeight, Policy

TASK = "keyhole-track"


def initial(seed, level, renderer):
    with closing(Trial(build(TASK, seed, level))) as t:
        t.budget *= max(map(len, t.design.skills.values()))
        t.pads = PadFeedback(t.model, t.dt)
        t.design.prompt = completion_prompt(t.design.prompt, "withdraw-165mm")
        _, payload, _ = decision_request(t, [], "joints", None, camera_only=True)
        public = json.loads(payload)
        frame = cameras.cycles(t, ["detail"])[0] if renderer == "cycles" else picture(t, "detail")
        return public, frame


def plan(public, frame, mode):
    policy = {"height": FixedHeight, "center": FixedCenter}.get(mode, Policy)()
    obs = {
        "task": TASK,
        "prompt": public["goal"],
        "waypoint_library": public["waypoint_library"],
        "waypoint_xyz_mm": public["waypoint_xyz_mm"],
        "rgb_detail": np.asarray(Image.open(io.BytesIO(frame))),
    }
    actions = []
    for _ in range(26):
        action = policy.act(obs if not actions else {})
        if action == "stop":
            break
        actions.append(action)
    if not actions or len(actions) > 25:
        raise ValueError("Invalid motor budget")
    return actions, policy.raised_side, policy.midpoint


def replay(args):
    seed, level, dt, mode, commands, metrics = args
    row = run(TASK, seed, level, actions=commands, interface="joints", dt=dt, rgb=False)
    if row["physics"]["warnings"] or row["physics"]["external"]:
        raise ValueError("Unexpected simulator intervention")
    gate = row["passage"]
    return {
        "seed": seed,
        "level": level,
        "integration_ms": row["integration_ms"],
        "mode": mode,
        **metrics,
        "outcome": row["reason"],
        "crossings": len(gate["crossings"]),
        "peak_gate_normal_n": gate["peak_gate_normal_n"],
        "gate_impulse_ns": gate.get("gate_impulse_ns"),
    }


def cases(start, pairs, level, renderer, controls):
    for a in range(start, start + pairs * 2, 2):
        scenes = {i: initial(i, level, renderer) for i in (a, a + 1)}
        if scenes[a][0] != scenes[a + 1][0]:
            raise ValueError(f"Different non-image requests in pair {a}")
        if scenes[a][1] == scenes[a + 1][1]:
            raise ValueError(f"Identical front views in pair {a}")
        for seed in scenes:
            for mode in controls:
                src = seed ^ int(mode == "swap")
                frame = scenes[src][1]
                commands, side, mid = plan(scenes[seed][0], frame, mode)
                metrics = {
                    "renderer": renderer,
                    "front_source": src,
                    "front_sha256": sha256(frame).hexdigest(),
                    "actions_sha256": sha256(json.dumps(commands).encode()).hexdigest(),
                    "raised_side": side,
                    "switch_mm": round(mid, 3),
                    "physical_midpoint_mm": offset(seed),
                }
                for dt in (0.002, 0.001):
                    yield seed, level, dt, mode, commands, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--renderer", choices=("mujoco", "cycles"), default="mujoco")
    parser.add_argument("--start", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--level", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument(
        "--controls",
        nargs="+",
        choices=("matched", "swap", "height", "center"),
        default=["matched", "swap"],
    )
    args = parser.parse_args()
    if args.start < 0 or args.start % 2 or args.pairs < 1:
        parser.error("Choose an even initial seed and at least one pair")
    if any(eccentricity(i) for i in range(args.start, args.start + 2 * args.pairs)):
        parser.error("Use check_turn_views.py or check_feel_key.py for eccentric keys")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    trials = cases(args.start, args.pairs, args.level, args.renderer, args.controls)
    with args.out.open("x") as out, ProcessPoolExecutor(2) as pool:
        for record in pool.map(replay, trials):
            print(json.dumps(record, allow_nan=False), file=out, flush=True)
