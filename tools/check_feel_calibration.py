"""Measure optical and probe calibration sensitivity on the enclosed key.

Run python -m tools.check_feel_calibration --out runs/feel.jsonl
Add --complete to replay the resulting trajectories through the episode grader.
Positive camera offsets move the optical center toward image right. Positive probe
offsets move the ninth command farther toward the gate along the public X grid.
"""

import argparse
import io
import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.core import Trial
from lab.experiment import decision_request, joint_options, picture, run
from lab.keyhole_track import Passage, build, eccentricity, enclosed, layout
from lab.pads import PadFeedback
from PIL import Image

from examples.feel_key import Calibrated, Policy, probe_command

TASK = "keyhole-track"
ACTORS = (Policy, Calibrated)


def inspection(t):
    raw = picture(t, "side")
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")), sha256(raw).hexdigest()


def camera_sweep(seed, dt):
    """Render a fresh, translated camera at the same physical lift pose."""
    with closing(Trial(build(TASK, seed, 3), dt=dt)) as t:
        for cmd in joint_options(t)["waypoint_library"]["lift"]:
            t.act(cmd)
            if t.error:
                raise ValueError(f"Pickup failed at {seed}: {t.error}")
        cam = t.model.camera("side")
        base = cam.pos.copy()
        right = t.data.camera("side").xmat.reshape(3, 3)[:, 0].copy()
        for offset in range(-5, 6):
            cam.pos[:] = base + right * offset / 1000
            mj.mj_forward(t.model, t.data)
            image, digest = inspection(t)
            for actor in ACTORS:
                estimate, error = None, None
                try:
                    estimate = actor.inspect(image)
                except ValueError as exc:
                    error = str(exc)
                yield {
                    "suite": "camera",
                    "actor": actor.__name__,
                    "seed": seed,
                    "integration_ms": 1000 * t.dt,
                    "camera_right_mm": offset,
                    "rgb_sha256": digest,
                    "actual_mm": eccentricity(seed),
                    "estimate_mm": estimate,
                    "correct": estimate == eccentricity(seed),
                    "error": error,
                }


def probe_trial(seed, dt, actor_type, offset, complete):
    """Observe the real contact, including the retreat, without changing the grader."""
    actor = actor_type()
    commands = []
    result = {
        "suite": "probe",
        "actor": actor_type.__name__,
        "seed": seed,
        "probe_inward_mm": offset,
        "actual_sill_side": layout(seed, 3)[4],
        "normal_n": None,
        "error": None,
    }
    with closing(Trial(build(TASK, seed, 3), dt=dt)) as t:
        t.budget *= max(map(len, t.design.skills.values()))
        t.pads = PadFeedback(t.model, t.dt)
        t.on_step = Passage(t, seed, 3, None)
        result["integration_ms"] = 1000 * t.dt
        initial = {"prompt": t.design.prompt, **joint_options(t)}
        for i in range(10):
            obs = initial if i == 0 else {}
            if i == 5:
                image, result["rgb_sha256"] = inspection(t)
                obs = {"rgb_side": image}
            if i == 9:
                # Match the public sensor quantization, including the 100 ms averaging window.
                public = json.loads(decision_request(t, [], "joints", None, camera_only=True)[1])
                result["normal_n"] = public["pad_history"][-1]["normal_n"]
                obs = {"pad_history": [{"normal_n": result["normal_n"]}]}
            try:
                cmd = actor.act(obs)
            except ValueError as exc:
                result["error"] = str(exc)
                break
            if i == 8:
                cmd = probe_command(initial, depth_mm=actor.probe_depth_mm + offset)
            commands.append(cmd)
            t.act(cmd)
            if t.error:
                result["error"] = t.error
                break
        result.update(
            measured_commands=len(commands),
            imbalance_n=None if actor.imbalance is None else round(actor.imbalance, 4),
            predicted_sill_side=actor.raised_side,
            correct=not result["error"] and actor.raised_side == result["actual_sill_side"],
            probe_peak_n=round(t.on_step.peak, 5),
            probe_impulse_ns=round(t.on_step.impulse, 6),
        )
    if complete and not result["error"]:
        for _ in range(15):
            cmd = actor.act({})
            if cmd == "stop":
                break
            commands.append(cmd)
        record = run(TASK, seed, 3, actions=commands, interface="joints", dt=dt, rgb=False)
        result["episode_outcome"] = record["reason"]
    return result


def trials(args):
    if args.suite in ("all", "camera"):
        for seed in args.seeds or (160, 162):
            yield from camera_sweep(seed, args.dt)
    if args.suite in ("all", "probe"):
        for seed in args.seeds or range(160, 176):
            for actor in ACTORS:
                for offset in (-0.05, 0.0, 0.05):
                    yield probe_trial(seed, args.dt, actor, offset, args.complete)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--suite", choices=["all", "camera", "probe"], default="all")
    cli.add_argument("--seeds", type=int, nargs="+")
    cli.add_argument("--dt", type=float, choices=(0.001, 0.002), default=0.002)
    cli.add_argument("--complete", action="store_true")
    args = cli.parse_args()
    if any(not enclosed(seed) for seed in args.seeds or []):
        cli.error("Use enclosed seeds 160–175")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        for row in trials(args):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
