"""Test which camera exposure controls an interception with fixed observation times."""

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
from lab.experiment import completion_prompt, decision_request, picture, run, sense
from lab.moving_catch import CABLE, SECOND_STAGE, Ride, build, history_case
from lab.pads import PadFeedback
from PIL import Image

from examples.catch_history import LateAffine
from examples.catch_history import Policy as Temporal
from examples.moving_catch import DoubleDisplacement, NoLead, TwoBins, TwoStage

TASK = "moving-catch"


def observe(seed, renderer):
    """Capture the decision boundaries used by the public controller."""
    with closing(Trial(build(TASK, seed, 3))) as t:
        t.budget *= max(map(len, t.design.skills.values()))
        t.pads = PadFeedback(t.model, t.dt)
        t.design.prompt = completion_prompt(t.design.prompt, "withdraw-165mm")
        t.on_step = Ride(t, 3, None)
        history = []

        def capture():
            _, spec, _ = decision_request(t, history, "joints", None, camera_only=True)
            image = (
                cameras.cycles(t, ["detail"])[0] if renderer == "cycles" else picture(t, "detail")
            )
            return json.loads(spec), image

        initial, first = capture()
        for action in initial["waypoint_library"]["lift"]:
            t.act(action)
            if t.error:
                raise ValueError(f"Failed lift on seed {seed}")
            history.append({"action": action, "after": sense(t)})
        lifted, second = capture()
        actual = float(t.data.body("carriage").xpos[0] * 1000)
        if seed < SECOND_STAGE:
            return initial, first, lifted, second, actual, None
        hold = [*history[-1]["action"][:-1], TwoStage.hold_ms]
        t.act(hold)
        history.append({"action": hold, "after": sense(t)})
        late, third = capture()
        return (
            initial,
            first,
            lifted,
            second,
            actual,
            (late, third, float(t.data.body("carriage").xpos[0] * 1000)),
        )


def plan(initial, first, second, mode, third=None):
    policy = {
        "no-lead": NoLead,
        "double": DoubleDisplacement,
        "bins": TwoBins,
        "affine": LateAffine,
        "history": Temporal,
    }.get(mode, TwoStage)()
    obs = {
        "task": TASK,
        "prompt": initial["goal"],
        "waypoint_library": initial["waypoint_library"],
        "waypoint_xyz_mm": initial["waypoint_xyz_mm"],
        "rgb_detail": np.asarray(Image.open(io.BytesIO(first))),
    }
    commands = []
    for i in range(initial["observation"]["remaining"]):
        if i == len(initial["waypoint_library"]["lift"]):
            obs = {"rgb_detail": np.asarray(Image.open(io.BytesIO(second)))}
        if third is not None and i == len(initial["waypoint_library"]["lift"]) + 1:
            obs = {"rgb_detail": np.asarray(Image.open(io.BytesIO(third)))}
        cmd = policy.act(obs)
        if cmd == "stop":
            break
        commands.append(cmd)
        obs = {}
    return commands, policy.observed_x, policy.drop_x


def history_cases(start, pairs, renderer):
    """Keep earlier or later evidence fixed and substitute one real camera frame.

    The first four cases include two comparisons with the same lift but
    different later poses. The other pairs match at the later observation.
    """
    scenes = {i: observe(i, renderer) for i in range(start, start + 2 * pairs)}
    for seed, (initial, first, lift_spec, second, x, later) in scenes.items():
        late_spec, third, held_x = later
        variants = [("matched", seed, seed)]
        if seed not in (CABLE + 2, CABLE + 3):
            variants.append(("swap-lift", seed ^ 1, seed))
        if seed < CABLE + 4 and seed ^ 2 in scenes:
            variants.append(("swap-hold", seed, seed ^ 2))
        for mode, early, late in variants:
            source = early if mode == "swap-lift" else late
            alternative = scenes[source]
            if (initial, first, lift_spec, late_spec) != (*alternative[:3], alternative[5][0]):
                raise ValueError(f"Different nonvisual input or reset in {seed} and {source}")
            if (second != alternative[3]) != (mode == "swap-lift") or (
                third != alternative[5][1]
            ) != (mode == "swap-hold"):
                raise ValueError(f"Expected a single changing image in {seed} and {source}")
            lift = scenes[early][3]
            hold = scenes[late][5][1]
            commands, estimate, target = plan(initial, first, lift, "history", hold)
            metrics = {
                "seed": seed,
                "mode": mode,
                "renderer": renderer,
                "post_lift_source": early,
                "post_hold_source": late,
                "initial_sha256": sha256(first).hexdigest(),
                "lifted_sha256": sha256(lift).hexdigest(),
                "post_hold_sha256": sha256(hold).hexdigest(),
                "actions_sha256": sha256(json.dumps(commands).encode()).hexdigest(),
                "true_lifted_x_mm": round(x, 3),
                "true_after_hold_x_mm": round(held_x, 3),
                "estimated_x_mm": round(estimate, 3),
                "target_x_mm": round(target, 3),
            }
            for dt in (0.002, 0.001):
                yield seed, dt, commands, metrics


def cases(start, pairs, renderer, *, bins=False, affine=False):
    if any(history_case(i) for i in range(start, start + 2 * pairs)):
        if bins or affine or not all(history_case(i) for i in range(start, start + 2 * pairs)):
            raise ValueError("Run the history cases 100–111 as a separate group")
        yield from history_cases(start, pairs, renderer)
        return
    for a in range(start, start + 2 * pairs, 2):
        scenes = {s: observe(s, renderer) for s in (a, a + 1)}
        if scenes[a][:3] != scenes[a + 1][:3]:
            raise ValueError(f"Public request or initial frame differs on pair {a}")
        if a >= SECOND_STAGE:
            if scenes[a][3:5] != scenes[a + 1][3:5] or scenes[a][5][0] != scenes[a + 1][5][0]:
                raise ValueError(f"Second dashpot leaks before observation on pair {a}")
            if scenes[a][5][1] == scenes[a + 1][5][1]:
                raise ValueError(f"No observable post-engagement difference on pair {a}")
        elif scenes[a][3] == scenes[a + 1][3]:
            raise ValueError(f"No visible displacement difference on pair {a}")
        for seed, (initial, first, _, _, actual, later) in scenes.items():
            modes = ("matched", "swap", "double" if later else "no-lead")
            for mode in ("bins",) if bins else ("affine",) if affine else modes:
                source = seed ^ int(mode == "swap")
                second = scenes[source][3]
                third = scenes[source][5][1] if later and mode != "double" else None
                commands, estimate, target = plan(initial, first, second, mode, third)
                metrics = {
                    "seed": seed,
                    "mode": mode,
                    "renderer": renderer,
                    "post_lift_source": seed if later else source,
                    "initial_sha256": sha256(first).hexdigest(),
                    "lifted_sha256": sha256(second).hexdigest(),
                    "actions_sha256": sha256(json.dumps(commands).encode()).hexdigest(),
                    "true_lifted_x_mm": round(actual, 3),
                    "estimated_x_mm": round(estimate, 3) if estimate is not None else None,
                    "target_x_mm": round(target, 3),
                }
                if third:
                    metrics.update(
                        post_hold_source=source,
                        post_hold_sha256=sha256(third).hexdigest(),
                        true_after_hold_x_mm=round(later[2], 3),
                    )
                for dt in (0.002, 0.001):
                    yield seed, dt, commands, metrics


def replay(args):
    seed, dt, commands, metrics = args
    row = run(TASK, seed, 3, interface="joints", actions=commands, dt=dt, rgb=False)
    if row["physics"]["warnings"] or row["physics"]["external"]:
        raise ValueError("Unexpected simulator intervention")
    return {
        **metrics,
        "integration_ms": row["integration_ms"],
        "outcome": row["reason"],
        "entry": row["ride"]["entry"],
        "landing": row["ride"]["landing"],
        "peak_deck_n": row["ride"]["peak_deck_n"],
        "penetration_mm": row["physics"]["penetration_mm"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--renderer", choices=("mujoco", "cycles"), default="mujoco")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=4)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--bins", action="store_true", help="Run the two-target shortcut only")
    controls.add_argument(
        "--affine", action="store_true", help="Fit-free replay of the late-frame affine control"
    )
    args = parser.parse_args()
    if args.start < 0 or args.start % 2 or args.pairs < 1:
        parser.error("Choose an even initial seed and at least one pair")
    if (args.bins or args.affine) and args.start < SECOND_STAGE:
        parser.error("The selected control needs the second dashpot")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as out, ProcessPoolExecutor(2) as pool:
        for record in pool.map(
            replay, cases(args.start, args.pairs, args.renderer, bins=args.bins, affine=args.affine)
        ):
            print(json.dumps(record, allow_nan=False), file=out, flush=True)
