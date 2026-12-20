"""Calibration-only RGB control study for the SO-101 precision Marble Maze.

Run from the repository root with the simulation environment active.
Choose new output directories for each command.

    python -m tools.check_covered_marble --out runs/covered-study --seeds 364
    python -m tools.check_covered_marble --out runs/covered-transfer --seeds 0 53 401 --conditions live
    python -m tools.check_covered_marble --out runs/visible-tilt --seeds 0 53 364 --cover none --conditions one-frame

On the calibration pair, compare live RGB, reset RGB with ongoing measured
tilt, matched replay, and replay on the opposite layout. The prefix control
crosses only the two image streams until the first live command difference.
The transfer command keeps failures in the output.
"""

import argparse
import hashlib
import json
from contextlib import ExitStack, closing
from pathlib import Path

from marble_maze.control import MarbleTrial, sensor_readings

from examples.covered_marble import OneFrame, Policy
from reasoning_bench.protocol import MARBLE, TASKS, observation, task_cases
from reasoning_bench.robots import select_robot


def public_view(trial, need_image):
    if need_image:
        obs = observation(
            trial,
            "continuous",
            TASKS[MARBLE].prompt,
            trial.steps,
            None,
            True,
            task=MARBLE,
            camera_only=True,
        )
        if "marble" in obs or len(obs["frame_times_ms"]) != min(3, trial.steps + 1):
            raise RuntimeError("Unexpected camera protocol")
        return {key: obs[key] for key in ("rgb", "proprio", "grasped")}
    # The reset-only policy gets no later images. Avoid generating unused renders.
    sensors = sensor_readings(
        trial, {"proprio": trial.proprio(), "wrist_load_n": trial.wrist_loads()}
    )
    return {"grasped": trial.grasped, "proprio": sensors["proprio"]}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def evaluate(arm, case, condition, replay=None, cover="medium"):
    with closing(MarbleTrial(case.layout, arm=arm, occlusion=cover, camera_only=True)) as trial:
        trial.robot = "so101"
        policy = OneFrame() if condition == "one-frame" else Policy()
        actions = []
        observations = []
        hidden = []
        if replay is None:
            while not trial.done:
                obs = public_view(trial, condition == "live" or not trial.steps)
                if "rgb" in obs:
                    observations.append(digest(obs["rgb"].tobytes()))
                action = policy.act(obs)
                if action == "stop":
                    break
                if policy.missing:
                    hidden.append(trial.steps)
                trial.step(action)
                actions.append([float(a) for a in action])
        else:
            for cmd in replay:
                if trial.done:
                    break
                trial.step(cmd)
                actions.append(cmd)
        result = trial.result()
        row = {
            "id": case.id,
            "cover": cover,
            "condition": condition,
            "calibration_pair": case.seed == 364,
            **{
                k: result[k]
                for k in (
                    "success",
                    "reason",
                    "steps",
                    "goal_error_mm",
                    "contact_steps",
                    "dwell_ms",
                    "scene_sha256",
                )
            },
            "action_sha256": digest(json.dumps(actions).encode()),
        }
        if replay is None:
            row.update(
                reset_rgb_sha256=observations[0],
                frames=len(observations),
                replans=policy.replans,
                predicted_frames=policy.predicted_frames,
            )
        return row, {"actions": actions, "rgb_sha256": observations, "blind_steps": hidden}


def divergence(a, b):
    return next((i for i, (l, r) in enumerate(zip(a, b)) if l != r), None)


def prefix_probe(pair, arm, cover):
    """Compare RGB and robot histories while both worlds receive identical commands."""
    with ExitStack() as context:
        worlds = []
        for case in pair:
            t = MarbleTrial(case.layout, arm=arm, occlusion=cover, camera_only=True)
            t.robot = "so101"
            context.callback(t.close)
            worlds.append(t)
        policies = {(i, j): Policy() for i in range(2) for j in range(2)}
        first = {}
        while not any(t.done for t in worlds):
            step = worlds[0].steps
            views = [public_view(t, True) for t in worlds]
            hashes = [digest(obs["rgb"].tobytes()) for obs in views]
            if hashes[0] != hashes[1]:
                first.setdefault("rgb", step)
            if (
                views[0]["grasped"] != views[1]["grasped"]
                or views[0]["proprio"] != views[1]["proprio"]
            ):
                first.setdefault("robot", step)
            commands = {}
            for (i, j), p in policies.items():
                act = p.act(dict(views[i], rgb=views[j]["rgb"]))
                commands[i, j] = [float(a) for a in act] if act != "stop" else "stop"
            if commands[0, 0] != commands[1, 1]:
                first["command"] = step
                break
            if commands[0, 0] == "stop":
                break
            for t in worlds:
                t.step(commands[0, 0])
        return {
            "seed": pair[0].seed,
            "first_difference_step": first,
            "last_rgb_sha256": hashes,
            "commands": {
                f"robot_{pair[i].variant}_rgb_{pair[j].variant}": a
                for (i, j), a in commands.items()
            },
        }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[364])
    parser.add_argument("--cover", default="medium", choices=("none", "simple", "medium"))
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["live", "one-frame", "replay", "cross", "prefix"],
        choices=("live", "one-frame", "replay", "cross", "prefix"),
    )
    args = parser.parse_args()
    if {"cross", "replay"}.intersection(args.conditions) and "live" not in args.conditions:
        parser.error("Replay controls require live traces. Include live in --conditions.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose unique seeds to keep separate traces.")
    args.out.mkdir(parents=True, exist_ok=False)
    _, arm = select_robot("so101", task=MARBLE)
    with (args.out / "summary.jsonl").open("x") as stream:
        for seed in args.seeds:
            pair = sorted(
                task_cases(MARBLE, "smoke", (seed,), maze="precision"), key=lambda c: c.variant
            )
            if "prefix" in args.conditions:
                probe = prefix_probe(pair, arm, args.cover)
                (args.out / f"prefix-{seed}.json").write_text(json.dumps(probe) + "\n")
            live = []
            for condition in ("live", "one-frame", "replay", "cross"):
                if condition not in args.conditions:
                    continue
                for index, case in enumerate(pair):
                    replay = None
                    if condition in ("replay", "cross"):
                        replay = live[index ^ (condition == "cross")]["actions"]
                    row, trace = evaluate(arm, case, condition, replay, args.cover)
                    if condition == "live":
                        live.append(trace)
                        if index == 1:
                            for key in ("rgb_sha256", "actions"):
                                row[f"first_pair_{key}_difference"] = divergence(
                                    live[0][key], live[1][key]
                                )
                    if replay is None:
                        (args.out / f"{case.id}-{condition}.json").write_text(json.dumps(trace))
                    print(json.dumps(row), file=stream, flush=True)
                    print(
                        row["id"],
                        condition,
                        row["reason"],
                        row["steps"],
                        row["goal_error_mm"],
                        flush=True,
                    )


if __name__ == "__main__":
    main()
