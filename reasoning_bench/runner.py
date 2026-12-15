"""Run a trusted local policy once per paired episode and preserve the raw actions."""

import hashlib
import json
import platform
import sys
from pathlib import Path

import mujoco
import numpy as np

from linked_mazes.baselines import detect, greedy
from linked_mazes.control import ContinuousReference
from linked_mazes.layout import solve

from . import __version__
from .policies import load_policy
from .protocol import MARBLE, TASK, TASKS, apply, finish, make_trial, observation
from .report import summarize, write_report
from .robots import OCCLUSIONS, episode_identity, robot_config

BUILTINS = ("oracle", "greedy", "rgb-planner", "probe")


def _baseline(policy, case, track, task):
    """Build fresh per-episode state. Only map baselines receive ground truth."""
    if task == MARBLE:
        from marble_maze.control import MarbleReference

        return MarbleReference(case.layout).act
    if policy == "probe":
        from linked_mazes.covers import Probe

        return Probe().act

    controller = None

    def choose(obs):
        nonlocal controller
        if controller is None:
            layout = detect(obs["rgb"]) if policy == "rgb-planner" else case.layout
            if track == "continuous":
                if policy == "rgb-planner" and solve(layout) is None:
                    return "stop"
                controller = ContinuousReference(layout)
            else:
                plan = greedy(layout) if policy == "greedy" else solve(layout)
                controller = iter(plan or "")
        if track == "continuous":
            return controller.act(obs)
        return next(controller, "stop")

    return choose


def episode(
    case, track, prompt, rgb, act, *, task=TASK, robot="carriage", arm=None, occlusion="none"
):
    trial = make_trial(track, case.layout, task=task, robot=robot, arm=arm, occlusion=occlusion)
    actions, moved = [], None
    try:
        while not trial.done:
            obs = observation(trial, track, prompt, len(actions), moved, rgb, task=task)
            action = act(obs)
            if isinstance(action, str) and action == "stop":
                break
            try:
                value, moved = apply(trial, track, action, task=task)
            except (TypeError, ValueError, OverflowError) as exc:
                trial.reason = "invalid_action"
                print(f"{case.id} at step {len(actions)}: {exc}", file=sys.stderr)
                break
            actions.append(value)
        return finish(case, trial, track, actions, task=task)
    finally:
        trial.close()


def _policy_label(spec, name):
    if spec in BUILTINS:
        return spec
    if name:
        return name
    # Commands may contain credentials. Never write the command line into results.
    if spec.startswith("exec:"):
        return "external-worker"
    return Path(spec).name


def run(
    *,
    out,
    policy,
    task=TASK,
    robot="carriage",
    arm=None,
    occlusion="none",
    split="smoke",
    seeds=None,
    track=None,
    prompt=None,
    rgb=False,
    timeout=60,
    name=None,
    progress=True,
):
    """Evaluate every variant. Exceptions leave an incomplete, unscored run directory."""
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}")
    spec = TASKS[task]
    track = spec.default_track if track is None else track
    prompt = spec.prompt if prompt is None else prompt
    if track not in spec.budgets:
        raise ValueError(f"{task} supports these tracks: {', '.join(spec.budgets)}")
    if task == MARBLE and policy in BUILTINS and policy != "oracle":
        raise ValueError("For Marble Maze choose oracle or a custom policy")
    if policy in ("greedy", "probe") and track != "discrete":
        raise ValueError(f"{policy} is defined only for the discrete track")
    if occlusion not in OCCLUSIONS or (task != TASK and occlusion != "none"):
        raise ValueError("Visual covers are available only for Linked Mazes")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Provide a nonempty prompt")
    config = robot_config(robot, arm)
    rgb = rgb or policy == "rgb-planner" or (occlusion != "none" and policy not in BUILTINS)
    suite = spec.cases(split, seeds)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Choose an empty output directory. {out} contains existing files")
    agent = None if policy in BUILTINS else load_policy(policy, timeout=timeout)
    manifest = {
        "version": __version__,
        "protocol": spec.protocol,
        "task": task,
        "occlusion": occlusion,
        **config,
        "track": track,
        "budget": spec.budgets[track],
        "split": split if seeds is None else "custom",
        "seeds": list(seeds) if seeds is not None else None,
        "case_ids": [c.id for c in suite],
        "policy": _policy_label(policy, name),
        "builtin": policy if not agent else None,
        "privileged": policy in ("oracle", "greedy"),
        "rgb": rgb,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "canonical_prompt": prompt == spec.prompt,
        "instructions": spec.instructions[track],
        "versions": {
            "python": platform.python_version(),
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
        },
    }
    rows = []
    try:
        (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        with (out / "episodes.jsonl").open("x", encoding="utf-8") as log:
            for i, case in enumerate(suite, 1):
                if agent:
                    agent.reset()
                    act = agent.act
                else:
                    act = _baseline(policy, case, track, task)
                row = episode(
                    case,
                    track,
                    prompt,
                    rgb,
                    act,
                    task=task,
                    robot=robot,
                    arm=config["arm"],
                    occlusion=occlusion,
                )
                row.update(episode_identity(manifest))
                rows.append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                if progress:
                    print(
                        f"[{i}/{len(suite)}] {case.id}  {row['reason']}  "
                        f"{row['steps']} actions  {row['time_s']:.3f}s",
                        file=sys.stderr,
                    )
    finally:
        if agent:
            agent.close()
    summary = summarize(manifest, rows)
    write_report(out, summary, rows)
    return summary
