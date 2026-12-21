"""Run a trusted local policy once per paired episode and preserve the raw actions."""

import hashlib
import json
import platform
import sys
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
from linked_mazes.baselines import detect, greedy
from linked_mazes.control import ContinuousReference
from linked_mazes.layout import solve

from . import __version__
from .agent import Motion, RobotAgent
from .policies import load_policy
from .protocol import (
    BALANCE,
    FOUR_MARBLES,
    FOUR_SERVO,
    MARBLE,
    TASK,
    TASKS,
    TRAY_TASKS,
    action_budget,
    apply,
    default_prompt,
    finish,
    make_trial,
    observation,
    policy_instructions,
    task_cases,
)
from .report import summarize, write_report
from .robots import BUILTINS, access, episode_identity, robot_config, select_robot


def _baseline(policy, case, track, task):
    """Build fresh per-episode state. Only privileged baselines receive ground truth."""
    if task == FOUR_MARBLES:
        from four_marbles.predict import FourMarblesPolicy

        return FourMarblesPolicy().act
    if task == BALANCE:
        from balance.control import BalanceOracle
        from balance.predict import BalancePolicy

        return BalanceOracle(case.layout).act if policy == "oracle" else BalancePolicy().act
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
    case,
    track,
    prompt,
    rgb,
    act,
    *,
    task=TASK,
    robot="carriage",
    arm=None,
    palm_profile=None,
    occlusion="none",
    camera_only=False,
    lighting=None,
    camera=None,
    renderer=None,
    support=None,
    wrist_sensors=False,
    union_deck=False,
    refine_impacts=False,
    ball=None,
    viewer=None,
    start_at_gate=False,
    reset_hashes=None,
    index=1,
):
    trial = make_trial(
        track,
        case.layout,
        on_frame=viewer.frame if viewer is not None else None,
        task=task,
        robot=robot,
        arm=arm,
        palm_profile=palm_profile,
        occlusion=occlusion,
        camera_only=camera_only,
        lighting=lighting,
        camera=camera,
        renderer=renderer,
        support=support,
        wrist_sensors=wrist_sensors,
        union_deck=union_deck,
        refine_impacts=refine_impacts,
        ball=case.paired_ball if task in TRAY_TASKS and case.paired_ball else ball,
    )
    actions, moved = [], None
    try:
        if viewer is not None:
            viewer.begin(case.id, index, trial)
        if start_at_gate:
            from marble_maze.gate_start import approach

            actions = approach(trial, case, viewer)
        while not trial.done:
            obs = observation(
                trial, track, prompt, len(actions), moved, rgb, task=task, camera_only=camera_only
            )
            if reset_hashes is not None and not actions:
                digest = hashlib.sha256(obs["rgb"].tobytes()).hexdigest()
                if reset_hashes.setdefault(case.seed, digest) != digest:
                    raise ValueError(f"Different shared reset frames on seed {case.seed}")
            action = act(obs)
            if isinstance(action, str) and action == "stop":
                break
            motion = action if isinstance(action, Motion) else None
            if motion:
                start = trial.data.time
            batch = motion.actions if motion else (action,)
            warning = None
            for index_in_batch, command in enumerate(batch):
                if motion and motion.monitor and index_in_batch:
                    from .robot_tools import describe, servo_warning

                    # Capture every repeat boundary so an early return has the
                    # same two preceding images as a scheduled observation.
                    current = observation(
                        trial, track, prompt, len(actions), moved, rgb, task=task, camera_only=True
                    )
                    warning = servo_warning(describe(current), command)
                    if warning:
                        break
                elif task in TRAY_TASKS and camera_only and index_in_batch >= len(batch) - 2:
                    # Preserve the last two 20 Hz samples even for a long model command.
                    trial.capture()
                if viewer is not None:
                    viewer.action(len(actions) + 1, command)
                try:
                    value, moved = apply(trial, track, command, task=task)
                except (TypeError, ValueError, OverflowError) as exc:
                    trial.reason = "invalid_action"
                    print(f"{case.id} at step {len(actions)}: {exc}", file=sys.stderr)
                    break
                actions.append(value)
                if trial.done:
                    break
            if motion:
                after = observation(
                    trial,
                    track,
                    prompt,
                    len(actions),
                    moved,
                    False,
                    task=task,
                    camera_only=camera_only,
                )
                if warning:
                    after["servo_warning"] = warning
                motion.feedback(after, trial.data.time - start, len(actions) - obs["step"])
        row = finish(case, trial, track, actions, task=task)
        if viewer is not None:
            viewer.end(trial, row)
        return row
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
    robot=None,
    arm=None,
    palm_profile=None,
    maze="classic",
    level=None,
    camera_only=False,
    lighting=None,
    camera=None,
    renderer=None,
    support=None,
    wrist_sensors=False,
    union_deck=False,
    refine_impacts=False,
    ball=None,
    occlusion="none",
    split="smoke",
    seeds=None,
    track=None,
    prompt=None,
    rgb=False,
    timeout=60,
    name=None,
    progress=True,
    live=False,
    model=None,
    images=None,
    max_calls=None,
    base_url=None,
    save_frames=False,
    start_at_gate=False,
    share_reset=False,
    tray_estimate=False,
    servo_monitor=False,
):
    """Evaluate every variant. Exceptions leave an incomplete, unscored run directory."""
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}")
    spec = TASKS[task]
    track = spec.default_track if track is None else track
    standard = default_prompt(task, maze, start_at_gate=start_at_gate)
    prompt = standard if prompt is None else prompt
    if track not in spec.budgets:
        raise ValueError(f"{task} supports these tracks: {', '.join(spec.budgets)}")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Provide a nonempty prompt")
    if arm is None:
        robot, arm = select_robot(robot, task=task)
    elif robot is None:
        robot = "urdf"
    config = robot_config(robot, arm, task=task)
    if palm_profile is not None:
        from lab.palm import PROFILE

        if task != BALANCE or robot != "panda" or palm_profile != PROFILE:
            raise ValueError("Balance palm profile requires the bundled Panda")
        config["palm_profile"] = palm_profile
    if type(servo_monitor) is not bool or (
        servo_monitor
        and not (task in TRAY_TASKS and policy == "agent" and track == "servo" and wrist_sensors)
    ):
        raise ValueError("--servo-monitor requires a tray servo agent with --wrist-sensors")
    if tray_estimate and not (
        task in TRAY_TASKS and policy == "agent" and track == "servo" and wrist_sensors
    ):
        raise ValueError("--tray-estimate requires a tray servo agent with --wrist-sensors")
    if task in TRAY_TASKS and track == "servo":
        from marble_maze.servo import validate_fixture

        validate_fixture(config["arm"])
    if policy == "agent":
        if not model:
            raise ValueError("--policy agent requires --model PROVIDER/MODEL")
        if track != spec.default_track and not (task in TRAY_TASKS and track == "servo"):
            raise ValueError("The agent uses each task's default track")
        if images == "never" and (rgb or camera_only or occlusion != "none"):
            raise ValueError("--images never conflicts with RGB, camera-only or occlusion")
        rgb = images != "never"
    elif any(v is not None for v in (model, images, max_calls, base_url)) or save_frames:
        raise ValueError("Model settings require --policy agent")
    builtin = policy if policy in BUILTINS else None
    settings = access(
        task,
        track,
        builtin,
        rgb=rgb,
        occlusion=occlusion,
        camera_only=camera_only,
        lighting=lighting,
        camera=camera,
        renderer=renderer,
        support=support,
        wrist_sensors=wrist_sensors,
        union_deck=union_deck,
        refine_impacts=refine_impacts,
        maze=maze,
        start_at_gate=start_at_gate,
        share_reset=share_reset,
        ball=ball,
    )
    if task == BALANCE and level is None:
        level = 1
    suite = task_cases(task, split, seeds, maze=maze, level=level, ball=ball)
    protocol = FOUR_SERVO if task == FOUR_MARBLES and track == "servo" else spec.protocol
    if start_at_gate:
        from marble_maze import gate_start

        protocol = gate_start.protocol(union_deck)
        for case in suite:
            gate_start.commands(case, union_deck=union_deck)
    share_reset = settings.get("share_reset", False)
    exposures = nullcontext()
    reset_hashes = {} if share_reset or (task == FOUR_MARBLES and ball == "paired") else None
    if share_reset:
        from marble_maze.cycles import _RESET_LIMIT, exposure_cache

        if len(suite) > 2 * _RESET_LIMIT:
            raise ValueError(f"--share-reset supports up to {_RESET_LIMIT} pairs per run")
        exposures = exposure_cache()
    if task == MARBLE:
        settings["maze"] = maze
        if maze == "runoff":
            settings["ball"] = ball or "solid"
    if task == BALANCE:
        settings["level"] = level
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Choose an empty output directory. {out} contains existing files")
    if policy == "agent":
        agent = RobotAgent(
            out,
            model,
            base_url,
            images or "always",
            64 if max_calls is None else max_calls,
            save_frames,
            timeout,
            progress,
            tray_estimate=tray_estimate,
            servo_monitor=servo_monitor,
        )
    else:
        agent = None if builtin else load_policy(policy, timeout=timeout)
    manifest = {
        "version": __version__,
        "protocol": protocol,
        "task": task,
        **settings,
        **config,
        "track": track,
        "budget": action_budget(task, track, level),
        "split": split if seeds is None else "custom",
        "seeds": list(seeds) if seeds is not None else None,
        "case_ids": [c.id for c in suite],
        "policy": _policy_label(policy, name or model),
        **({"tray_estimate": True} if tray_estimate else {}),
        **({"servo_monitor": True} if servo_monitor else {}),
        "builtin": builtin,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "canonical_prompt": prompt == standard,
        "instructions": policy_instructions(
            task, track, camera_only, camera, start_at_gate=start_at_gate
        ),
        "versions": {
            "python": platform.python_version(),
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
        },
    }
    rows = []
    viewer = None
    try:
        if live:
            from .live import LiveViewer

            viewer = LiveViewer(manifest)
        (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        with exposures, (out / "episodes.jsonl").open("x", encoding="utf-8") as log:
            for i, case in enumerate(suite, 1):
                if agent:
                    agent.reset()
                    if policy == "agent":
                        agent.case_id = case.id
                    act = agent.act
                    if viewer is not None and (policy == "agent" or policy.startswith("exec:")):
                        act = partial(act, on_wait=viewer.waiting)
                else:
                    act = _baseline(policy, case, track, task)
                row = episode(
                    case,
                    track,
                    prompt,
                    settings["rgb"],
                    act,
                    task=task,
                    robot=robot,
                    arm=config["arm"],
                    palm_profile=palm_profile,
                    occlusion=occlusion,
                    camera_only=camera_only,
                    lighting=lighting,
                    camera=camera,
                    renderer=renderer,
                    support=support,
                    wrist_sensors=wrist_sensors,
                    union_deck=union_deck,
                    refine_impacts=refine_impacts,
                    ball=ball,
                    viewer=viewer,
                    start_at_gate=start_at_gate,
                    reset_hashes=reset_hashes,
                    index=i,
                )
                row.update(episode_identity(manifest))
                if policy == "agent":
                    agent.finish(row)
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
        try:
            if viewer is not None:
                viewer.close()
        finally:
            if agent:
                agent.close()
    summary = summarize(manifest, rows)
    write_report(out, summary, rows)
    return summary
