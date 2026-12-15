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
from linked_mazes.suites import cases

from . import __version__
from .policies import load_policy
from .protocol import (
    BUDGETS,
    INSTRUCTIONS,
    PROMPT,
    PROTOCOL,
    TASK,
    apply,
    finish,
    make_trial,
    observation,
)
from .report import summarize, write_report

BUILTINS = ("oracle", "greedy", "rgb-planner")


def _baseline(policy, case, track):
    """Build fresh per-episode state. Only map baselines receive ground truth."""
    controller = None

    def choose(obs):
        nonlocal controller
        if controller is None:
            layout = detect(obs["rgb"]) if policy == "rgb-planner" else case.layout
            if track == "continuous":
                controller = ContinuousReference(layout)
            else:
                plan = greedy(layout) if policy == "greedy" else solve(layout)
                controller = iter(plan or "")
        if track == "continuous":
            return controller.act(obs)
        return next(controller, "stop")

    return choose


def episode(case, track, prompt, rgb, act):
    trial = make_trial(track, case.layout)
    actions, moved = [], None
    try:
        while not trial.done:
            obs = observation(trial, track, prompt, len(actions), moved, rgb)
            action = act(obs)
            if isinstance(action, str) and action == "stop":
                break
            try:
                value, moved = apply(trial, track, action)
            except (TypeError, ValueError, OverflowError) as exc:
                trial.reason = "invalid_action"
                print(f"{case.id} at step {len(actions)}: {exc}", file=sys.stderr)
                break
            actions.append(value)
        return finish(case, trial, track, actions)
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
    split="smoke",
    seeds=None,
    track="discrete",
    prompt=PROMPT,
    rgb=False,
    timeout=60,
    name=None,
    progress=True,
):
    """Evaluate every variant. Exceptions leave an incomplete, unscored run directory."""
    if policy == "greedy" and track != "discrete":
        raise ValueError("greedy is defined only for the discrete track")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Provide a nonempty prompt")
    if track not in BUDGETS:
        raise ValueError("Unknown control track")
    rgb = rgb or policy == "rgb-planner"
    suite = cases(split, seeds)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Choose an empty output directory. {out} contains existing files")
    agent = None if policy in BUILTINS else load_policy(policy, timeout=timeout)
    manifest = {
        "version": __version__,
        "protocol": PROTOCOL,
        "task": TASK,
        "track": track,
        "budget": BUDGETS[track],
        "split": split if seeds is None else "custom",
        "seeds": list(seeds) if seeds is not None else None,
        "case_ids": [c.id for c in suite],
        "policy": _policy_label(policy, name),
        "builtin": policy if not agent else None,
        "privileged": policy in ("oracle", "greedy"),
        "rgb": rgb,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "canonical_prompt": prompt == PROMPT,
        "instructions": INSTRUCTIONS[track],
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
                    act = _baseline(policy, case, track)
                row = episode(case, track, prompt, rgb, act)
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
