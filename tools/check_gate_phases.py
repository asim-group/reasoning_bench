"""Vary only the approach or only the hand-controlled phase of Escapement.

    python -m tools.check_gate_phases docs/research/trials/gate-inspect-astra-001 --out runs/frozen.json
    python -m tools.check_gate_phases docs/research/trials/gate-inspect-001 --feedback --out runs/feedback.json

The second command requires OpenGL. The controller acts on a fresh camera
stream. The frozen comparison has no new observations, decisions or scores.
"""

import argparse
import json
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from marble_maze import gate_start

from reasoning_bench.protocol import MARBLE, observation
from reasoning_bench.report import read_run
from tools.check_gate_feedback import digest
from tools.check_turnstile import start


@contextmanager
def phase(trial, step_us):
    """Keep 50 ms actions, 1 ms scoring and a 10 ms wrench integration window."""
    if step_us not in (1000, 500, 250, 125) or trial.model.opt.timestep != 0.001:
        raise ValueError("Invalid phase clock")
    advance = trial._integrate
    count = 1000 // step_us

    def integrate():
        for _ in range(count):
            advance()

    # Feedback is read at the handoff *before* changing this buffer. A whole
    # 50 ms action is then integrated before the next request.
    if trial.wrist_sensors:
        trial.wrenches = np.zeros((10 * count, 2, 6))
        trial.wrench_cursor = 0
    trial.model.opt.timestep = 0.001 / count
    try:
        with patch.object(trial, "_integrate", integrate):
            yield
    finally:
        trial.model.opt.timestep = 0.001


def schedule(feedback):
    values = [(1000, 1000), (500, 1000), (1000, 500), (500, 500)]
    if not feedback:
        values.extend([(1000, 250), (1000, 125)])
    return values


def replay(meta, case, row, before, after, *, feedback):
    from examples.turnstile_marble import EarlyRetreat, Policy

    with ExitStack() as stack:
        t, gate = start(stack, meta, case, row)
        if not feedback:
            stack.enter_context(patch.object(t, "capture", lambda: None))
        with phase(t, before):
            prefix = gate_start.approach(t, case)
        if row["actions"][: t.steps] != prefix or gate.first is not None:
            raise ValueError("Invalid approach at handoff")
        initial = {
            "tick": t.steps,
            "xy_mm": (1000 * t.local[:2]).round(6).tolist(),
            "velocity_mm_s": (1000 * t.velocity).round(6).tolist(),
        }
        controller = (
            EarlyRetreat if meta["policy"] == "turnstile_marble.py:EarlyRetreat" else Policy
        )
        actor = controller() if feedback else None
        frames = sha256()

        def action():
            if not feedback:
                return row["actions"][t.steps] if t.steps < len(row["actions"]) else "stop"
            public = observation(
                t, "servo", meta["prompt"], t.steps, None, True, task=MARBLE, camera_only=True
            )
            if public["time_ms"] != 50 * t.steps or not public.get("start_at_gate"):
                raise ValueError("Invalid camera clock or missing handoff")
            for frame in [*public["rgb_history"], public["rgb"]]:
                frames.update(frame.tobytes())
            return actor.act(public)

        command = action()
        active = []
        with phase(t, after):
            while not (isinstance(command, str) and command == "stop"):
                active.append(list(command))
                t.step(command)
                if t.done:
                    break
                command = action()
        if before == after == 1000 and (
            any(row[k] != v for k, v in t.result().items()) or row["actions"] != prefix + active
        ):
            raise ValueError(f"Nominal replay differs for {case.id}")
        return {
            "case": case.id,
            "approach_us": before,
            "control_us": after,
            "handoff": initial,
            "active_commands": len(active),
            "active_sha256": digest(active),
            **({"rgb_sha256": frames.hexdigest()} if feedback else {}),
            **gate.summary(),
        }


def audit(folder, *, feedback=False):
    folder = Path(folder)
    meta, rows, cases = read_run(folder)
    if meta["protocol"] != gate_start.protocol(meta.get("union_deck", False)) or not meta.get(
        "start_at_gate"
    ):
        raise ValueError("Expected a recorded Escapement continuation")
    if feedback and meta["policy"] not in (
        "turnstile_marble.py:Policy",
        "turnstile_marble.py:EarlyRetreat",
    ):
        raise ValueError("Feedback requires the bundled turnstile visual controller")
    runs = []
    for case, row in zip(cases, rows, strict=True):
        handoffs = {}
        for before, after in schedule(feedback):
            result = replay(meta, case, row, before, after, feedback=feedback)
            if handoffs.setdefault(before, result["handoff"]) != result["handoff"]:
                raise ValueError("Changed initial conditions for the same approach")
            runs.append(result)
            print(case.id, before, after, result["reason"], result["goal_error_mm"], flush=True)
    return {
        "scope": "Solver sensitivity only. All commands start at reset. The step changes at takeover without resetting the simulator.",
        "mode": "fresh visual control" if feedback else "frozen increments",
        "mujoco": mj.__version__,
        "episodes_sha256": sha256((folder / "episodes.jsonl").read_bytes()).hexdigest(),
        "runs": runs,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--feedback", action="store_true")
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a new report")
    report = audit(args.folder, feedback=args.feedback)
    with args.out.open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
