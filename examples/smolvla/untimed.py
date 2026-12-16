"""Watch a single unscored SmolVLA attempt until a physical outcome or user stop."""

import argparse
import json
import shlex
from contextlib import ExitStack, closing
from datetime import UTC, datetime
from pathlib import Path

from marble_maze.control import MarbleTrial
from marble_maze.layout import cases

from reasoning_bench.live import LiveViewer
from reasoning_bench.policies import load_policy
from reasoning_bench.protocol import MARBLE, TASKS, observation
from reasoning_bench.robots import select_robot


def watch(trial, viewer, agent, log):
    while not trial.done and viewer.window is not None:
        obs = observation(
            trial, "continuous", TASKS[MARBLE].prompt, trial.steps, None, True, task=MARBLE
        )
        obs["remaining"] = None
        action = agent.act(obs)
        viewer.action(trial.steps + 1, action)
        trial.step(action)
        log.write(
            json.dumps(
                {
                    "step": trial.steps,
                    "time_s": round(trial.data.time, 3),
                    "action": action,
                    "marble": trial.marble(),
                },
                allow_nan=False,
            )
            + "\n"
        )
        if trial.steps % 100 == 0:
            print(
                f"{trial.data.time:.1f} s   {trial.steps} actions   "
                f"goal distance {trial.result()['goal_error_mm']:.1f} mm",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-python", default="runs/smolvla-env/bin/python")
    parser.add_argument("--root", default="runs/smolvla-model")
    parser.add_argument(
        "--tilt-only", action="store_true", help="Script pickup and maintain height."
    )
    smoke = {c.id: c for c in cases("smoke")}
    parser.add_argument("--case", choices=smoke, default="mm-0000-B")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    folder = args.out or Path("runs") / datetime.now(UTC).strftime("untimed-%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    robot, arm = select_robot("so101", task=MARBLE, passive_pitch=True)
    case = smoke[args.case]
    command = [
        args.worker_python,
        "-B",
        "-u",
        str(Path(__file__).with_name("worker.py")),
        "--root",
        args.root,
    ]
    if args.tilt_only:
        command.append("--tilt-only")
    name = "SmolVLA steering" if args.tilt_only else "SmolVLA all commands"
    setup = {
        "task": MARBLE,
        "policy": name,
        "robot": robot,
        "arm": arm,
        "budget": None,
        "case_ids": [case.id],
        "scored": False,
        "prompt": TASKS[MARBLE].prompt,
    }
    (folder / "demo.json").write_text(json.dumps(setup, indent=2) + "\n")
    print(f"{name}   {case.id}   untimed, unscored   {folder}", flush=True)
    with ExitStack() as stack:
        agent = stack.enter_context(
            closing(load_policy("exec:" + shlex.join(command), timeout=180))
        )
        agent.reset()
        viewer = stack.enter_context(closing(LiveViewer(setup)))
        trial = stack.enter_context(
            closing(MarbleTrial(case.layout, arm=arm, on_frame=viewer.frame, step_limit=None))
        )
        trial.robot = robot
        log = stack.enter_context((folder / "actions.jsonl").open("x", buffering=1))
        viewer.begin(case.id, 1, trial)
        try:
            watch(trial, viewer, agent, log)
        except KeyboardInterrupt:
            pass
        result = trial.result()
        (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        viewer.end(trial, result)


if __name__ == "__main__":
    main()
