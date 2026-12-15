"""Command line entry point for Reasoning Bench."""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from linked_mazes.presets import PRESETS

from . import __version__
from .policies import PolicyError
from .protocol import BLIND, TASK, TASKS
from .replay import replay
from .report import display, read_run, summarize
from .robots import BASELINES, BUILTINS, OCCLUSIONS, ROBOTS, SENSORS, default_robot, select_robot
from .runner import run


def parser():
    cli = argparse.ArgumentParser(
        prog="reasoning-bench", description="Evaluate a robot policy in MuJoCo."
    )
    cli.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List tasks and standard splits")
    commands.add_parser("robots", help="List available robots and custom URDF options")
    describe = commands.add_parser(
        "describe", help="Print the goal, observations and action budgets"
    )
    describe.add_argument("task", choices=TASKS, nargs="?", default=TASK)
    evaluate = commands.add_parser("run", help="Evaluate a policy on both variants of each seed")
    evaluate.add_argument("--task", choices=TASKS, default=TASK, help=f"Task (default {TASK})")
    tracks = tuple(dict.fromkeys(t for spec in TASKS.values() for t in spec.budgets))
    splits = tuple(dict.fromkeys(s for spec in TASKS.values() for s in spec.suites))
    evaluate.add_argument("--track", choices=tracks, help="Override the task's default track")
    evaluate.add_argument(
        "--occlusion",
        choices=OCCLUSIONS,
        default="none",
        help="Linked Mazes visual covers. Covers enable RGB for custom policies. "
        "Oracle and greedy retain map access. Probe is a blind discrete baseline.",
    )
    evaluate.add_argument(
        "--sensors",
        choices=SENSORS,
        help="Blind Keys feedback channels (default both for Blind Keys, none elsewhere)",
    )
    robot = evaluate.add_argument_group("robot")
    robot.add_argument(
        "--robot", choices=ROBOTS, help="Default g1 for Marble Maze, carriage elsewhere"
    )
    robot.add_argument(
        "--urdf", type=Path, metavar="PATH", help="Custom model, implies --robot urdf"
    )
    robot.add_argument("--base-link", help="Base link of the custom URDF chain")
    robot.add_argument("--ee-link", help="End-effector link of the custom URDF chain")
    robot.add_argument(
        "--home",
        help="Comma-separated URDF home values in moving joint order, e.g. --home=-0.1,0.2",
    )
    evaluate.add_argument(
        "--policy",
        required=True,
        help=f"{', '.join(BUILTINS)}, module:name, path.py:name or exec:command",
    )
    evaluate.add_argument(
        "--name", help="Public label for a custom model, checkpoint or configuration"
    )
    which = evaluate.add_mutually_exclusive_group()
    which.add_argument(
        "--split", choices=splits, default="smoke", help="Frozen suite (default smoke)"
    )
    which.add_argument("--seeds", type=int, nargs="+", help="Custom seeds, both variants per seed")
    prompts = evaluate.add_mutually_exclusive_group()
    prompts.add_argument("--prompt", help="Replace the goal text, keeping the physical task fixed")
    prompts.add_argument(
        "--prompt-file", type=Path, help="Read custom prompt text from a UTF-8 file"
    )
    evaluate.add_argument(
        "--rgb", action="store_true", help="Send the task's RGB observation to the policy"
    )
    evaluate.add_argument(
        "--timeout", type=float, default=60, help="Seconds per external worker request (default 60)"
    )
    evaluate.add_argument(
        "--out", type=Path, help="New or empty folder (default runs/<UTC timestamp>)"
    )
    report = commands.add_parser("report", help="Recompute metrics from a full episode log")
    report.add_argument("folder", type=Path)
    for sub in (evaluate, report):
        sub.add_argument("--json", action="store_true", help="Print the summary as JSON")
    play = commands.add_parser("replay", help="Re-simulate logged actions and verify the outcomes")
    play.add_argument("folder", type=Path)
    play.add_argument("--case", help="Verify just one episode, e.g. lm-0000-A")
    play.add_argument("--video", type=Path, help="Render one case to MP4, defaulting to the first")
    return cli


def dispatch(args):
    if args.command == "robots":
        print("carriage   Reference mechanism (default except for Marble Maze)")
        for name, arm in sorted(PRESETS.items()):
            print(f"{name:10} {len(arm['home'])} joints   {arm['base_link']} → {arm['ee_link']}")
        print("           Marble Maze defaults to g1")
        print("urdf       Custom chain selected with --urdf PATH")
        print("           Optional --base-link NAME --ee-link NAME --home=q1,q2,...")
        return 0
    if args.command == "list":
        for i, (name, spec) in enumerate(TASKS.items(), 1):
            print(f"{i:02}   {name}   {spec.title}   /   {', '.join(spec.budgets)}")
            for key, seeds in spec.suites.items():
                print(f"     {key:6}  {len(seeds):2} pairs   {len(seeds) * 2:2} episodes")
        return 0
    if args.command == "describe":
        spec = TASKS[args.task]
        print(
            f"{spec.title}   /   {spec.protocol}   /   default {spec.default_track} "
            f"with {default_robot(args.task)}\n\n{spec.prompt}"
        )
        print(
            "\nObservations include the prompt, instructions and proprioception. "
            "Add --rgb for images."
        )
        for track, budget in spec.budgets.items():
            print(f"\n{track}   /   {budget} actions\n{spec.instructions[track]}")
            print(f"Built-in policies   {', '.join(BASELINES[args.task, track])}")
        if args.task == BLIND:
            print(
                "\nUse --sensors touch, audio, both (default) or none. "
                "The sense baseline uses policy observations. The oracle receives the key order."
                "\nThe report includes mean probes and the mean length of the correct prefix."
            )
        elif args.task == TASK:
            print(
                "\nUse --occlusion none (default), partial or hard. "
                "Probe uses move feedback without looking at the board."
            )
        print("\nScore = 100 × fraction of pairs with both variants solved.")
        return 0
    if args.command == "replay":
        verified = replay(args.folder, args.case, args.video)
        print(f"Verified {len(verified)} episode(s)" + (f"   {args.video}" if args.video else ""))
        return 0
    if args.command == "report":
        manifest, rows, _ = read_run(args.folder)
        result = summarize(manifest, rows)
    else:
        robot, arm = select_robot(
            args.robot,
            task=args.task,
            urdf=args.urdf,
            base_link=args.base_link,
            ee_link=args.ee_link,
            home=args.home,
        )
        folder = args.out or Path("runs") / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
        print(f"Run directory   {folder}", file=sys.stderr)
        result = run(
            out=folder,
            policy=args.policy,
            task=args.task,
            occlusion=args.occlusion,
            sensors=args.sensors,
            robot=robot,
            arm=arm,
            split=args.split,
            seeds=tuple(args.seeds) if args.seeds else None,
            track=args.track,
            prompt=prompt,
            rgb=args.rgb,
            timeout=args.timeout,
            name=args.name,
            progress=not args.json,
        )
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        display(result)
    return 1 if result["outcomes"].get("invalid_action") else 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return dispatch(args)
    except (
        OSError,
        ValueError,
        PolicyError,
        KeyError,
        TypeError,
        RuntimeError,
        OverflowError,
    ) as exc:
        print(f"reasoning-bench: {exc}", file=sys.stderr)
        return 2
