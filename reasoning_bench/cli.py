"""Command line entry point for Reasoning Bench."""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from linked_mazes.suites import SUITES

from . import __version__
from .policies import PolicyError
from .protocol import BUDGETS, INSTRUCTIONS, PROMPT, PROTOCOL, TASK
from .replay import replay
from .report import display, read_run, summarize
from .runner import BUILTINS, run


def parser():
    cli = argparse.ArgumentParser(
        prog="reasoning-bench", description="Evaluate a robot policy in MuJoCo."
    )
    cli.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List tasks and standard splits")
    describe = commands.add_parser(
        "describe", help="Print the goal, observations and action budgets"
    )
    describe.add_argument("task", choices=[TASK], nargs="?", default=TASK)
    evaluate = commands.add_parser("run", help="Evaluate a policy on both variants of each seed")
    evaluate.add_argument("--task", choices=[TASK], default=TASK)
    evaluate.add_argument("--track", choices=BUDGETS, default="discrete")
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
        "--split", choices=SUITES, default="smoke", help="Frozen suite (default smoke)"
    )
    which.add_argument("--seeds", type=int, nargs="+", help="Custom seeds, both variants per seed")
    prompts = evaluate.add_mutually_exclusive_group()
    prompts.add_argument(
        "--prompt", default=PROMPT, help="Replace the goal text, keeping the physical task fixed"
    )
    prompts.add_argument(
        "--prompt-file", type=Path, help="Read custom prompt text from a UTF-8 file"
    )
    evaluate.add_argument(
        "--rgb", action="store_true", help="Send the overhead RGB observation to the policy"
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
    if args.command == "list":
        print(f"01   {TASK}   Linked Mazes   /   discrete, continuous")
        for key, seeds in SUITES.items():
            print(f"     {key:6}  {len(seeds):2} pairs   {len(seeds) * 2:2} episodes")
        return 0
    if args.command == "describe":
        print(f"01   Linked Mazes   /   {PROTOCOL}\n\n{PROMPT}")
        print(
            "\nObservations include the prompt, instructions and carriage proprioception. "
            "Add --rgb for overhead images."
        )
        for track, budget in BUDGETS.items():
            print(f"\n{track}   /   {budget} actions\n{INSTRUCTIONS[track]}")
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
        folder = args.out or Path("runs") / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
        print(f"Run directory   {folder}", file=sys.stderr)
        result = run(
            out=folder,
            policy=args.policy,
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
    except (OSError, ValueError, PolicyError, KeyError, TypeError, RuntimeError) as exc:
        print(f"reasoning-bench: {exc}", file=sys.stderr)
        return 2
