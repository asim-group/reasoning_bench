"""Command line entry point for Reasoning Bench."""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from lab import cli as lab_cli
from lab import cycle
from lab.domino import PROFILE as DOMINO_PROFILE
from lab.keeper import KEEPER_CAMERAS
from lab.palm import PROFILE as PALM_PROFILE

from reasoning_bench.presets import PRESETS

from . import __version__
from .agent import IMAGES, transcript
from .native import MODELS
from .policies import PolicyError
from .protocol import BALANCE, FOUR_MARBLES, MARBLE, TASK, TASKS, TRAY_TASKS
from .replay import replay
from .report import display, read_run, summarize
from .robots import BASELINES, BUILTINS, OCCLUSIONS, ROBOTS, default_robot, select_robot
from .runner import run


def _default_embodiment(task):
    setup = "pair with passive pitch" if task in TRAY_TASKS else "arm"
    return f"{default_robot(task)} {setup}"


def _chain_options(group):
    group.add_argument("--base-link", help="Base link of the custom URDF chain (default root)")
    group.add_argument("--ee-link", help="End-effector link before any moving fingers")
    group.add_argument(
        "--home",
        help="Comma-separated URDF home values in moving joint order, e.g. --home=-0.1,0.2",
    )
    group.add_argument(
        "--pairing",
        choices=("mirrored", "identical"),
        help="Custom arms on Marble Maze and Four Marbles. Mirror the chain (default) or use two identical copies.",
    )
    group.add_argument(
        "--passive-pitch",
        action="store_true",
        help="Add a passive hinge at each tray handle. Included with --robot so101.",
    )


def parser():
    cli = argparse.ArgumentParser(
        prog="reasoning-bench", description="Evaluate a robot policy in MuJoCo."
    )
    cli.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = cli.add_subparsers(dest="command", required=True)
    cycle.add_parser(commands)
    commands.add_parser("list", help="List tasks and standard splits")
    commands.add_parser("robots", help="List available robots and custom URDF options")
    commands.add_parser("models", help="List model providers and their API key variables")
    trace = commands.add_parser("transcript", help="Inspect model calls and measured outcomes")
    trace.add_argument("folder", type=Path)
    trace.add_argument("--case", help="Only show this episode")
    physics = commands.add_parser(
        "check-physics", help="Audit gravity, rolling or balance dynamics"
    )
    physics.add_argument("--task", choices=(MARBLE, BALANCE), default=MARBLE)
    physics.add_argument("--json", action="store_true", help="Print all measurements as JSON")
    inspect = commands.add_parser("inspect-urdf", help="List URDF links or check task IK reach")
    inspect.add_argument("urdf", type=Path, metavar="PATH")
    inspect.add_argument("--task", choices=TASKS, help="Probe this task without a policy")
    _chain_options(inspect)
    describe = commands.add_parser(
        "describe", help="Print the goal, observations and action budgets"
    )
    all_tasks = (*TASKS, *lab_cli.TASKS)
    describe.add_argument("task", choices=all_tasks, nargs="?", default=TASK)
    evaluate = commands.add_parser("run", help="Evaluate a policy on the selected task and seeds")
    evaluate.add_argument("--task", choices=all_tasks, default=TASK, help=f"Task (default {TASK})")
    evaluate.add_argument(
        "--renderer",
        choices=(
            "mujoco",
            "cycles",
            "cycles-window",
            "cycles-lens",
            "cycles-machined",
            "cycles-molded",
            *KEEPER_CAMERAS,
        ),
        help="Policy camera renderer. Balance supports cycles and cycles-lens with --camera-only. "
        "Pendulum Dock and Reversing Rail support cycles-window. "
        "Reversing Rail supports cycles-lens at f/3.2 and cycles-machined with recessed bearings. "
        "Bayonet seeds from 128 support cycles-machined with enclosed guides, "
        "cycles-molded with a textured handle and gripper and cycles-lens at f/7.1. "
        "Covered Spring Latch offers workshop, stereo or benchpair with a matte backdrop.",
    )
    evaluate.add_argument(
        "--domino-profile",
        choices=(DOMINO_PROFILE,),
        help="Domino Fork with separate hand and tile contacts, finer integration and a shorter sweep.",
    )
    evaluate.add_argument(
        "--palm-profile",
        choices=(PALM_PROFILE,),
        help="Fit the palm collider to the Panda housing in Balance, core lab tasks and Planar Scale Transfer. Default uses the URDF.",
    )
    evaluate.add_argument(
        "--fitted-pads",
        action="store_true",
        help="Reversing Rail. Fit rigid collision pads to the Panda fingertip mesh and render matte rubber in Cycles.",
    )
    evaluate.add_argument(
        "--pad-monitor",
        choices=("report", "guard", "force"),
        help="Covered Spring Latch. Report pad bounds, guard travel, or also interrupt sustained pad loads.",
    )
    evaluate.add_argument(
        "--start-at-gate",
        action="store_true",
        help="Escapement diagnostic. Replay both arms up to a shared pre-contact handoff. "
        "With --union-deck, use seeds 0, 3, 17–22 or 364.",
    )
    evaluate.add_argument(
        "--share-reset",
        action="store_true",
        help="Reuse an identical Cycles reset within paired Runoff, Four Marbles or Balance trials.",
    )
    evaluate.add_argument(
        "--support",
        choices=("contact",),
        help="Carry the SO-101 servo tray on physical stand contacts before pickup.",
    )
    evaluate.add_argument(
        "--union-deck",
        action="store_true",
        help="Treat adjoining slabs as one contact surface in SO-101 servo runs of Runoff, "
        "Turnstile, Escapement and Four Marbles, including the calibrated gate handoff.",
    )
    evaluate.add_argument(
        "--refine-impacts",
        action="store_true",
        help="Deflect servo only. Use 0.125 ms integration near approaching collisions.",
    )
    evaluate.add_argument(
        "--servo-monitor",
        action="store_true",
        help="End repetitions early on projected height or wrist moment warnings for tray agents.",
    )
    evaluate.add_argument(
        "--tray-estimate",
        action="store_true",
        help="Estimate tray center and velocity for agents from public wrist and arm readings.",
    )
    evaluate.add_argument(
        "--wrist-sensors",
        action="store_true",
        help="Add encoder-derived handle midpoint and two six-axis handle readings on tray servo tasks.",
    )
    evaluate.add_argument(
        "--camera",
        choices=("perspective", "inspection", "skylight", "diffuse", "scale"),
        help="Scale removes arm telemetry on Balance. Perspective on either tray, inspection or skylight for Escapement, skylight or diffuse for Four Marbles, or inspection for Domino Fork impact-v1.",
    )
    evaluate.add_argument(
        "--lighting",
        choices=("panel",),
        help="Soft shadows in camera-only Marble Maze. Uses 16 light samples per exposure.",
    )
    evaluate.add_argument(
        "--interface",
        choices=("hybrid", "joints", "servo"),
        help="Choose a Lab control interface, or servo for direct SO-101 joints on either tray.",
    )
    evaluate.add_argument(
        "--named-joints",
        action="store_true",
        help="Have a Panda servo model specify each joint, opening and duration by name.",
    )
    evaluate.add_argument(
        "--rated-joints",
        action="store_true",
        help="Stretch Panda Lab paths to the speed limits and check measured speeds at every physics step.",
    )
    tracks = tuple(dict.fromkeys(t for spec in TASKS.values() for t in spec.budgets))
    splits = tuple(dict.fromkeys(s for spec in TASKS.values() for s in spec.suites))
    evaluate.add_argument(
        "--track",
        choices=tracks,
        help="Simulator action format. Both tray tasks support servo with --camera-only.",
    )
    evaluate.add_argument(
        "--maze",
        choices=(
            "classic",
            "precision",
            "runoff",
            "turnstile",
            "escapement",
            "stagger",
            "shallow",
            "deflect",
        ),
        default="classic",
        help="Marble Maze layouts, or stagger, shallow and deflect for interior pockets on Four Marbles servo.",
    )
    evaluate.add_argument(
        "--ball",
        choices=("solid", "shell", "paired"),
        help="Runoff ball construction, or paired for visually identical Four Marbles servo layouts with swapped inertia.",
    )
    evaluate.add_argument(
        "--level",
        type=int,
        choices=(1, 2, 3, 4, 5),
        help="Balance levels 1–5 or Lab levels 1–3 (default 1).",
    )
    evaluate.add_argument(
        "--camera-only",
        action="store_true",
        help="Read marble motion, the Balance needle or Lab object state from RGB. Keeps proprioception.",
    )
    evaluate.add_argument(
        "--camera-noise",
        choices=("bright", "dim", "dim-blur"),
        help="Pendulum Dock and Reversing Rail. Apply simulated photon and readout noise to policy images.",
    )
    evaluate.add_argument(
        "--noise-seed",
        type=int,
        help="Repeat a camera noise draw across trials. Defaults to 0 with --camera-noise.",
    )
    evaluate.add_argument(
        "--motion-pair",
        action="store_true",
        help="Pendulum Dock and Reversing Rail. Include the side image from 40 ms before each post-motion decision.",
    )
    evaluate.add_argument(
        "--start-grasped",
        action="store_true",
        help="Moving Catch servo diagnostic. Replay a fixed grasp before the first decision.",
    )
    evaluate.add_argument(
        "--occlusion",
        choices=OCCLUSIONS,
        default="none",
        help="Both mazes support partial and hard. Marble Maze also supports simple and medium. "
        "Covers enable RGB for custom policies. Oracle and greedy retain map access.",
    )
    robot = evaluate.add_argument_group("robot")
    defaults = ", ".join(
        f"{_default_embodiment(task)} for {spec.title}" for task, spec in TASKS.items()
    )
    robot.add_argument(
        "--robot",
        choices=(*ROBOTS, *MODELS),
        help=f"Defaults are {defaults}. Select carriage for the control fixture.",
    )
    robot.add_argument(
        "--robots",
        nargs="+",
        action="extend",
        choices=(*sorted(PRESETS), *MODELS, "carriage"),
        help="Compare presets on the same cases. Each robot gets its own run under --out.",
    )
    robot.add_argument(
        "--urdf", type=Path, metavar="PATH", help="Custom model, implies --robot urdf"
    )
    _chain_options(robot)
    evaluate.add_argument(
        "--policy",
        help=f"agent, {', '.join(BUILTINS)}, reference (Lab), module:name, path.py:name or exec:command",
    )
    agent = evaluate.add_argument_group("LLM agent")
    models = agent.add_mutually_exclusive_group()
    models.add_argument(
        "--model", metavar="PROVIDER/MODEL", help="Use the agent policy with this model"
    )
    models.add_argument(
        "--models",
        nargs="+",
        metavar="PROVIDER/MODEL",
        help="Compare models with the same robot and cases",
    )
    agent.add_argument(
        "--images", choices=IMAGES, help="Camera access per decision (default always)"
    )
    agent.add_argument("--save-frames", action="store_true", help="Save the PNGs sent to the model")
    agent.add_argument("--base-url", help="API root for compatible/ models only")
    agent.add_argument(
        "--max-calls", type=int, help="Maximum model calls per episode (64 or 3 for Lab)"
    )
    evaluate.add_argument(
        "--name", help="Public label for a custom model, checkpoint or configuration"
    )
    which = evaluate.add_mutually_exclusive_group()
    which.add_argument(
        "--split", choices=splits, default="smoke", help="Frozen suite (default smoke)"
    )
    which.add_argument(
        "--seeds", type=int, nargs="+", help="One Lab episode or both paired variants per seed"
    )
    prompts = evaluate.add_mutually_exclusive_group()
    prompts.add_argument("--prompt", help="Replace the goal text, keeping the physical task fixed")
    prompts.add_argument(
        "--prompt-file", type=Path, help="Read custom prompt text from a UTF-8 file"
    )
    evaluate.add_argument(
        "--rgb", action="store_true", help="Send the task's RGB observation to the policy"
    )
    evaluate.add_argument(
        "--live",
        action="store_true",
        help="Watch the evaluation in a local window at simulation speed. Space pauses, Esc hides.",
    )
    evaluate.add_argument(
        "--timeout",
        type=float,
        default=60,
        help="Worker or API socket timeout in seconds (default 60)",
    )
    evaluate.add_argument(
        "--out", type=Path, help="New or empty folder (default runs/<UTC timestamp>)"
    )
    report = commands.add_parser("report", help="Recompute metrics from a full episode log")
    report.add_argument("folder", type=Path)
    report.add_argument(
        "--max-hand-n", type=float, help="Lab diagnostic, maximum peak hand load in newtons"
    )
    report.add_argument(
        "--max-impulse-ns",
        type=float,
        help="Lab diagnostic, maximum accumulated normal impulse in N s",
    )
    report.add_argument(
        "--max-sim-s", type=float, help="Lab diagnostic, maximum elapsed simulation time in seconds"
    )
    for sub in (evaluate, report):
        sub.add_argument("--json", action="store_true", help="Print the summary as JSON")
    play = commands.add_parser("replay", help="Re-simulate logged actions and verify the outcomes")
    play.add_argument("folder", type=Path)
    play.add_argument("--case", help="Verify just one episode, e.g. lm-0000-A")
    play.add_argument("--video", type=Path, help="Render one case to MP4, defaulting to the first")
    return cli


def _compare(args, folder, options):
    """Run each robot independently. Publish the comparison only when every run finishes."""
    if args.passive_pitch or any(
        v is not None
        for v in (args.robot, args.urdf, args.base_link, args.ee_link, args.home, args.pairing)
    ):
        raise ValueError("--robots cannot be combined with --robot or custom URDF options")
    if len(set(args.robots)) != len(args.robots):
        raise ValueError("Choose each robot only once with --robots")
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError(f"Choose an empty output directory. {folder} contains existing files")

    arms = 2 if args.task in TRAY_TASKS else 1
    results = {}
    for robot in args.robots:
        if not args.json:
            print(f"Robot   {robot}", file=sys.stderr)
        selector, arm = select_robot(robot, task=args.task)
        summary = run(out=folder / robot, robot=selector, arm=arm, **options)
        preset = arm or PRESETS.get(robot)
        results[robot] = {
            **summary,
            "arm_count": arms if preset else 0,
            "joints_per_arm": len(preset["home"]) if preset else 0,
        }
    shared = (
        "task",
        "protocol",
        "track",
        "split",
        "policy",
        "prompt_sha256",
        "canonical_prompt",
        "privileged",
        "rgb",
        "occlusion",
    )
    comparison = {key: results[args.robots[0]][key] for key in shared}
    if args.task == MARBLE:
        comparison["maze"] = args.maze
        if args.maze == "runoff":
            comparison["ball"] = args.ball or "solid"
    if args.task in TRAY_TASKS:
        if args.task == FOUR_MARBLES and args.maze in ("stagger", "shallow", "deflect"):
            comparison.update(maze=args.maze, union_deck=True)
        if args.task == FOUR_MARBLES and args.ball:
            comparison["ball"] = args.ball
        if args.camera_only:
            comparison["camera_only"] = True
            if args.lighting:
                comparison["lighting"] = args.lighting
            if args.camera:
                comparison["camera"] = args.camera
            if args.renderer == "cycles":
                comparison["renderer"] = args.renderer
            if args.share_reset or (
                args.task == FOUR_MARBLES and args.renderer == "cycles" and args.ball == "paired"
            ):
                comparison["share_reset"] = True
            if args.start_at_gate:
                comparison["start_at_gate"] = True
            if args.support:
                comparison["support"] = args.support
            if args.wrist_sensors:
                comparison["wrist_sensors"] = True
            if args.tray_estimate:
                comparison["tray_estimate"] = True
            if args.servo_monitor:
                comparison["servo_monitor"] = True
            if args.union_deck:
                comparison["union_deck"] = True
            if args.refine_impacts:
                comparison["refine_impacts"] = True
    if args.task == BALANCE:
        comparison["level"] = results[args.robots[0]]["level"]
        comparison["camera_only"] = args.camera_only
        for key in ("camera", "renderer", "share_reset"):
            if key in results[args.robots[0]]:
                comparison[key] = results[args.robots[0]][key]
    comparison.update(seeds=args.seeds, robots=results)
    text = json.dumps(comparison, indent=2, allow_nan=False)
    with (folder / "comparison.json").open("x", encoding="utf-8") as file:
        file.write(text + "\n")
    if args.json:
        print(text)
    else:
        labels = [comparison[k] for k in ("task", "track", "split", "policy")]
        if args.task in TRAY_TASKS:
            if "maze" in comparison:
                labels.append(f"maze {comparison['maze']}")
            if "ball" in comparison:
                labels.append(f"ball {comparison['ball']}")
            if comparison.get("camera_only"):
                labels.append("camera-only")
            if "lighting" in comparison:
                labels.append(f"lighting {comparison['lighting']}")
            if "camera" in comparison:
                labels.append(comparison["camera"])
            if "renderer" in comparison:
                labels.append(comparison["renderer"])
            if comparison.get("share_reset"):
                labels.append("shared reset")
            if comparison.get("start_at_gate"):
                labels.append("gate continuation")
            if "support" in comparison:
                labels.append("contact stand")
            if comparison.get("wrist_sensors"):
                labels.append("wrist sensors")
            if comparison.get("tray_estimate"):
                labels.append("tray estimate")
            if comparison.get("servo_monitor"):
                labels.append("servo monitor")
            if comparison.get("union_deck"):
                labels.append("union deck")
            if comparison.get("refine_impacts"):
                labels.append("refined impacts")
        if "level" in comparison:
            labels.append(f"level {comparison['level']}")
            labels.append("camera-only" if comparison["camera_only"] else "numeric needle")
        print("   /   ".join(labels))
        access = "privileged" if comparison["privileged"] else "policy observations"
        print(f"{access}   /   occlusion {comparison['occlusion']}")
        print("Robot        Joints       Score     Pairs solved   Episodes solved   Peak force (N)")
        for robot, row in results.items():
            joints = f"{row['arm_count']} x {row['joints_per_arm']}" if row["arm_count"] else "-"
            pairs = f"{row['pairs_solved']}/{row['pairs']}"
            episodes = f"{row['successes']}/{row['episodes']}"
            print(
                f"{robot:12} {joints:9} {row['score']:7g} {pairs:>16} "
                f"{episodes:>17} {row['peak_force_n']:>16g}"
            )
    return int(any(row["outcomes"].get("invalid_action") for row in results.values()))


def _compare_models(models, folder, options):
    """Run each model in a separate folder. Validate all keys before any paid request."""
    from .providers import resolve

    if len(set(models)) != len(models) or len(models) < 2:
        raise ValueError("Choose at least two distinct model identifiers with --models")
    if options["name"]:
        raise ValueError("--name would hide model identity in a comparison")
    for model in models:
        resolve(model, base_url=options["base_url"])
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError(f"Choose an empty output directory. {folder} contains existing files")
    scores = {}
    for i, model in enumerate(models, 1):
        target = folder / f"model-{i:02}"
        print(f"{model}   {target}", file=sys.stderr)
        scores[model] = run(out=target, **{**options, "model": model})
    text = json.dumps({"models": scores}, indent=2, allow_nan=False)
    (folder / "comparison.json").write_text(text + "\n", encoding="utf-8")
    if options["progress"]:
        for model, result in scores.items():
            print(
                f"{model}   {result['score']:g}/100   "
                f"{result['successes']}/{result['episodes']} solved"
            )
    else:
        print(text)
    return int(any(s["outcomes"].get("invalid_action") for s in scores.values()))


def dispatch(args):
    if args.command == "run" and args.rated_joints and args.task not in lab_cli.TASKS:
        raise ValueError("--rated-joints requires a Panda Lab task")
    if args.command == "run" and args.named_joints and args.task not in lab_cli.TASKS:
        raise ValueError("--named-joints requires a Panda lab model on --interface servo")
    if (
        args.command == "run"
        and args.servo_monitor
        and not (args.task in TRAY_TASKS and args.wrist_sensors and (args.model or args.models))
    ):
        raise ValueError("--servo-monitor requires a tray servo agent with --wrist-sensors")
    if (
        args.command == "run"
        and args.tray_estimate
        and not (args.task in TRAY_TASKS and args.wrist_sensors and (args.model or args.models))
    ):
        raise ValueError("--tray-estimate requires a tray servo agent with --wrist-sensors")
    if (
        args.command == "run"
        and (args.pad_monitor or args.renderer in KEEPER_CAMERAS)
        and args.task != "spring-latch"
    ):
        raise ValueError(
            "Pad monitoring and workshop, stereo or benchpair cameras require covered Spring Latch"
        )
    if args.command == "run" and args.fitted_pads and args.task != "reversing-rail":
        raise ValueError("--fitted-pads requires Reversing Rail")
    if args.command == "run" and args.domino_profile and args.task != "domino-fork":
        raise ValueError("--domino-profile requires --task domino-fork")
    if args.command == "run" and args.palm_profile and args.task not in (*lab_cli.TASKS, BALANCE):
        raise ValueError(
            "--palm-profile requires Balance, a core Panda lab task or Planar Scale Transfer"
        )
    if (
        args.command == "run"
        and args.refine_impacts
        and (args.task != FOUR_MARBLES or args.maze != "deflect")
    ):
        raise ValueError("--refine-impacts requires Four Marbles servo with --maze deflect")
    if (
        args.command == "run"
        and args.renderer == "cycles-window"
        and args.task not in lab_cli.DOCK_TASKS
    ):
        raise ValueError("Window lighting requires Pendulum Dock or Reversing Rail")
    if args.command == "run" and args.renderer == "cycles-molded" and args.task != "bayonet":
        raise ValueError("Molded hardware requires Bayonet")
    if (
        args.command == "run"
        and args.renderer in ("cycles-lens", "cycles-machined")
        and args.task not in ("reversing-rail", "bayonet")
        and not (args.task == BALANCE and args.renderer == "cycles-lens")
    ):
        raise ValueError("The fixed lens requires Reversing Rail, Bayonet or Balance")
    if args.command == "run" and args.union_deck and args.task not in TRAY_TASKS:
        raise ValueError("--union-deck requires --task marble-maze or four-marbles")
    if args.command == "run" and args.start_at_gate and args.task != MARBLE:
        raise ValueError("--start-at-gate requires --task marble-maze")
    if args.command == "run" and args.share_reset and args.task not in (*TRAY_TASKS, BALANCE):
        raise ValueError("--share-reset requires --task marble-maze, four-marbles or balance")
    if args.command == "run" and (
        args.support and args.task != MARBLE or args.wrist_sensors and args.task not in TRAY_TASKS
    ):
        raise ValueError(
            "--support requires Marble Maze and --wrist-sensors requires a tray servo task"
        )
    if (
        args.command == "run"
        and args.camera
        and args.task not in (*TRAY_TASKS, BALANCE, "domino-fork")
    ):
        raise ValueError(
            "--camera requires --task marble-maze, four-marbles, balance or domino-fork"
        )
    if (
        args.command == "run"
        and args.ball
        and not (
            (args.task == MARBLE and args.maze == "runoff")
            or (args.task == FOUR_MARBLES and args.ball == "paired")
        )
    ):
        raise ValueError(
            "--ball requires --task marble-maze --maze runoff or paired on Four Marbles servo"
        )
    if args.command == "run" and args.lighting and not (args.task == MARBLE and args.camera_only):
        raise ValueError("--lighting panel requires --task marble-maze --camera-only")
    if (
        args.command == "run"
        and (args.camera_noise or args.noise_seed is not None)
        and (args.task not in lab_cli.DOCK_TASKS or args.camera_noise is None)
    ):
        raise ValueError(
            "Choose --camera-noise on Pendulum Dock or Reversing Rail to use camera noise settings"
        )
    if args.command == "run" and args.motion_pair and args.task not in lab_cli.DOCK_TASKS:
        raise ValueError("--motion-pair is available only on Pendulum Dock and Reversing Rail")
    if args.command == "run" and args.start_grasped and args.task != "moving-catch":
        raise ValueError("--start-grasped is available only on Moving Catch")
    if args.command == "rsi":
        return cycle.dispatch(args)
    if args.command in ("run", "describe") and args.task in lab_cli.TASKS:
        return lab_cli.describe(args.task) if args.command == "describe" else lab_cli.evaluate(args)
    if args.command == "run" and args.interface:
        if args.task not in TRAY_TASKS or args.interface != "servo":
            raise ValueError("--interface is available on Lab tasks and tray tasks (servo only)")
        if args.track not in (None, "servo"):
            raise ValueError("--interface servo conflicts with the selected --track")
        args.track = "servo"
    if args.command == "run" and args.renderer and args.task not in (*TRAY_TASKS, BALANCE):
        raise ValueError("--renderer is available on Lab tasks, tray tasks and Balance")
    if args.command in ("replay", "report", "transcript") and lab_cli.is_lab(args.folder):
        return lab_cli.inspect(args)
    if args.command == "report" and any(
        v is not None for v in (args.max_hand_n, args.max_impulse_ns, args.max_sim_s)
    ):
        raise ValueError("Hand force, impulse and time diagnostics require a Lab run")
    if args.command == "models":
        from .providers import KEYS

        print(
            "Use --model PROVIDER/MODEL. Choose a model with tool calling and vision, or use --images never."
        )
        for provider, names in KEYS.items():
            print(f"{provider + '/':14}  {' or '.join(names)}")
        print("codex/          signed-in Codex CLI")
        print("For a shared key use openrouter/VENDOR/MODEL. For compatible/ specify --base-url.")
        return 0
    if args.command == "transcript":
        transcript(args.folder, args.case)
        return 0
    if args.command == "check-physics":
        if args.task == BALANCE:
            from balance.physics_check import check, show

            report = check()
            if args.json:
                print(json.dumps(report, indent=2, allow_nan=False))
            else:
                show(report)
            return int(not report["passed"])
        from .physics_check import format_check, run_check

        report = run_check()
        print(json.dumps(report, indent=2, allow_nan=False) if args.json else format_check(report))
        return int(not report["passed"])
    if args.command == "inspect-urdf":
        from .inspection import inspect_urdf

        return inspect_urdf(
            args.urdf,
            task=args.task,
            base_link=args.base_link,
            ee_link=args.ee_link,
            home=args.home,
            pairing=args.pairing,
            passive_pitch=args.passive_pitch,
        )
    if args.command == "robots":
        print("Default robots")
        for task, spec in TASKS.items():
            print(f"  {spec.title:16} {_default_embodiment(task)}")
        print("\nUse --robot for one preset or --robots to compare presets.")
        for name, arm in sorted(PRESETS.items()):
            joints = len(arm["home"])
            print(
                f"{name:10} {joints} joints, 2 x {joints} joints on Marble Maze and Four Marbles   "
                f"{arm['base_link']} → {arm['ee_link']}"
            )
        for name, (tip, home) in MODELS.items():
            extra = " (passive pitch on both tray tasks)" if name == "so101" else ""
            print(
                f"{name:10} {len(home)} joints, manufacturer URDF and meshes, {tip} (mazes and Four Marbles){extra}"
            )
        print("carriage   Control fixture without robot arms")
        print("urdf       Custom chain selected with --urdf PATH")
        print("           Optional --base-link NAME --ee-link NAME --home=q1,q2,...")
        print(
            "           Use inspect-urdf PATH to list links. For two copies add --pairing identical on tray tasks."
        )
        return 0
    if args.command == "list":
        for i, (name, spec) in enumerate(TASKS.items(), 1):
            print(f"{i:02}   {name}   {spec.title}   /   {', '.join(spec.budgets)}")
            for key, seeds in spec.suites.items():
                print(f"     {key:6}  {len(seeds):2} pairs   {len(seeds) * 2:2} episodes")
        lab_cli.list_tasks(len(TASKS) + 1)
        return 0
    if args.command == "describe":
        spec = TASKS[args.task]
        print(
            f"{spec.title}   /   {spec.protocol}   /   default {spec.default_track} "
            f"with {_default_embodiment(args.task)}\n\n{spec.prompt}"
        )
        if args.task == BALANCE:
            print(
                "\nUse --robot panda (7 joints). Custom arms need 6+ joints and the Panda workspace."
            )
        else:
            copies = "2 x " if args.task in TRAY_TASKS else ""
            choices = {name: len(arm["home"]) for name, arm in PRESETS.items()}
            choices.update({name: len(home) for name, (_, home) in MODELS.items()})
            arms = ", ".join(f"{name} ({copies}{n} joints)" for name, n in sorted(choices.items()))
            print(f"\nUse --robot for one preset or --robots to compare {arms}.")
        print("Use --robot carriage for the control fixture or --urdf PATH for a custom chain.")
        print(
            "\nObservations include the prompt, instructions and proprioception. "
            "Add --rgb for images."
        )
        for track, budget in spec.budgets.items():
            count = f"up to {budget}" if args.task == BALANCE else str(budget)
            print(f"\n{track}   /   {count} actions\n{spec.instructions[track]}")
            baselines = BASELINES[args.task, track]
            if baselines:
                print(f"Built-in policies   {', '.join(baselines)}")
            elif track == "servo":
                print("Use --robot so101 --camera-only with a model or custom policy.")
        if args.task == TASK:
            print(
                "\nUse --occlusion none (default), partial or hard. "
                "Probe uses move feedback without looking at the board."
            )
        elif args.task == MARBLE:
            print(
                "\nUse --maze classic (default) or --maze precision for more side turns "
                "where the marble can overshoot the opening."
                "\nUse --maze runoff for through-holes after the turns. Try --ball shell to vary rolling inertia."
                "\nUse --maze turnstile with servo for identical boards with opposite hidden gate stops."
                "\nUse --maze escapement for two extra grooves on the approach to the gate."
                "\nUse --ball paired to keep the route fixed and change only rolling inertia."
                "\nUse --occlusion none (default), simple (2 cells), partial (4 cells), "
                "medium (9 cells) or hard (hidden gates). Covers obscure RGB only. "
                "Marble position and velocity remain available unless --camera-only is set."
                "\nUse --camera-only for up to three consecutive overhead frames and robot sensors."
                "\nAdd --lighting panel for softer shadows at a higher rendering cost."
            )
        elif args.task == BALANCE:
            print(
                "\nUse --level 1 (default), 2, 3, 4 or 5 for 3, 4, 5, 6 or 6 probes and one placement. "
                "Level 5 swaps the top two masses with a gap of only 3–10 g. "
                "The predict baseline uses public needle readings. "
                "The oracle can read the hidden rig and cube masses."
                "\nAdd --palm-profile segmented-v1 to fit the Panda contact surface to the visible palm."
                "\nUse --camera-only to enable RGB and withhold numeric needle readings."
                "\nAdd --camera scale to hide arm telemetry. Use --renderer cycles for a "
                "matched view or cycles-lens to include the hand in perspective."
            )
        elif args.task == FOUR_MARBLES:
            print(
                "\nUse --maze stagger with servo for shallow interior pockets and a continuous deck."
                "\nUse --maze shallow for wide pockets with two different release thresholds."
                "\nUse --maze deflect for two outward-facing channels around the deep pockets."
                " Add --refine-impacts to shorten the timestep near collisions."
                "\nUse --camera perspective on servo for a fixed oblique view, optionally with --renderer cycles."
                "\nUse --policy precision to control both arms from the public observations. Use --interface servo --camera-only for two SO-101 arms with direct joint commands and no ball measurements. "
                "The run reports the final and best number of simultaneously seated marbles."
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
        if args.model or args.models:
            if args.policy not in (None, "agent"):
                raise ValueError("Use --model or --models only with the agent policy")
            args.policy = "agent"
        elif not args.policy:
            raise ValueError("Select a --policy or --model")
        if args.models and args.robots:
            raise ValueError("Compare models or robots in a single run, one variable at a time")
        folder = args.out or Path("runs") / datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
        print(f"Run directory   {folder}", file=sys.stderr)
        options = {
            "policy": args.policy,
            "palm_profile": args.palm_profile,
            "model": args.model,
            "images": args.images,
            "save_frames": args.save_frames,
            "max_calls": args.max_calls,
            "base_url": args.base_url,
            "task": args.task,
            "maze": args.maze,
            "level": args.level,
            "camera_only": args.camera_only,
            "lighting": args.lighting,
            "camera": args.camera,
            "renderer": args.renderer if args.renderer != "mujoco" else None,
            "support": args.support,
            "start_at_gate": args.start_at_gate,
            "share_reset": args.share_reset,
            "wrist_sensors": args.wrist_sensors,
            "tray_estimate": args.tray_estimate,
            "servo_monitor": args.servo_monitor,
            "union_deck": args.union_deck,
            "refine_impacts": args.refine_impacts,
            "ball": args.ball,
            "occlusion": args.occlusion,
            "split": args.split,
            "seeds": tuple(args.seeds) if args.seeds else None,
            "track": args.track,
            "prompt": prompt,
            "rgb": args.rgb,
            "live": args.live,
            "timeout": args.timeout,
            "name": args.name,
            "progress": not args.json,
        }
        if args.robots:
            return _compare(args, folder, options)
        robot, arm = select_robot(
            args.robot,
            task=args.task,
            urdf=args.urdf,
            base_link=args.base_link,
            ee_link=args.ee_link,
            home=args.home,
            pairing=args.pairing,
            passive_pitch=args.passive_pitch,
        )
        if arm and not args.json:
            if "native" in arm:
                print(
                    f"Manufacturer URDF   {arm['native']}   {arm['asset_sha256'][:12]}",
                    file=sys.stderr,
                )
            else:
                print("Custom URDF chain with benchmark visuals and dynamics", file=sys.stderr)
        if args.models:
            return _compare_models(args.models, folder, dict(options, robot=robot, arm=arm))
        result = run(out=folder, robot=robot, arm=arm, **options)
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
