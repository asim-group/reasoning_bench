"""Resolve the robot, visibility and baseline access for each evaluation."""

import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

from reasoning_bench.presets import PANDA, PRESETS
from reasoning_bench.urdf import parse_urdf, validate_arm

from . import native
from .protocol import BALANCE, FOUR_MARBLES, MARBLE, TASK, TRAY_TASKS

ROBOTS = ("carriage", *sorted(PRESETS), "urdf")
_DEFAULT_ROBOTS = {TASK: "wx250s", MARBLE: "so101", BALANCE: "panda", FOUR_MARBLES: "so101"}
ROBOT_FIELDS = {"robot", "arm", "robot_sha256"}
CONDITION_FIELDS = ROBOT_FIELDS | {
    "palm_profile",
    "occlusion",
    "sensors",
    "maze",
    "level",
    "camera_only",
    "lighting",
    "camera",
    "renderer",
    "start_at_gate",
    "share_reset",
    "support",
    "wrist_sensors",
    "tray_estimate",
    "servo_monitor",
    "union_deck",
    "refine_impacts",
    "ball",
}
OCCLUSIONS = ("none", "simple", "partial", "medium", "hard")
TASK_OCCLUSIONS = {
    TASK: ("none", "partial", "hard"),
    MARBLE: OCCLUSIONS,
    BALANCE: ("none",),
    FOUR_MARBLES: ("none",),
}
BASELINES = {
    (TASK, "discrete"): ("oracle", "greedy", "rgb-planner", "probe"),
    (TASK, "continuous"): ("oracle", "rgb-planner"),
    (MARBLE, "continuous"): ("oracle",),
    (MARBLE, "servo"): (),
    (BALANCE, "discrete"): ("oracle", "predict"),
    (FOUR_MARBLES, "continuous"): ("precision",),
    (FOUR_MARBLES, "servo"): (),
}
BUILTINS = tuple(dict.fromkeys(name for names in BASELINES.values() for name in names))


def access(
    task,
    track,
    builtin,
    *,
    rgb,
    occlusion,
    camera_only=False,
    lighting=None,
    camera=None,
    renderer=None,
    support=None,
    wrist_sensors=False,
    union_deck=False,
    refine_impacts=False,
    maze="classic",
    start_at_gate=False,
    share_reset=False,
    ball=None,
):
    """Canonical settings shared by the runner and the saved-run validator."""
    allowed = BASELINES[task, track]
    if type(refine_impacts) is not bool or (refine_impacts and maze != "deflect"):
        raise ValueError("--refine-impacts requires Four Marbles servo with --maze deflect")
    if maze in ("stagger", "shallow", "deflect") and (task != FOUR_MARBLES or track != "servo"):
        raise ValueError(f"--maze {maze} requires Four Marbles servo with --camera-only")
    if maze in ("turnstile", "escapement") and (task != MARBLE or track != "servo"):
        raise ValueError(f"--maze {maze} requires Marble Maze servo with --camera-only")
    if track == "servo" and (builtin is not None or not camera_only):
        raise ValueError("Marble servo requires --camera-only and a model or custom policy")
    if builtin is not None and builtin not in allowed:
        raise ValueError(f"For {task} ({track}) choose {', '.join(allowed)} or a custom policy")
    if occlusion not in TASK_OCCLUSIONS[task]:
        raise ValueError(f"For {task} choose --occlusion from {', '.join(TASK_OCCLUSIONS[task])}")
    if task == FOUR_MARBLES and ball is not None and (track != "servo" or ball != "paired"):
        raise ValueError("Four Marbles supports --ball paired only on the servo track")
    if task == FOUR_MARBLES and track == "servo":
        if (
            camera_only is not True
            or camera not in (None, "skylight", "diffuse", "perspective")
            or any(v is not None for v in (support, lighting))
            or any(type(v) is not bool for v in (union_deck, wrist_sensors, share_reset))
            or start_at_gate
            or maze not in ("classic", "stagger", "shallow", "deflect")
        ):
            raise ValueError("Four Marbles servo requires the uncovered SO-101 fixture")
        if renderer is not None and (renderer != "cycles" or camera != "perspective"):
            raise ValueError("Four Marbles Cycles requires --camera perspective")
        if share_reset and (renderer != "cycles" or ball != "paired"):
            raise ValueError("--share-reset requires --renderer cycles --ball paired")
        # Twins must begin with identical pixels. Independent Cycles renders
        # can differ by one level even for the same visible pose and seed.
        share_reset = renderer == "cycles" and ball == "paired"
        return {
            "occlusion": "none",
            "privileged": False,
            "camera_only": True,
            "rgb": True,
            **({"maze": maze} if maze != "classic" else {}),
            **({"renderer": renderer} if renderer else {}),
            **({"share_reset": True} if share_reset else {}),
            **({"camera": camera} if camera else {}),
            **({"ball": ball} if ball else {}),
            **({"wrist_sensors": True} if wrist_sensors else {}),
            **({"union_deck": True} if union_deck or maze != "classic" else {}),
            **({"refine_impacts": True} if refine_impacts else {}),
        }
    if type(camera_only) is not bool or (camera_only and task not in (BALANCE, MARBLE)):
        raise ValueError("--camera-only requires Balance, Marble Maze or Four Marbles servo")
    if camera_only and task == MARBLE and builtin:
        raise ValueError("The Marble Maze oracle requires numeric ball motion. Omit --camera-only.")
    if camera_only and builtin == "predict":
        raise ValueError("The predict policy requires numeric needle readings. Omit --camera-only.")
    settings = {
        "occlusion": occlusion,
        "privileged": builtin in ("oracle", "greedy"),
        "rgb": bool(
            rgb
            or camera_only
            or builtin == "rgb-planner"
            or (occlusion != "none" and builtin is None)
        ),
    }
    if task == BALANCE or (task == MARBLE and camera_only):
        settings["camera_only"] = camera_only
    if lighting is not None:
        if lighting != "panel" or task != MARBLE or not camera_only:
            raise ValueError("--lighting panel requires --task marble-maze --camera-only")
        settings["lighting"] = lighting
    if task == BALANCE and camera is not None:
        if camera != "scale" or not camera_only or builtin:
            raise ValueError(
                "--camera scale requires Balance --camera-only and a model or custom policy"
            )
        settings["camera"] = camera
    elif camera is not None:
        if (
            camera not in ("perspective", "inspection", "skylight")
            or task != MARBLE
            or track != "servo"
            or not camera_only
        ):
            raise ValueError(f"--camera {camera} requires Marble Maze servo with --camera-only")
        if camera in ("inspection", "skylight") and (
            maze != "escapement" or occlusion != "none" or lighting or renderer
        ):
            raise ValueError(
                f"--camera {camera} requires uncovered Escapement with default rendering and lighting"
            )
        settings["camera"] = camera
    if (
        support not in (None, "contact")
        or type(wrist_sensors) is not bool
        or ((support or wrist_sensors) and (task != MARBLE or track != "servo"))
    ):
        raise ValueError("--support contact and --wrist-sensors require Marble Maze servo")
    if task == BALANCE and renderer is not None:
        if renderer not in ("cycles", "cycles-lens") or not camera_only or builtin:
            raise ValueError("Balance Cycles requires --camera-only and a model or custom policy")
        settings["renderer"] = renderer
    elif renderer is not None:
        if (
            renderer != "cycles"
            or maze != "runoff"
            or camera != "perspective"
            or lighting is not None
            or occlusion != "none"
        ):
            raise ValueError(
                "--renderer cycles requires uncovered --maze runoff --camera perspective "
                "with default lighting and Marble Maze servo"
            )
        settings["renderer"] = renderer
    if support:
        settings["support"] = support
    if type(union_deck) is not bool or (
        union_deck
        and (
            task != MARBLE or track != "servo" or maze not in ("runoff", "turnstile", "escapement")
        )
    ):
        raise ValueError(
            "--union-deck requires a Marble Maze servo run on Runoff, Turnstile or Escapement"
        )
    if union_deck:
        settings["union_deck"] = True
    if type(start_at_gate) is not bool or (
        start_at_gate and (maze != "escapement" or not camera or support or occlusion != "none")
    ):
        raise ValueError(
            "--start-at-gate requires uncovered --maze escapement with --camera perspective, inspection or skylight on the standard stand"
        )
    if start_at_gate:
        settings["start_at_gate"] = True
    if task == BALANCE:
        if type(share_reset) is not bool or (
            share_reset and renderer not in ("cycles", "cycles-lens")
        ):
            raise ValueError("Balance --share-reset requires --renderer cycles or cycles-lens")
    elif type(share_reset) is not bool or (
        share_reset and (renderer != "cycles" or ball != "paired")
    ):
        raise ValueError("--share-reset requires --renderer cycles --ball paired")
    if share_reset:
        settings["share_reset"] = True
    if wrist_sensors:
        settings["wrist_sensors"] = True
    return settings


def default_robot(task):
    """Choose an embodiment for a new evaluation. Replays use the recorded robot."""
    return _DEFAULT_ROBOTS[task]


def _check_balance_arm(arm):
    from balance.arm import validate_balance_arm

    validate_balance_arm(arm)


def select_robot(
    robot=None,
    *,
    task=TASK,
    urdf=None,
    base_link=None,
    ee_link=None,
    home=None,
    pairing=None,
    passive_pitch=False,
):
    """Translate CLI flags into the robot name and optional custom arm for run()."""
    if robot is None:
        robot = "urdf" if urdf is not None else default_robot(task)
    if task == BALANCE and robot in PRESETS:
        _check_balance_arm(PRESETS[robot])
    if robot in native.MODELS:
        if urdf is not None or base_link is not None or ee_link is not None:
            raise ValueError("Choose either a bundled robot name or your own URDF path and links")
        # Five arm joints cannot reach both rigid handle tilts. The named tray
        # setup includes the same free handle pivots as the recorded demos.
        if robot == "so101" and task in TRAY_TASKS:
            passive_pitch = True
        urdf = native.path_for(robot)
        robot = "urdf"
    if robot not in ROBOTS:
        raise ValueError(f"Unknown robot {robot!r}")
    if pairing is not None and (
        robot != "urdf" or task not in TRAY_TASKS or pairing not in ("identical", "mirrored")
    ):
        raise ValueError("--pairing requires a URDF on Marble Maze or Four Marbles")
    if passive_pitch and (robot != "urdf" or task not in TRAY_TASKS):
        raise ValueError("--passive-pitch requires a URDF on Marble Maze or Four Marbles")
    if robot != "urdf":
        if any(value is not None for value in (urdf, base_link, ee_link, home)):
            raise ValueError("--urdf, --base-link, --ee-link and --home require a custom URDF")
        return robot, None
    if urdf is None:
        raise ValueError("--robot urdf requires --urdf PATH")
    if any(link is not None and not link.strip() for link in (base_link, ee_link)):
        raise ValueError("Provide nonempty link names")
    if home is not None:
        try:
            home = [float(value) for value in home.split(",")]
        except ValueError as exc:
            raise ValueError("Use comma-separated joint values, e.g. --home=-0.1,0.2") from exc
        if not all(map(math.isfinite, home)):
            raise ValueError("All --home values must be finite")
    model = native.identify(urdf)
    # The full Franka description branches at every self-collision frame and
    # at the fingers. Recognize copies by content, never by file or link name.
    with Path(urdf).open("rb") as stream:
        if stream.read(PANDA.stat().st_size + 1) == PANDA.read_bytes():
            ee_link = ee_link or PRESETS["panda"]["ee_link"]
            if home is None and base_link in (None, "panda_link0") and ee_link == "panda_hand":
                home = PRESETS["panda"]["home"].copy()
    if model is not None:
        if task == BALANCE:
            raise ValueError(
                "The bundled maze grippers cannot operate the balance. Use --robot panda."
            )
        tip, angles = native.MODELS[model]
        ee_link = ee_link or tip
        if ee_link != tip:
            raise ValueError(f"The native {model} gripper requires --ee-link {tip}")
        if home is None:
            home = list(angles)
        if task in TRAY_TASKS:
            if pairing == "mirrored":
                raise ValueError("For original manufacturer arms use --pairing identical")
            pairing = "identical"
    arm = parse_urdf(urdf, base_link=base_link, ee_link=ee_link, home=home)
    if task == BALANCE:
        _check_balance_arm(arm)
    if model is not None:
        arm.update(native=model, asset_sha256=native.digest(model))
        validate_arm(arm)
    # Keep the original, mirrored representation byte-for-byte replayable.
    if pairing == "identical":
        arm["pairing"] = pairing
    if passive_pitch:
        arm["passive_pitch"] = True
    return robot, arm


def canonical(value):
    """Compare JSON types exactly, including booleans, integers and floats."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def robot_config(robot="carriage", arm=None, *, task=None):
    """Build the complete, path-free robot record for a run."""
    if robot not in ROBOTS:
        raise ValueError(f"Unknown robot {robot!r}")
    if robot == "carriage":
        if arm is not None:
            raise ValueError("The carriage has no robot arm")
    elif robot == "urdf":
        if not isinstance(arm, dict):
            raise ValueError("A custom robot requires a normalized arm")
        arm = validate_arm(deepcopy(arm))
        if "native" in arm and task in TRAY_TASKS and "pairing" not in arm:
            raise ValueError("Invalid task or pairing for manufacturer arm")
        if {"pairing", "passive_pitch"}.intersection(arm) and task not in (None, *TRAY_TASKS):
            raise ValueError(
                "Only Marble Maze and Four Marbles support paired arms or passive pitch"
            )
        # Match the numeric representation produced by parse_urdf for Python callers too.
        arm["home"] = list(map(float, arm["home"]))
        for joint in arm["joints"]:
            for key in ("xyz", "rpy", "axis"):
                joint[key] = list(map(float, joint[key]))
            for key in ("lower", "upper"):
                joint[key] = float(joint[key])
    else:
        if arm is not None and canonical(arm) != canonical(PRESETS[robot]):
            raise ValueError(f"Arm differs from the {robot} preset")
        arm = validate_arm(deepcopy(PRESETS[robot]))
    if task == BALANCE and arm:
        _check_balance_arm(arm)
    record = {"robot": robot, "arm": arm}
    record["robot_sha256"] = hashlib.sha256(canonical(record).encode()).hexdigest()
    return record


def episode_identity(manifest):
    """Keep robot and layout information, including fields from older recordings."""
    if "robot" not in manifest:
        manifest = {**robot_config(), "occlusion": "none"}  # Original carriage-only runs.
    keys = (
        "robot",
        "robot_sha256",
        "occlusion",
        "sensors",
        "maze",
        "level",
        "camera_only",
        "lighting",
        "camera",
        "renderer",
        "start_at_gate",
        "share_reset",
        "support",
        "wrist_sensors",
        "tray_estimate",
        "servo_monitor",
        "union_deck",
        "refine_impacts",
        "palm_profile",
        "ball",
    )
    return {key: manifest[key] for key in keys if key in manifest}


def validate_robot(manifest):
    """Reject partial records, altered presets and noncanonical custom chains."""
    fields = CONDITION_FIELDS.intersection(manifest)
    if manifest["version"] == "0.1.0" and not fields:
        return
    required = ROBOT_FIELDS | {"occlusion"}
    # The v0.3–v0.5 formats recorded an unused sensor setting on both mazes.
    if manifest["version"] in ("0.3.0", "0.4.0", "0.5.0"):
        required.add("sensors")
        if manifest.get("sensors") != "none":
            raise ValueError("Invalid legacy sensor setting")
    # Older Marble Maze logs omit this field and use the original layouts.
    if manifest["task"] == MARBLE and "maze" in manifest:
        required.add("maze")
        if manifest["maze"] == "runoff":
            required.add("ball")
            if manifest.get("ball") not in ("solid", "shell", "paired"):
                raise ValueError("Invalid runoff ball")
        # Older and state-assisted recordings omit this field.
        if manifest.get("camera_only") is True:
            required.add("camera_only")
            if manifest.get("lighting") == "panel":
                required.add("lighting")
            if manifest.get("track") == "servo" and manifest.get("camera") in (
                "perspective",
                "inspection",
                "skylight",
            ):
                required.add("camera")
                if manifest.get("renderer") == "cycles":
                    required.add("renderer")
                    if manifest.get("share_reset") is True:
                        required.add("share_reset")
                if manifest.get("start_at_gate") is True:
                    required.add("start_at_gate")
            if manifest.get("track") == "servo":
                if manifest.get("support") == "contact":
                    required.add("support")
                if manifest.get("wrist_sensors") is True:
                    required.add("wrist_sensors")
                    if manifest.get("tray_estimate") is True and not manifest.get("builtin"):
                        required.add("tray_estimate")
                if manifest.get("union_deck") is True:
                    required.add("union_deck")
    if manifest["task"] == FOUR_MARBLES and manifest["track"] == "servo":
        required.add("camera_only")
        if manifest.get("maze") in ("stagger", "shallow", "deflect"):
            required.update(("maze", "union_deck"))
        if manifest.get("maze") == "deflect" and manifest.get("refine_impacts") is True:
            required.add("refine_impacts")
        if manifest.get("ball") == "paired":
            required.add("ball")
        if manifest.get("camera") in ("skylight", "diffuse", "perspective"):
            required.add("camera")
            if manifest.get("renderer") == "cycles":
                required.add("renderer")
                if manifest.get("share_reset") is True:
                    required.add("share_reset")
        if manifest.get("wrist_sensors") is True:
            required.add("wrist_sensors")
            if manifest.get("tray_estimate") is True and not manifest.get("builtin"):
                required.add("tray_estimate")
        if manifest.get("union_deck") is True:
            required.add("union_deck")
    if manifest["task"] == BALANCE:
        required.update(("level", "camera_only"))
        if "palm_profile" in manifest:
            from lab.palm import PROFILE

            if manifest["palm_profile"] != PROFILE or manifest["robot"] != "panda":
                raise ValueError("Invalid Balance palm profile")
            required.add("palm_profile")
        if manifest.get("camera") == "scale":
            required.add("camera")
        if manifest.get("renderer") in ("cycles", "cycles-lens"):
            required.add("renderer")
            if manifest.get("share_reset") is True:
                required.add("share_reset")
    if (
        manifest["task"] in TRAY_TASKS
        and manifest.get("track") == "servo"
        and manifest.get("wrist_sensors") is True
        and not manifest.get("builtin")
        and manifest.get("servo_monitor") is True
    ):
        required.add("servo_monitor")
    if fields != required or manifest["version"] == "0.1.0":
        raise ValueError("Missing or incompatible robot configuration")
    saved = {k: manifest[k] for k in ROBOT_FIELDS}
    if saved["robot"] not in ROBOTS:
        raise ValueError("Unknown or retired robot. Replay this run with its original revision.")
    expected = robot_config(saved["robot"], saved["arm"], task=manifest["task"])
    if manifest["task"] in TRAY_TASKS and manifest.get("track") == "servo":
        from marble_maze.servo import validate_fixture

        validate_fixture(expected["arm"])
    if canonical(saved) != canonical(expected):
        raise ValueError("Changed or noncanonical robot configuration")
