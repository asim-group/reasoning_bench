"""Resolve robot inputs once. Replay uses only the validated serial chain in run.json."""

import hashlib
import json
import math
from copy import deepcopy

from linked_mazes.presets import PRESETS
from linked_mazes.urdf import parse_urdf, validate_arm

ROBOTS = ("carriage", *sorted(PRESETS), "urdf")
ROBOT_FIELDS = {"robot", "arm", "robot_sha256"}
CONDITION_FIELDS = ROBOT_FIELDS | {"occlusion"}
OCCLUSIONS = ("none", "partial", "hard")


def select_robot(robot=None, *, urdf=None, base_link=None, ee_link=None, home=None):
    """Translate CLI flags into the robot name and optional custom arm for run()."""
    if robot is None:
        robot = "urdf" if urdf is not None else "carriage"
    if robot not in ROBOTS:
        raise ValueError(f"Unknown robot {robot!r}")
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
    return robot, parse_urdf(urdf, base_link=base_link, ee_link=ee_link, home=home)


def canonical(value):
    """Compare JSON types exactly, including booleans, integers and floats."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def robot_config(robot="carriage", arm=None):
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
    record = {"robot": robot, "arm": arm}
    record["robot_sha256"] = hashlib.sha256(canonical(record).encode()).hexdigest()
    return record


def episode_identity(manifest):
    """Keep the tested robot and visual condition attached to each episode."""
    if "robot" not in manifest:
        manifest = {**robot_config(), "occlusion": "none"}  # Original carriage-only runs.
    return {key: manifest[key] for key in ("robot", "robot_sha256", "occlusion")}


def validate_robot(manifest):
    """Reject partial records, altered presets and noncanonical custom chains."""
    fields = CONDITION_FIELDS.intersection(manifest)
    if manifest["version"] == "0.1.0" and not fields:
        return
    if fields != CONDITION_FIELDS or manifest["version"] == "0.1.0":
        raise ValueError("Missing or incompatible robot configuration")
    saved = {k: manifest[k] for k in ROBOT_FIELDS}
    expected = robot_config(saved["robot"], saved["arm"])
    if canonical(saved) != canonical(expected):
        raise ValueError("Changed or noncanonical robot configuration")
