"""Extract a serial kinematic chain. Meshes, materials and plugins are never loaded."""

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

_ARM_KEYS = {"base_link", "ee_link", "home", "joints"}
_JOINT_KEYS = {"name", "type", "xyz", "rpy", "axis", "lower", "upper"}
_TYPES = ("fixed", "revolute", "continuous", "prismatic")
_MAX_BYTES = 16 * 1024 * 1024
_MAX_JOINTS = 128


def _name(value, label):
    # Names can appear in generated MJCF. Exclude markup and unresolved macros.
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_./:+-]{1,255}", value):
        raise ValueError(f"Missing or invalid {label} name")
    return value


def _number(value, label):
    # Check before converting to float so a very large JSON integer cannot overflow.
    if type(value) not in (int, float) or not abs(value) <= 10_000:
        raise ValueError(f"{label} must be a finite number between -10000 and 10000")
    return float(value)


def validate_arm(spec: dict) -> dict:
    """Validate an inline arm manifest before using it to construct a simulation."""
    if (
        type(spec) is not dict
        or set(spec) - {"pairing", "passive_pitch", "native", "asset_sha256"} != _ARM_KEYS
    ):
        raise ValueError("Unexpected or missing arm fields")
    if ("native" in spec) != ("asset_sha256" in spec):
        raise ValueError("Incomplete native arm record")
    if "pairing" in spec and spec["pairing"] != "identical":
        raise ValueError("Only identical pairs need a pairing override")
    if "passive_pitch" in spec and spec["passive_pitch"] is not True:
        raise ValueError("Only passive wrist hinges need a passive_pitch override")
    base = _name(spec["base_link"], "base_link")
    if _name(spec["ee_link"], "ee_link") == base:
        raise ValueError("base_link and ee_link must differ")
    joints = spec["joints"]
    if type(joints) is not list or not 1 <= len(joints) <= _MAX_JOINTS:
        raise ValueError(f"Arm must contain 1 to {_MAX_JOINTS} joints including fixed joints")
    names = set()
    bounds = []
    for joint in joints:
        if type(joint) is not dict or set(joint) != _JOINT_KEYS:
            raise ValueError("Unexpected or missing arm joint fields")
        name = _name(joint["name"], "joint")
        if name in names:
            raise ValueError(f"Duplicate joint name {name}")
        names.add(name)
        kind = joint["type"]
        if kind not in _TYPES:
            raise ValueError(f"Unsupported joint type on {name}")
        for field in ("xyz", "rpy", "axis"):
            vector = joint[field]
            if type(vector) is not list or len(vector) != 3:
                raise ValueError(f"{name} {field} must have three components")
            for value in vector:
                _number(value, f"{name} {field}")
        if not math.isclose(math.hypot(*joint["axis"]), 1.0, abs_tol=1e-8):
            raise ValueError(f"{name} axis must be a unit vector")
        lo = _number(joint["lower"], f"{name} lower")
        hi = _number(joint["upper"], f"{name} upper")
        if kind == "fixed":
            if lo != 0 or hi != 0:
                raise ValueError(f"{name} fixed joint bounds must be zero")
            continue
        if kind == "continuous" and (lo, hi) != (-math.tau, math.tau):
            raise ValueError(f"{name} continuous joint requires bounds of ±2π")
        if lo >= hi:
            raise ValueError(f"{name} lower limit must be below its upper limit")
        bounds.append((name, lo, hi))
    if not bounds:
        raise ValueError("The selected chain contains no movable joints")
    home = spec["home"]
    if type(home) is not list or len(home) != len(bounds):
        raise ValueError(f"Expected {len(bounds)} home positions, one per movable joint")
    for value, (name, lo, hi) in zip(home, bounds, strict=True):
        if not lo <= _number(value, f"{name} home") <= hi:
            raise ValueError(f"Home position for {name} is outside [{lo}, {hi}]")
    if "native" in spec:
        from .native import validate_native

        validate_native(spec)
    return spec


class _RobotTree(ET.TreeBuilder):
    def doctype(self, name, pubid, system):
        raise ValueError("URDF document type declarations are unsupported")


def _read(path):
    try:
        with Path(path).open("rb") as stream:
            data = stream.read(_MAX_BYTES + 1)
        if len(data) > _MAX_BYTES:
            raise ValueError("URDF exceeds 16 MiB")
        root = ET.fromstring(data, parser=ET.XMLParser(target=_RobotTree()))
    except (OSError, ET.ParseError, TypeError, LookupError) as exc:
        raise ValueError(f"Cannot read URDF: {exc}") from exc
    if root.tag != "robot":
        raise ValueError("Expected a URDF <robot> root")
    return root


def _child(joint, tag):
    matches = joint.findall(tag)
    if len(matches) > 1:
        raise ValueError(f"Duplicate {tag} on joint {joint.get('name')}")
    return matches[0] if matches else None


def _tree(robot, base_link):
    children = {}
    for link in robot.findall("link"):
        name = _name(link.get("name"), "link")
        if name in children:
            raise ValueError(f"Duplicate link name {name}")
        children[name] = []
    incoming = {}
    names = set()
    for joint in robot.findall("joint"):
        name = _name(joint.get("name"), "joint")
        if name in names:
            raise ValueError(f"Duplicate joint name {name}")
        names.add(name)
        src, dst = _child(joint, "parent"), _child(joint, "child")
        if src is None or dst is None:
            raise ValueError(f"Joint {name} requires a parent and a child link")
        parent, child = src.get("link"), dst.get("link")
        if parent not in children or child not in children:
            raise ValueError(f"Joint {name} references an unknown link")
        if child in incoming:
            raise ValueError(f"Multiple parents for link {child}")
        incoming[child] = (parent, joint)
        children[parent].append(child)

    roots = children.keys() - incoming.keys()
    if len(roots) != 1:
        raise ValueError("URDF must be a connected tree with one root link")
    root = roots.pop()
    # A cycle with one incoming edge per link can only be disconnected from the root.
    reachable = [root]
    for link in reachable:
        reachable.extend(children[link])
    if len(reachable) != len(children):
        raise ValueError("URDF contains a disconnected cycle")
    base = root if base_link is None else _name(base_link, "base_link")
    if base not in children:
        raise ValueError(f"Unknown base_link {base}")
    return base, children, incoming


def describe_tree(path, base_link=None):
    """List links and joints, including branches that need not be actuated."""
    base, children, incoming = _tree(_read(path), base_link)
    lines = [f"Base  {base}"]
    stack = [(child, 1) for child in reversed(children[base])]
    while stack:
        child, depth = stack.pop()
        _, joint = incoming[child]
        kind = joint.get("type")
        kind = kind if kind in _TYPES else "unsupported"
        if joint.find("mimic") is not None:
            kind += ", mimic"
        lines.append(f"{'  ' * depth}{joint.get('name')} ({kind}) → {child}")
        stack.extend((link, depth + 1) for link in reversed(children[child]))
    return "\n".join(lines)


def _chain(robot, base_link, ee_link):
    base, children, incoming = _tree(robot, base_link)
    if ee_link is None:
        tip = base
        while children[tip]:
            if len(children[tip]) > 1:
                raise ValueError(
                    f"Branched chain at {tip}. Select ee_link with --ee-link NAME "
                    "or use inspect-urdf PATH to list links"
                )
            tip = children[tip][0]
    else:
        tip = _name(ee_link, "ee_link")
        if tip not in children:
            raise ValueError(f"Unknown ee_link {tip}")
    path = []
    link = tip
    while link != base:
        if link not in incoming:
            raise ValueError(f"ee_link {tip} is outside the subtree of base_link {base}")
        link, joint = incoming[link]
        path.append(joint)
    return base, tip, reversed(path)


def _vector(text, label):
    if text is None or len(text.split()) != 3:
        raise ValueError(f"{label} requires three numbers")
    return [_number(float(value), label) for value in text.split()]


def _joint(node):
    name, kind = node.get("name"), node.get("type")
    if kind not in _TYPES or node.find("mimic") is not None:
        raise ValueError(f"Unsupported or mimic joint {name} on selected chain")
    origin = _child(node, "origin")
    attrs = origin.attrib if origin is not None else {}
    if attrs.keys() - {"xyz", "rpy"}:
        raise ValueError(f"Joint {name} origin supports only xyz and rpy")
    axis_node = _child(node, "axis")
    axis = [1.0, 0.0, 0.0]
    if kind != "fixed" and axis_node is not None:
        raw = _vector(axis_node.get("xyz"), f"{name} axis")
        norm = math.hypot(*raw)
        if norm < 1e-12:
            raise ValueError(f"Joint {name} has a zero axis")
        axis = [component / norm for component in raw]
    limits = _child(node, "limit")
    if kind == "fixed":
        lo = hi = 0.0
    elif kind == "continuous":
        lo, hi = -math.tau, math.tau
    else:
        if limits is None or not {"lower", "upper"} <= limits.attrib.keys():
            raise ValueError(f"Joint {name} requires lower and upper limits")
        lo = _number(float(limits.get("lower")), f"{name} lower")
        hi = _number(float(limits.get("upper")), f"{name} upper")
    return {
        "name": name,
        "type": kind,
        "xyz": _vector(attrs.get("xyz", "0 0 0"), f"{name} xyz"),
        "rpy": _vector(attrs.get("rpy", "0 0 0"), f"{name} rpy"),
        "axis": axis,
        "lower": lo,
        "upper": hi,
    }


def parse_urdf(path, base_link=None, ee_link=None, home=None) -> dict:
    """Read an expanded URDF. Home positions use metres or radians, omitting fixed joints.

    Without an explicit home, use zero where it leaves at least 5% of the range
    on each side. Otherwise start at the middle of the allowed interval.
    """
    base, tip, path_nodes = _chain(_read(path), base_link, ee_link)
    joints = [_joint(node) for node in path_nodes]
    if home is None:
        home = []
        for joint in joints:
            if joint["type"] != "fixed":
                lo, hi = joint["lower"], joint["upper"]
                margin = (hi - lo) * 0.05
                home.append(0.0 if lo + margin <= 0 <= hi - margin else (lo + hi) / 2)
    elif type(home) is list:
        home = [_number(value, "home") for value in home]
    return validate_arm({"base_link": base, "ee_link": tip, "home": home, "joints": joints})
