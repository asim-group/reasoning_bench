"""Captive-workpiece tasks. The hand can move each mechanism only by contact."""

from math import cos, degrees, radians, sin
from random import Random
from xml.etree import ElementTree as ET

from .core import Design

TASKS = {
    "crossbolt": ("Crossbolt", "Mechanical interlocks and reversible sequences"),
    "abacus": ("Abacus", "Unilateral contact, grouping and spatial arithmetic"),
    "index-wheel": ("Index Wheel", "Rotary indexing and tangential contact"),
    "rocker-bank": ("Rocker Bank", "Lever inversion and relative orientation"),
    "spring-latch": ("Spring Latch", "Compression, shear and mechanical capture"),
}


def _mm(values):
    return " ".join(f"{n / 1000:.8g}" for n in values)


def _part(body, color, pos, half, *, mass=None, visual=False, shape="box", **attrs):
    # Fixed hardware uses contact bit 1, moving hardware bit 2. Paint and fastener
    # details have no inertia or collision envelope.
    dynamic = mass is not None
    ET.SubElement(
        body,
        "geom",
        type=shape,
        pos=_mm(pos),
        size=_mm(half),
        material=color,
        mass=str((mass or 0) / 1000),
        contype="0" if visual else ("2" if dynamic else "1"),
        conaffinity="0" if visual else ("3" if dynamic else "2"),
        **attrs,
    )


def _dot(body, color, x, y, z, radius):
    _part(body, color, (x, y, z), (radius, 0.3), shape="cylinder", visual=True)


def _shoe(body, x, y, z, dx, dy, thickness):
    # The joint carries the bearing reaction and models its friction. The
    # thin internal liner closes the machining clearance visually without
    # introducing redundant constraint forces along a captive axis.
    _part(body, "rubber", (x, y, z - thickness / 2), (dx, dy, thickness / 2), visual=True)


def _base(dx, dy):
    # Dimensions to the edge of the anodised plate, in mm. Top surface z=12.
    root = ET.Element("body", name="fixture")
    _part(root, "rubber", (0, 0, 1.5), (dx - 2, dy - 2, 1.5))
    _part(root, "slate", (0, 0, 7), (dx, dy, 4))
    _part(root, "steel", (0, 0, 11.5), (dx - 1, dy - 1, 0.5))
    for x in (-dx + 9, dx - 9):
        for y in (-dy + 9, dy - 9):
            _dot(root, "slate", x, y, 12.2, 4.1)
            _dot(root, "steel", x, y, 12.5, 3.1)
            _part(root, "rubber", (x, y, 12.8), (2, 0.5, 0.1), visual=True)
    return root


def _carriage(root, name, pos, axis, low, high, **attrs):
    body = ET.SubElement(root, "body", name=name, pos=_mm(pos))
    attrs.setdefault("frictionloss", ".55")
    attrs.setdefault("damping", "1.5")
    ET.SubElement(
        body, "joint", type="slide", name=name, axis=axis, range=_mm((low, high)), **attrs
    )
    return body


def _xml(root):
    return ET.tostring(root, encoding="unicode")


def _stroke(start, *points):
    """Lower two closed fingers, trace a short path, then lift clear."""
    x, y, z = start
    return [
        (x, y, 156, 0, 1250),
        (x, y, z, 0, 740),
        *((a, b, c, 0, ms) for a, b, c, ms in points),
        (*points[-1][:2], 156, 0, 760),
    ]


def _x(data, body):
    return float(data.body(body).xpos[0] * 1000)


def _mm_reading(data, name):
    return round(float(data.joint(name).qpos[0]) * 1000, 2)


def _crossbolt(rng, level):
    root = _base(162, 124)
    direction = rng.choice((-1, 1))
    # A shallow tongue protrudes into the path of a captive carriage.
    _part(root, "rubber", (0, 0, 12.4), (142, 17, 0.4))
    for y in (-18, 18):
        _part(root, "slate", (0, y, 13), (143, 1, 1))
    for y in (-8, 8):
        _part(root, "steel", (0, y, 13.3), (140, 2, 0.5))
    for sign, color in ((-direction, "amber"), (direction, "teal")):
        _part(root, color, (sign * 114, 0, 13), (19, 6, 0.25), visual=True)
        for y in (-29, 29):
            _dot(root, "slate", sign * 114, y, 12.2, 8)
            _dot(root, color, sign * 114, y, 12.5, 6.5)
            _part(root, "ivory", (sign * 114, y, 12.9), (0.9, 5, 0.15), visual=True)
    carriage = _carriage(root, "gate", (-114 * direction, 0, 23), f"{direction} 0 0", 0, 233)
    _part(carriage, "teal", (0, 0, 0), (17, 14, 8), mass=76)
    for y in (-8, 8):
        _part(carriage, "brass", (0, y, -8.5), (14, 3, 0.5), mass=2)
        _shoe(carriage, 0, y, -9, 14, 2, 0.2)
    _part(carriage, "brass", (0, 0, 14), (13, 12, 6), mass=32)
    _part(carriage, "teal", (0, 0, 28), (13, 12, 8), mass=25)
    _dot(carriage, "ivory", 0, 0, 36.1, 6)
    skills = {}
    plan = []
    stations = {}
    for i in range(level):
        x = (2 * i - level + 1) * 32
        side = rng.choice((-1, 1))
        tag = "ABC"[i]
        stations[tag] = side
        _part(root, "rubber", (x, side * 66, 12.6), (12, 45, 0.6))
        _part(root, "steel", (x, side * 64, 13.7), (4, 42, 0.5))
        for s in (-1, 1):
            _part(root, "slate", (x + s * 13, side * 63, 23), (2, 38, 9))
            _dot(root, "brass", x + s * 13, side * 92, 32.2, 1.5)
        bolt = _carriage(root, tag, (x, side * 46, 23), f"0 {side} 0", -3, 32)
        _part(bolt, "steel", (0, 0, 0), (9, 40, 7), mass=51)
        _part(bolt, "brass", (0, 0, -7.8), (5, 18, 0.8), mass=4)
        _shoe(bolt, 0, 0, -8.6, 4, 18, 0.2)
        _part(bolt, "amber", (0, 0, 20), (10, 9, 13), mass=27)
        for j in range(i + 1):
            _dot(bolt, "slate", (2 * j - i) * 3.2, 0, 33.25, 2.4)
        skills[f"{tag}_out"] = _stroke((x, side * 18, 44), (x, side * 54, 44, 660))
        skills[f"{tag}_in"] = _stroke((x, side * 100, 44), (x, side * 64, 44, 660))
        plan.append(f"{tag}_out")
    for d, name in ((-1, "left"), (1, "right")):
        skills[f"gate_{name}"] = _stroke((-d * 152, 0, 50), (d * 86, 0, 50, 1750))
    plan.append("gate_right" if direction > 0 else "gate_left")
    if level >= 2:
        plan.extend(f"{tag}_in" for tag in stations)

    def observe(data):
        return {
            "gate_x_mm": round(_x(data, "gate"), 2),
            "teal_x_mm": direction * 114,
            "bolt_extension_from_home_mm": {tag: _mm_reading(data, tag) for tag in stations},
        }

    def grade(data):
        # The tongue occupies the central lane until withdrawn at least 8 mm.
        return abs(_x(data, "gate") - direction * 114) < 5 and all(
            abs(_mm_reading(data, tag)) < 4 if level > 1 else _mm_reading(data, tag) > 10
            for tag in stations
        )

    final = "Restore all bolts to their original positions." if level > 1 else "Leave the bolt out."
    return Design(
        "Move the carriage from the amber end to within 5 mm of the teal mark. "
        "The amber bolts A onward from left to right can slide out away from the lane "
        "or in toward it. Each gate stroke runs the whole lane. Avoid jamming it. " + final,
        _xml(root),
        skills,
        plan,
        observe,
        grade,
        len(plan) + 2,
    )


def _abacus(rng, level):
    root = _base(162, 47 + 34 * (level - 1))
    skills, plan, goals = {}, [], {}
    starts = (-96, -32, 32, 96)
    for i in range(level):
        y = (2 * i - level + 1) * 34
        row = "ABC"[i]
        direction = rng.choice((-1, 1))
        count = rng.randint(1, 3)
        goals[row] = (direction, count)
        # Each counter is captive on its own linear bearing. Neighbouring
        # counters share a rail and can transmit a push in compression only.
        _part(root, "slate", (0, y, 13), (144, 22, 1))
        _part(root, "rubber", (0, y, 14.4), (137, 7, 0.4))
        for sign in (-1, 1):
            _part(root, "brass", (sign * 139, y, 28), (3, 21, 14))
            _dot(root, "steel", sign * 139, y, 42.2, 2)
            _part(root, "steel", (0, y + sign * 16, 16), (135, 2, 2))
        for j, x in enumerate(starts):
            body = _carriage(
                root,
                f"{row}{j}",
                (x, y, 30),
                "1 0 0",
                -126 - x,
                126 - x,
                damping="2.8",
                frictionloss=".38",
            )
            _part(body, "steel", (0, 0, -10), (10, 9, 5), mass=15)
            _shoe(body, 0, 0, -15, 10, 7, 0.2)
            _part(body, ("teal", "amber", "blue")[i], (0, 0, 6), (12, 13, 11), mass=25)
            _part(body, "ivory", (0, 0, 17.1), (0.85, 11, 0.2), visual=True)
        for j in range(count):
            _dot(root, "brass", direction * (122 - 24 * j), y - 26, 12.25, 3.8)
        for d, label in ((-1, "left"), (1, "right")):
            for n in range(1, 4):
                first = 96 - 64 * (n - 1)
                finish = 122 - 24 * (n - 1)
                skills[f"{row}_{label}_{n}"] = _stroke(
                    (d * (first - 32), y, 36), (d * (finish - 28.6), y, 36, 450 + 250 * n)
                )
        plan.append(f"{row}_{'right' if direction > 0 else 'left'}_{count}")

    def read(data, row):
        return [_x(data, f"{row}{j}") for j in range(4)]

    def observe(data):
        return {
            "rows_front_to_back_mm": {row: [round(x, 2) for x in read(data, row)] for row in goals},
            "brass_dots_mm": {
                row: [d * (122 - 24 * j) for j in range(n)] for row, (d, n) in goals.items()
            },
        }

    def grade(data):
        for row, (d, n) in goals.items():
            # Start at the packed end to compare the same bead identities.
            ordered = read(data, row)[::-d]
            old = starts[::-d]
            for j, x in enumerate(ordered):
                target = d * (122 - 24 * j) if j < n else old[j]
                if abs(x - target) > 3.5:
                    return False
        return True

    return Design(
        "Align one counter stripe per brass dot along X, within 3.5 mm. Other counters "
        "must keep their initial positions. Rows A onward run front to back. Each stroke "
        "starts at an original gap and sweeps toward one end. The suffix counts counters "
        "between that gap and the end at reset. Touching counters can push each other.",
        _xml(root),
        skills,
        plan,
        observe,
        grade,
        level + 1,
    )


def _xy(radius, angle):
    """Clockwise angle from positive y in the dial plane."""
    theta = radians(angle)
    return radius * sin(theta), radius * cos(theta)


def _index_wheel(rng, level):
    root = _base(133, 133)
    sign = rng.choice((-1, 1))
    goal = level * sign * 20
    # The pointer and crank are fixed to the same disc at a varying offset.
    offset = rng.choice((-100, -80, 80, 100, 180))
    radius = rng.choice((79, 82, 85))
    _part(root, "slate", (0, 0, 15), (126, 3), shape="cylinder")
    _part(root, "steel", (0, 0, 19), (28, 1), shape="cylinder")
    for a in range(0, 360, 5):
        length = 6 if a % 20 == 0 else 2
        _part(
            root,
            "ivory",
            (*_xy(113, a), 18.1),
            (1, length, 0.15),
            visual=True,
            euler=f"0 0 {-radians(a)}",
        )
    mark = _xy(114, goal + offset)
    _dot(root, "teal", *mark, 18.5, 8)
    _dot(root, "ivory", *mark, 18.8, 2.4)
    disc = ET.SubElement(root, "body", name="drum", pos="0 0 .027")
    ET.SubElement(
        disc,
        "joint",
        name="rotor",
        type="hinge",
        axis="0 0 -1",
        damping=".015",
        frictionloss=".022",
    )
    _part(disc, "brass", (0, 0, 0), (101, 6.8), shape="cylinder", mass=210)
    _part(disc, "slate", (0, 0, 8), (98, 1.2), shape="cylinder", mass=50)
    _part(disc, "steel", (0, 0, 11.2), (16, 2), shape="cylinder", mass=45)
    _dot(disc, "rubber", 0, 0, 13.4, 8)
    for a in (0, 90, 180, 270):
        _dot(disc, "brass", *_xy(12, a), 13.3, 1.7)
    _part(
        disc,
        "ivory",
        (*_xy(57, offset), 9.35),
        (1.6, 40, 0.15),
        visual=True,
        euler=f"0 0 {-radians(offset)}",
    )
    _dot(disc, "teal", *_xy(94, offset), 9.5, 4)
    _part(disc, "steel", (0, radius, 13.2), (11, 4), shape="cylinder", mass=17)
    _part(disc, "amber", (0, radius, 28.2), (9, 11), shape="cylinder", mass=23)
    _dot(disc, "brass", 0, radius, 39.4, 5)
    skills = {}
    joint_skills = {}
    plan = []
    for a in range(-60, 61, 20):
        for d, label in ((-1, "ccw"), (1, "cw")):
            if abs(a + 20 * d) > 60:
                continue
            key = f"{label}_from_{a}"
            x0, y0 = _xy(radius, a)
            path = []
            for k in (10, 20):
                x, y = _xy(radius, a + k * d)
                path.append((x - d * 24.4, y, 57, 460))
            skills[key] = _stroke((x0 - d * 33, y0, 57), *path)
            # A straight Cartesian lift bows toward the crank when interpolated
            # in joint space. Back off 2 mm while lifting. Keep the original
            # named strokes so recorded hybrid actions still replay exactly.
            *sweep, lift = skills[key]
            joint_skills[key] = [*sweep, (lift[0] - 2 * d, *lift[1:])]
    for a in range(0, goal, sign * 20):
        plan.append(f"{'cw' if sign == 1 else 'ccw'}_from_{a}")

    def angle(data):
        return degrees(data.joint("rotor").qpos[0])

    def observe(data):
        def pair(xy):
            return [round(float(i), 2) for i in xy]

        return {
            "rotor_deg": round(angle(data), 2),
            "crank_xy_mm": pair(_xy(radius, angle(data))),
            "pointer_tip_xy_mm": pair(_xy(94, offset + angle(data))),
            "rim_target_xy_mm": pair(mark),
        }

    def grade(data):
        return abs(angle(data) - goal) < 3.0 and abs(data.joint("rotor").qvel[0]) < 0.02

    return Design(
        "Turn the brass wheel so the white pointer points to the teal dot on the rim "
        "within 3 degrees. The crank and pointer turn together around (0,0) mm. "
        "X points right and Y away from you. Each crank sweep starts at the numbered "
        "rotor angle and turns about 20 degrees clockwise (cw, positive) or "
        "counterclockwise (ccw, negative). Finish at rest.",
        _xml(root),
        skills,
        plan,
        observe,
        grade,
        level + 2,
        joint_skills=joint_skills,
    )


def _rocker_bank(rng, level):
    count = 1 + level
    root = _base(count * 34 + 12, 85)
    skills = {}
    plan = []
    target = {}
    for i in range(count):
        x = (2 * i - count + 1) * 34
        tag = "ABCD"[i]
        direction = rng.choice((-1, 1))
        target[tag] = direction
        # The rocker tips ride over a steel pin. Each colour indicates a
        # different side of the lever. Pressing the front raises the rear.
        _part(root, "rubber", (x, 0, 12.5), (30, 70, 0.5))
        for s in (-1, 1):
            _part(root, "slate", (x + s * 26, 0, 25), (3, 17, 12))
            _dot(root, "brass", x + s * 26, 0, 37.25, 2)
        _part(
            root,
            "steel",
            (x, 0, 34),
            (5, 30),
            shape="cylinder",
            euler=f"0 {radians(90)} 0",
            visual=True,
        )
        body = ET.SubElement(root, "body", name=tag, pos=_mm((x, 0, 34)))
        ET.SubElement(
            body,
            "joint",
            name=tag,
            axis="1 0 0",
            type="hinge",
            range="-.35 .35",
            damping=".012",
            frictionloss=".003",
        )
        _part(body, "steel", (0, 0, 3), (20, 53, 4), mass=45)
        for side in (-1, 1):
            color = "amber" if side < 0 else "teal"
            _part(body, color, (0, side * 33, 11), (20, 20, 4), mass=22)
            for j in range(4):
                _part(body, "rubber", (0, side * (30 + 5 * j), 15.1), (16, 0.7, 0.15), visual=True)
            skills[f"{tag}_{'rear' if side > 0 else 'front'}"] = _stroke(
                (x, side * 39, 84), (x, side * 39, 49, 680)
            )
        # The medallion identifies the face that should be lifted.
        _dot(root, "teal" if direction > 0 else "amber", x, -61, 13.3, 6)
        _dot(root, "ivory", x, -61, 13.6, 2)
        plan.append(f"{tag}_{'front' if direction > 0 else 'rear'}")

    def angle(data, tag):
        return degrees(data.joint(tag).qpos[0])

    def observe(data):
        return {
            "rear_up_deg": {tag: round(angle(data, tag), 2) for tag in target},
            "medallions_left_to_right": ["teal" if s > 0 else "amber" for s in target.values()],
        }

    def grade(data):
        return all(
            angle(data, tag) * s > 12 and abs(data.joint(tag).qvel[0]) < 0.02
            for tag, s in target.items()
        )

    return Design(
        "Set each rocker so the end matching its medallion is higher than the other "
        "by a tilt of at least 12 degrees. Rockers A onward run left to right. "
        "The amber ends face front and the teal ends face rear. Each command presses "
        "one end down and lets go. Positive measured angles indicate rear up.",
        _xml(root),
        skills,
        plan,
        observe,
        grade,
        len(plan) + 1,
    )


def _spring_latch(rng, level, *, fixed=None, inner=None):
    root = _base(61 * level + 9, 86)
    plan, skills, goals = [], {}, {}
    for i in range(level):
        x = (2 * i - level + 1) * 60
        tag = "ABC"[i]
        direction, depth = fixed or (rng.choice((-1, 1)), rng.choice((12, 18, 24)))
        goals[tag] = (direction, depth)
        # A pair of guides carries the spring carriage. The vertical plunger
        # can slide laterally with it only while both ears clear the keeper.
        _part(root, "rubber", (x, 0, 13), (24, 68, 1))
        for s in (-1, 1):
            # Two longitudinal slots below the piston rods allow the tips
            # to retract into the fixture when the plunger is fully down.
            _part(root, "slate", (x + s * 12, 0, 14.1), (4.5, 65, 0.2), visual=True)
            _part(root, "steel", (x + s * 18, 0, 15), (3, 66, 2))
        carriage = _carriage(
            root, f"track_{tag}", (x, 0, 22), "0 1 0", -49, 49, damping="1.8", frictionloss=".35"
        )
        _part(carriage, "slate", (0, 0, 0), (22, 18, 4.5), mass=45)
        for s in (-1, 1):
            _shoe(carriage, s * 18, 0, -4.5, 3, 18, 0.5)
            _part(carriage, "brass", (s * 12, 0, 8.5), (7, 4), shape="cylinder", mass=10)
        plunger = _carriage(
            carriage,
            f"spring_{tag}",
            (0, 0, 42),
            "0 0 1",
            -27,
            1,
            frictionloss=".02",
            damping="5",
            stiffness="340",
            springref=".0026",
        )
        # The exposed piston rods slide into bearings in the carriage.
        for s in (-1, 1):
            _part(plunger, "steel", (s * 12, 0, -18), (4, 13), shape="cylinder", visual=True)
        _part(plunger, "steel", (0, 0, 0), (41, 10, 5), mass=60)
        _part(plunger, "amber", (0, 0, 11), (20, 14, 6), mass=23)
        _part(plunger, "rubber", (0, 0, 19), (20, 14, 2), mass=7)
        for j in range(5):
            _part(plunger, "steel", (0, (j - 2) * 5, 21.1), (19, 0.25, 0.12), visual=True)
        for s in (-1, 1):
            color = "teal" if s == direction else "slate"
            for side in (-1, 1):
                _part(root, "slate", (x + side * 48, s * 42, 41), (5, 23, 29))
                lips = root if inner is None else inner
                _part(lips, color, (x + side * 34, s * 42, 76 - depth), (9, 23, 4))
                _part(lips, "steel", (x + side * 34, s * 42, 52 - depth), (9, 23, 4))
                for t in (26, 58):
                    _dot(root, "steel", x + side * 48, s * t, 70.2, 2.1)
            _dot(root, color, x, s * 75, 12.25, 4)
        for sign, label in ((-1, "front"), (1, "rear")):
            for depression in (12, 18, 24):
                name = f"{tag}_{label}_{depression}"
                pressed = 94.5 - depression
                skills[name] = _stroke(
                    (x, 0, 108), (x, 0, pressed, 660), (x, sign * 40, pressed, 780)
                )
                if (sign, depression) == (direction, depth):
                    plan.append(name)

    def observe(data):
        return {
            tag: {
                "travel_y_mm": _mm_reading(data, f"track_{tag}"),
                "ear_center_z_mm": round(64 + _mm_reading(data, f"spring_{tag}"), 2),
                "keeper_floor_ceiling_mm": [56 - depth, 72 - depth],
                "teal_end_y_mm": direction * 40,
            }
            for tag, (direction, depth) in goals.items()
        }

    def grade(data):
        for tag, (direction, depth) in goals.items():
            travel = _mm_reading(data, f"track_{tag}")
            down = -_mm_reading(data, f"spring_{tag}")
            # A captured spring comes to rest with the ears on the underside
            # of the upper lip, about 3 mm above the insertion depth.
            if abs(travel - direction * 40) > 4 or abs(down - depth + 3) > 1:
                return False
            if abs(data.joint(f"spring_{tag}").qvel[0]) > 0.01:
                return False
        return True

    return Design(
        "Latch each plunger under its teal keeper. The moving steel ears are 10 mm thick. "
        "They must pass between the keeper floor and ceiling. A stroke presses down "
        "by the indicated millimetres and drags 40 mm toward the front (-Y) or rear (+Y), "
        "then releases. Allow the spring to seat against the underside of the lid. "
        "Stations A onward run left to right. Aim within 4 mm of each teal end.",
        _xml(root),
        skills,
        plan,
        observe,
        grade,
        level + 1,
    )


def build(slug, seed, level):
    if slug not in TASKS or level not in (1, 2, 3):
        raise ValueError("Unknown mechanism or difficulty level")
    rng = Random(f"mechanisms:{slug}:{seed}:{level}")
    makers = {
        "crossbolt": _crossbolt,
        "abacus": _abacus,
        "index-wheel": _index_wheel,
        "rocker-bank": _rocker_bank,
        "spring-latch": _spring_latch,
    }
    return makers[slug](rng, level)
