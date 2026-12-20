"""Inspect a concealed pin after a lift and seat it in an offset socket."""

from itertools import product
from random import Random

import numpy as np

from .assembly import box, drop, lift, mm, xyz
from .ballast_bridge import reactions
from .core import Design

# The side and front optical axes intersect at the inspection pose of the pin.
CAMERAS = {
    "top": {"pos": "0 0 .79", "xyaxes": "1 0 0 0 1 0", "fovy": "34"},
    "side": {"pos": ".54 -.09 .145", "xyaxes": "0 1 0 0 0 1", "fovy": "22"},
    "detail": {"pos": "0 -.63 .145", "xyaxes": "1 0 0 0 0 1", "fovy": "22"},
}
ASSETS = """
<material name="socket_plate" rgba=".045 .23 .39 1" specular=".6" shininess=".5"/>
<material name="socket_pin" rgba=".9 .55 .11 1" specular=".67" shininess=".55"/>
<material name="socket_land" rgba=".62 .67 .7 1" specular=".47" shininess=".48"/>
<material name="load_scale" rgba=".94 .92 .82 1"/>
"""
HEIGHT = 36
GRASP = HEIGHT + 38
CORNERS = np.array(list(product((-7, 7), (-7, 7), (-34, -10))))


def layout(seed, level):
    """Use one rig and four pin offsets, then translate only the receiving socket."""
    group, variant = divmod(seed, 8)
    rng = Random(f"offset-socket-{level}-{group}")
    sx, sy = [rng.choice((-1, 1)) for _ in range(2)]
    if level == 1:
        pins = [(0, sy * dy) for dy in (30, -30, -14, 14)]
    elif level == 2:
        pins = [(0, sy * dy) for dy in (11, 33, -33, -11)]
    else:
        # Cross magnitudes within one quadrant. Additional groups isolate each axis.
        x1, x2 = rng.randint(6, 10), rng.randint(20, 24)
        y1, y2 = rng.randint(9, 15), rng.randint(29, 34)
        if group % 3 == 0:
            pins = [
                (sx * x1, sy * y2),
                (sx * x2, sy * y1),
                (-sx * x2, -sy * y2),
                (-sx * x1, -sy * y1),
            ]
        else:
            pins = [(sx * u, sy * v) for u, v in product((x1, x2), (y1, y2))]
            if group % 3 == 2:
                pins[1], pins[2] = pins[2], pins[1]
    for i in [0, 2]:
        if rng.randrange(2):
            pins[i], pins[i + 1] = pins[i + 1], pins[i]
    direction = (1 if variant < 4 else -1) * rng.choice((-1, 1))
    tx, ty = direction * rng.randint(18, 38), 94 + direction * rng.randint(2, 8)
    return tx, ty, *pins[variant % 4], (6, 3.5, 2.5)[level - 1]


def _plinth(name, x, y, w, length, aperture_x, aperture_y):
    """Four collision lands and a recessed floor 29 mm below their top."""
    parts = box(0, 0, 3.5, w, length, 7, "slate")
    for s in (-1, 1):
        parts += box(
            s * (w + aperture_x) / 4, 0, 21.5, (w - aperture_x) / 2, length, 29, "socket_land"
        )
        parts += box(
            0,
            s * (length + aperture_y) / 4,
            21.5,
            aperture_x,
            (length - aperture_y) / 2,
            29,
            "socket_land",
        )
        for t in (-1, 1):
            parts += (
                f'<geom type="cylinder" size=".0035 .00005" material="slate" mass="0" '
                f'pos="{mm(s * (w / 2 - 8), t * (length / 2 - 8), HEIGHT + 0.05)}" contype="0" conaffinity="0"/>'
            )
    return f'<body name="{name}" pos="{mm(x, y, 0)}">{parts}</body>'


def _carrier(dx, dy):
    # The carrier is a single mass-balanced assembly. Specify its bulk inertia
    # directly so neither its angular response nor a numerical residue reveals the pin.
    parts = '<inertial pos="0 0 .004" mass=".18" diaginertia=".000185 .000134 .000253"/>'
    parts += box(0, 0, 0, 90, 112, 20, "socket_plate", 0.14)
    parts += box(0, 0, 28, 40, 30, 36, "amber", 0.034)
    parts += box(dx, dy, -22, 14, 14, 24, "socket_pin", 0.006)
    parts += box(0, 0, 46.1, 37, 27, 0.2, "rubber", paint=True)
    # Pin registration scales are physically printed on two faces of the carrier.
    for i in range(-10, 11):
        h = 16 if i == 0 else (10 if i % 2 == 0 else 6)
        parts += box(45.03, i * 5, -10 + h / 2, 0.06, 1, h, "load_scale", paint=True)
        if abs(i) < 9:
            parts += box(i * 5, -56.03, -10 + h / 2, 1, 0.06, h, "load_scale", paint=True)
    return f'<body name="plate" pos="{mm(0, -90, HEIGHT + 10)}"><freejoint/>{parts}</body>'


def _screens(half_gap):
    """Two solid inspection screens with apertures at different heights."""
    panels = ""
    for side, height in ((True, 85), (False, 145)):
        x, y = (270, -90) if side else (0, -360)
        name = "right_screen" if side else "front_screen"
        panels += f'<body name="{name}" pos="{mm(x, y, 0)}">'
        for bottom, top in ((0, height - half_gap), (height + half_gap, 214)):
            w, length = (6, 164) if side else (164, 6)
            panels += box(0, 0, (bottom + top) / 2, w, length, top - bottom, "slate")
        for sign in (-1, 1):
            u = sign * 75
            panels += box(
                0 if side else u,
                u if side else 0,
                height,
                6 if side else 14,
                14 if side else 6,
                2 * half_gap,
                "slate",
            )
        for gap in (half_gap + 2, -half_gap - 2):
            panels += box(
                3.1 if side else 0,
                0 if side else -3.1,
                height + gap,
                0.15 if side else 8,
                8 if side else 0.15,
                2,
                "load_scale",
                paint=True,
            )
        panels += "</body>"
    return panels


def build(slug, seed, level):
    if (
        slug != "offset-socket"
        or type(seed) is not int
        or seed < 0
        or type(level) is not int
        or level not in (1, 2, 3)
    ):
        raise ValueError("Invalid task, seed or level")
    x, y, dx, dy, clearance = layout(seed, level)
    opening = 14 + 2 * clearance
    world = _plinth("cradle", 0, -90, 114, 136, 72, 94)
    world += _plinth("socket", x, y, 164, 190, opening, opening)
    world += _carrier(dx, dy)
    skills = {"inspect": lift(0, -90, GRASP)}
    for i, j in product((-1, 0, 1), repeat=2):
        skills[f"place_{i + 1}_{j + 1}"] = drop(x + i * 24, y + j * 34, GRASP)
    screens = level == 3 and seed >= 24
    cameras = CAMERAS
    sequence = ["inspect"]
    if screens:
        # Retain the original apertures for replay. Narrower slots exclude
        # simultaneous edge glimpses on the upright inspection trajectory.
        world += _screens(10 if seed < 48 else 7)
        cameras = {**CAMERAS, "side": {**CAMERAS["side"], "pos": ".54 -.09 .085"}}
        skills["inspect_high"] = [skills["inspect"][-1]]
        skills["inspect"][-1] = (0, -90, 135, 34, 900)
        sequence.append("inspect_high")
    private = dict(skills)
    private["place_1_1"] = drop(x - dx, y - dy, GRASP)

    def observe(d):
        return {"plate": (xyz(d, "plate").round(1) + 0.0).tolist()}

    def grade(d):
        plate = d.body("plate")
        rot = plate.xmat.reshape(3, 3)
        if np.trace(rot) < 1 + 2 * np.cos(np.deg2rad(1.5)) or np.linalg.norm(plate.cvel) >= 0.04:
            return False
        corners = (CORNERS + [dx, dy, 0]) @ rot.T + xyz(d, "plate") - [x, y, HEIGHT]
        if (
            np.max(abs(corners[:, :2])) > opening / 2 + 0.05
            or np.max(abs(corners[:, 2] + [24, 0] * 4)) > 0.5
        ):
            return False
        load = reactions(d, "plate", ("socket",), face="socket_plate")["socket"]
        return abs(load / (-d.model.opt.gravity[2] * d.model.body("plate").mass[0]) - 1) < 0.02

    inspect = (
        "to tool Z=135 mm and then 195 mm above the cradle. Two solid screens "
        "have viewing slots at different heights. The right camera looks through "
        "the low slot and the front camera through the high slot. "
        if screens
        else "to tool Z=195 mm over the cradle to inspect the underside. "
    )
    aim = "(0,-90,85) and (0,-90,145)" if screens else "(0,-90,145)"
    prompt = (
        "Seat the blue carrier flat on the rear fixture with its concealed brass-clad pin inside "
        f"the {opening:g} mm square socket centered at X={x}, Y={y} mm. Keep the original "
        "orientation within 1.5 degrees. Both fixtures are 36 mm tall. The carrier is "
        "90 x 112 x 20 mm. Grip the amber handle at (0, -90, 74) mm. Lift straight up "
        f"{inspect}The vertical pin is "
        "14 mm square and 24 mm long. Its offset is unknown. Images in order are overhead, "
        "right (Y increases to the right), and front (X increases to the right). "
        "The horizontal inspection cameras look across the cradle. The longest white "
        "tick on each face marks its center. Adjacent ticks are 5 mm apart. "
        f"Both inspection cameras have a 22 degree field of view, aimed at {aim} mm "
        "from 540 mm away along +X and -Y respectively. "
        "Lower slowly. The pin must enter fully and the fixture must carry the plate."
    )
    return Design(
        prompt,
        world,
        skills,
        [*sequence, "place_1_1"],
        observe,
        grade,
        4,
        assets=ASSETS,
        substeps=2,
        reference_skills=private,
        template_hint=(
            "waypoint_xyz_mm lists tool coordinates for the public calibration paths. "
            "You can adjust any joint vector to reach intermediate positions."
        ),
        cameras=cameras,
        remember_inspection=screens,
    )
