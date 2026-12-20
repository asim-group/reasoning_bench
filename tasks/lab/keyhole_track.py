"""Insert a free flanged key and steer it around alternating clearances under a roof."""

from itertools import product
from random import Random

import mujoco as mj
import numpy as np

from .assembly import box, lift, mm, xyz
from .ballast_bridge import reactions
from .core import Design

ASSETS = """
<material name="key_roof" rgba=".045 .265 .32 1" specular=".48" shininess=".48"/>
<material name="key_gate" rgba=".69 .72 .75 1" specular=".6" shininess=".45"/>
<material name="key_shoe" rgba=".90 .58 .14 1" specular=".72" shininess=".54"/>
<material name="key_handle" rgba=".86 .305 .091 1" specular=".21"/>
<material name="key_base" rgba=".13 .165 .195 1" specular=".41"/>
<material name="key_index" rgba=".94 .90 .76 1"/>
"""
CAMERAS = {
    "top": {"pos": "0 0 .87", "xyaxes": "1 0 0 0 1 0", "fovy": "40"},
    "side": {"pos": ".51 -.32 .27", "xyaxes": ".60 .80 0 -.26 .195 .946", "fovy": "32"},
    "detail": {"pos": "0 -.52 .04", "xyaxes": "1 0 0 0 0 1", "fovy": "24"},
}
TURN_CAMERAS = {
    **CAMERAS,
    # Leave space for the offset flange and fingers at the inspection pose.
    "side": {**CAMERAS["side"], "pos": ".498 -.336 .27", "fovy": "38"},
}


def coupled(seed):
    return 224 <= seed < 240


def transient(seed):
    return 192 <= seed < 208 or coupled(seed)


def enclosed(seed):
    return 160 <= seed < 176 or transient(seed)


def eccentricity(seed):
    """Local flange offset along Y in mm. Each quartet crosses offset with gate order."""
    if 128 <= seed < 144 or enclosed(seed):
        return 5 if ((seed // 4) + (seed % 4) // 2) % 2 else -5
    return 0


def offset(seed):
    """Translate both obstacles together, independently of their vertical order."""
    if enclosed(seed):
        return 0
    if eccentricity(seed):
        return (0, 7, -5, 3)[(seed - 128) // 4]
    if seed < 8:
        return 0
    group, variant = divmod(seed, 4)
    rng = Random(f"gate-shift-{group}")
    flip = variant % 2 if group % 2 else variant // 2
    if seed >= 16:
        # Same side of center, disjoint transition windows.
        return rng.choice((-1, 1)) * (rng.randint(16, 19) if flip else rng.randint(4, 7))
    return rng.choice((-1, 1)) * rng.randint(12, 17) * (-1 if flip else 1)


def half_spacing(seed):
    if eccentricity(seed):
        return 18
    return 23 if seed >= 16 else 27


def layout(seed, level):
    # In alternate quartets, pairs differ only in order or only in position.
    if enclosed(seed):
        # Each enclosed series repeats the same sixteen eccentric layouts.
        return layout(128 + seed % 32, level)
    group, variant = divmod(seed, 2 if seed < 8 else 4)
    rng = Random(f"keyhole-{group}" if seed < 8 else f"keyhole-shift-{group}")
    side = rng.choice((-1, 1))
    start = side * rng.randint(61, 68)
    entry = rng.randint(-7, 3)
    bend = rng.randint(60, 72)
    finish = rng.randint(126, 137)
    if seed < 8:
        sill = (1, -1, -1, 1)[group] * (-1 if variant else 1)
    else:
        order = variant // 2 if group % 2 and not eccentricity(seed) else variant % 2
        sill = rng.choice((-1, 1)) * (1 if order else -1)
    return start, entry, bend, finish, sill, (24, 21, 18)[level - 1]


class Passage:
    """Track actual crossings between commands, including removal and reinsertion."""

    def __init__(self, trial, seed, level, observer):
        x, self.y, self.bend, self.end, _, width = layout(seed, level)
        self.a, self.sign, self.w = abs(x), (1 if x > 0 else -1), width / 2
        self.midpoint = offset(seed)
        self.spacing = half_spacing(seed)
        self.ecc = eccentricity(seed)
        self.entry_half = 15 if self.ecc else 21
        self.contact_budget = seed >= 8
        self.impulse = 0.0
        self.key = trial.data.body("key")
        self.observer = observer
        self.prev_z = 1000 * self.key.xpos[2]
        self.engaged = False
        self.insertions = 0
        self.crossings = []
        self.force = np.zeros(6)
        self.peak = 0.0
        self.gates = {trial.model.body(name).id for name in ("sill", "header")}

    def _inside(self, u, v):
        a, b, w = self.a, self.bend, self.w
        return (
            (abs(u - a) <= 21 and abs(v - self.y) <= self.entry_half)
            or (abs(u - a) <= w and self.y <= v <= b)
            or (abs(v - b) <= w and abs(u) <= a + w)
            or (abs(u + a) <= w and b <= v <= self.end + w)
        )

    def __call__(self, trial):
        # Intersect the stem axis with the actual mid-plane of the slotted
        # plate. It must remain inside the cutout during the final insertion.
        x, y, z = self.key.xpos * 1000
        if (
            self.prev_z > 77 >= z
            and abs(self.sign * x - self.a) <= 21
            and abs(y - self.y) <= self.entry_half
        ):
            self.insertions += 1
            self.engaged = True
        self.prev_z = z
        if self.engaged:
            axis = self.key.xmat[2::3]
            t = (77 - z) / axis[2] if axis[2] > 0 else -1
            u, v = self.sign * (x + t * axis[0]), y + t * axis[1]
            if not (0 <= t <= 84 and self._inside(u, v)):
                self.engaged = False
                self.crossings.clear()
            elif len(self.crossings) < 2:
                gate = self.spacing if not self.crossings else -self.spacing
                if self.sign * (x - self.midpoint) <= gate and abs(v - self.bend) <= self.w:
                    self.crossings.append(
                        {
                            "command": trial.used,
                            "x_mm": self.midpoint + self.sign * gate,
                            "flange_z_mm": round(float(z), 3),
                        }
                    )
                    if self.ecc:
                        r = self.key.xmat.reshape(3, 3)
                        self.crossings[-1].update(
                            yaw_deg=round(float(np.degrees(np.arctan2(r[1, 0], r[0, 0]))), 3),
                            flange_x_mm=round(float(x + self.ecc * r[0, 1]), 3),
                        )
        m, d = trial.model, trial.data
        if d.ncon:
            load = 0.0
            for i, (a, b) in enumerate(m.geom_bodyid[d.contact.geom]):
                if (a == self.key.id and b in self.gates) or (b == self.key.id and a in self.gates):
                    mj.mj_contactForce(m, d, i, self.force)
                    load += self.force[0]
            self.peak = max(self.peak, load)
            self.impulse += load * trial.dt
            if self.contact_budget and not trial.error and (self.peak > 75 or self.impulse > 0.5):
                trial.error = "gate_limit"
        if self.observer:
            self.observer(trial)

    def result(self):
        return {
            **({"gate_impulse_ns": round(float(self.impulse), 6)} if self.contact_budget else {}),
            "insertions": self.insertions,
            "engaged": self.engaged,
            "crossings": self.crossings,
            "peak_gate_normal_n": round(float(self.peak), 4),
        }


def _roof(start, entry, bend, finish, width, entry_half=21):
    """Tile a plate around a continuous cutout. The sides meet beyond both ends."""
    w, a, direction = width / 2, abs(start), -np.sign(start)
    parts = ""
    for bottom, top, left, right in (
        (-38, entry - entry_half, 0, 0),
        (entry - entry_half, entry + entry_half, -a - 21, -a + 21),
        (entry + entry_half, bend - w, -a - w, -a + w),
        (bend - w, bend + w, -a - w, a + w),
        (bend + w, finish + w, a - w, a + w),
        (finish + w, 176, 0, 0),
    ):
        for u, v in [(-104, 104)] if left == right else [(-104, left), (right, 104)]:
            parts += box(
                direction * (u + v) / 2, (bottom + top) / 2, 77, v - u, top - bottom, 10, "key_roof"
            )
    for s in (-1, 1):
        for y in (-29, 167):
            parts += box(s * 96, y, 40, 14, 16, 64, "key_gate")
            parts += (
                f'<geom type="cylinder" size=".0035 .00012" material="steel" mass="0" '
                f'pos="{mm(s * 96, y, 82.12)}" contype="0" conaffinity="0"/>'
            )
            parts += box(s * 96, y, 82.25, 4, 0.9, 0.04, "key_base", paint=True)
        parts += box(
            start + s * 23, entry, 82.05, 2, 2 * entry_half + 6, 0.1, "key_index", paint=True
        )
        if s < 0:
            parts += box(start, entry - entry_half - 2, 82.05, 42, 2, 0.1, "key_index", paint=True)
        parts += box(-start + s * (w + 3), finish, 82.05, 4, 3, 0.1, "key_index", paint=True)
        parts += box(0, bend + s * (w + 5), 82.05, 1.6, 8, 0.1, "key_index", paint=True)
    return f'<body name="canopy">{parts}</body>'


def _gates(bend, sill, width, level, midpoint, spacing):
    # The sill and split header extend beyond either side of the roof slot.
    # A 32 mm flange cannot thread through the header's stem gap.
    high = (30, 40, 46)[level - 1]
    low = (46, 36, 30)[level - 1]
    floor = box(midpoint + sill * spacing, bend, (8 + high) / 2, 8, 56, high - 8, "key_gate")
    ceiling = "".join(
        box(
            midpoint - sill * spacing,
            bend + s * (56 + width) / 4,
            (low + 72) / 2,
            8,
            (56 - width) / 2,
            72 - low,
            "key_gate",
        )
        for s in (-1, 1)
    )
    return f'<body name="sill">{floor}</body><body name="header">{ceiling}</body>'


def _key(hardware="", ecc=0):
    pieces = (
        box(0, ecc, 0, 36, 24, 10, "key_shoe", 0.074)
        if ecc
        else box(0, 0, 0, 32, 32, 10, "key_shoe", 0.087)
    )
    pieces += box(0, 0, 44.5, 12, 12, 79, "key_shoe", 0.097)
    pieces += box(0, 0, 102, 40, 30, 36, "key_handle", 0.042)
    pieces += box(0, 0, 120.1, 36, 26, 0.2, "rubber", paint=True)
    for s in (-1, 1):
        pieces += box(s * 12, 0, 120.25, 1, 16, 0.1, "key_index", paint=True)
    return f'<body name="key" pos="0 -.105 .005"><freejoint/>{pieces}{hardware}</body>'


def build(slug, seed, level):
    if (
        slug != "keyhole-track"
        or type(seed) is not int
        or seed < 0
        or type(level) is not int
        or level not in (1, 2, 3)
    ):
        raise ValueError("Invalid task, seed or level")
    x, y, b, goal, sill, width = layout(seed, level)
    world = '<body name="baseplate">' + box(0, 69, 4, 208, 214, 8, "key_base") + "</body>"
    midpoint = offset(seed)
    spacing = half_spacing(seed)
    ecc = eccentricity(seed)
    world += _roof(x, y, b, goal, width, 15 if ecc else 21) + _gates(
        b, sill, width, level, midpoint, spacing
    )
    if 64 <= seed < 68 or ecc:
        from . import keyhole_finish

        world += _key(keyhole_finish.grip(), ecc) + keyhole_finish.fixture()
    else:
        world += _key()
    if enclosed(seed):
        from . import key_enclosure

        world += key_enclosure.fixture()
    skills = {"lift": lift(0, -105, 107)}
    skills["lift"][-1] = (0, -105, 212, 34, 1200)
    for i, point in enumerate(product((-66, 0, 66), (0, 66, 132), (116, 158, 212))):
        skills[f"p{i}"] = [(*point, 34, 900)]
    first, second = (161, 120) if sill * x > 0 else (120, 161)
    route = [
        (x, y, 212, 34, 1400),
        (x, y, first, 34, 1100),
        (x, b, first, 34, 950),
        (midpoint, b, first, 34, 850),
        (midpoint, b, second, 34, 850),
        (-x, b, second, 34, 850),
        (-x, goal, second, 34, 950),
        (-x, goal, 115.8, 34, 850),
        (-x, goal, 115.8, 68, 350),
        (-x, goal, 212, 68, 1100),
    ]
    yaw = None
    if ecc:
        # A quarter turn maps the Y offset to negative X. Move the stem
        # to keep the actual flange at the midpoint during the height change.
        # A shorter vertical stroke limits lateral drift from joint interpolation.
        route[:2] = [(x, y - ecc, 196, 34, 1400), (x, y - ecc, first, 34, 1100)]
        route[3:5] = [
            (x, b, first, 34, 1300),
            (midpoint + ecc, b, first, 34, 900),
            (midpoint + ecc, b, second, 34, 850),
        ]
        route.insert(7, (-x, b, second, 34, 1300))
        yaw = {"route": (0.0,) * 3 + (np.pi / 2,) * 4 + (0.0,) * 5}

    def observe(d):
        return {
            "handle": (d.body("key").xpos * 1000 + d.body("key").xmat.reshape(3, 3)[:, 2] * 102)
            .round(1)
            .tolist()
        }

    def grade(d):
        key = d.body("key")
        margin = (5, 3.5, 2.4)[level - 1]
        if (
            np.max(abs(xyz(d, "key")[:2] - [-x, goal])) > margin
            or abs(xyz(d, "key")[2] - 13) > 0.3
            or np.trace(key.xmat.reshape(3, 3)) < 1 + 2 * np.cos(np.deg2rad(2))
            or np.linalg.norm(key.cvel) > 0.02
        ):
            return False
        load = reactions(d, "key", ("baseplate",), face="key_shoe")["baseplate"]
        return abs(load / (-d.model.opt.gravity[2] * d.model.body("key").mass[0]) - 1) < 0.01

    obstacle = (
        "centered at X=-27 and +27. "
        if seed < 8
        else f"{2 * spacing} mm apart along X. Estimate both X positions from the images. The white ticks "
        "at the cross passage mark X=0. The front camera at (0,-520,40) looks horizontally "
        "along +Y with a 24 degree field of view. Each obstacle extends 28 mm forward of the bends. "
        "Keep the sum of key contact forces normal to the two obstacles below 75 N "
        "and cumulative normal impulse below 0.5 N s. "
    )
    entrance = "rectangular" if ecc else "square"
    geometry = (
        "Grip the orange handle at (0,-105,107). Its center is 102 mm above the flange plane. "
        "The 36 x 24 x 10 mm flange starts with its long side along X. Its center is offset "
        "from the stem by 5 mm along either +Y or -Y in the key frame. Determine the sign. "
        "Oblique camera at (498,-336,270), right (.60,.80,0), up (-.26,.195,.946), "
        "vertical field of view 38 degrees. The stem is 12 mm square. "
        "The roof spans Z=72 to 82 with a 42 x 30 mm opening "
        if ecc
        else "Grip the orange handle at (0,-105,107). Its center is 102 mm above the center of the "
        "32 x 32 x 10 mm flange. The stem is 12 mm square. "
        "The roof spans Z=72 to 82 with a 42 mm square opening "
    )
    finish = "Set the stem axis" if ecc else "Set it"
    cameras = TURN_CAMERAS if ecc else CAMERAS
    sensors = None
    view = "Views are overhead, oblique, and front looking under the roof with +X right."
    if enclosed(seed):
        cameras = {"side": TURN_CAMERAS["side"]}
        sensors = "key-transient-v1" if transient(seed) else "key-encoders-v1"
        obstacle = (
            "centered at X=-18 and +18, each extending 28 mm forward and back from the bends. "
            "Keep total gate normal load below 75 N and cumulative normal impulse below 0.5 N s. "
        )
        view = (
            "The single oblique camera shows the pickup and the outside of the enclosure. "
            "The internal gates are hidden. The finger pads sense the reaction from contact. "
            "Use gentle probes and remember the offset of the flange."
        )
    prompt = (
        f"Thread the brass key through the {entrance} entrance and move its flange under the blue roof "
        "along the entire slot. Coordinates in mm. "
        f"Entry ({x},{y}), bends ({x},{b}) and ({-x},{b}), finish ({-x},{goal}). "
        f"{geometry}and {width} mm wide slot. "
        f"The cross passage has two 8 mm thick silver obstacles {obstacle}"
        f"One rises from the floor to Z={(30, 40, 46)[level - 1]}. The other hangs down to Z={(46, 36, 30)[level - 1]} "
        f"with a gap for the stem only. Determine which is which. {view} "
        "Keep the flange inside after insertion. "
        f"{finish} on the Z=8 floor within {(5, 3.5, 2.4)[level - 1]} mm per axis of the finish, "
        "in its original orientation within 2 degrees. Release and withdraw."
    )
    return Design(
        prompt,
        world,
        skills,
        ["lift", "route"],
        observe,
        grade,
        5,
        assets=ASSETS,
        substeps=2,
        reference_skills={**skills, "route": route},
        reference_yaw=yaw,
        cameras=cameras,
        concealed_bodies=("sill", "header") if enclosed(seed) else (),
        sensor_profile=sensors,
        coupled_jaws=coupled(seed),
        template_hint="waypoint_xyz_mm contains a calibration grid. Adjust the vectors as needed.",
    )
