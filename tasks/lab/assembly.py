"""Five free-body tasks. Only the Panda's contacts can move the pieces."""

from itertools import permutations
from random import Random

import mujoco as mj
import numpy as np

from .core import Design

TASKS = {
    "span-bridge": ("Span Bridge", "Load paths and matching support heights"),
    "friction-lift": ("Friction Lift", "Active mass identification under bounded grip"),
    "cantilever": ("Cantilever", "Stack stability and nested centres of mass"),
    "twin-pin": ("Twin Pin", "Relative spacing and insertion clearance"),
    "pallet-cycle": ("Pallet Cycle", "Permutation planning with one empty bay"),
}


def mm(*v):
    return " ".join(f"{n / 1000:.7g}" for n in v)


def box(x, y, z, w, l, h, color, mass=None, paint=False):
    a, b = (0, 0) if paint else ((2, 3) if mass else (1, 2))
    return (
        f'<geom type="box" pos="{mm(x, y, z)}" size="{mm(w / 2, l / 2, h / 2)}" '
        f'material="{color}" mass="{mass or 0}" contype="{a}" conaffinity="{b}"/>'
    )


def piece(name, xyz, length, height, color, *, mass=0.115, extra=""):
    # The recessed top plate and screws are cosmetic. The case is load-bearing.
    case = box(0, 0, 0, 40, length, height, color, mass)
    case += box(0, 0, height / 2, 36, length - 4, 0.16, "slate", paint=True)
    case += box(0, 0, height / 2 + 0.1, 34, length - 6, 0.16, color, paint=True)
    for sign in (-1, 1):
        case += (
            f'<geom type="cylinder" size=".0017 .0002" material="steel" mass="0" '
            f'pos="{mm(sign * 13, sign * (length / 2 - 7), height / 2 + 0.11)}" contype="0" conaffinity="0"/>'
        )
    return f'<body name="{name}" pos="{mm(*xyz)}"><freejoint/>{case}{extra}</body>'


def mark(x, y, length=42, color="brass"):
    return box(x, y, 0.05, 55, length + 10, 0.1, color, paint=True) + box(
        x, y, 0.12, 43, length - 1, 0.08, "slate", paint=True
    )


def lift(x, y, z, gap=34):
    return [
        (x, y, 195, 66, 1250),
        (x, y, z + 22, 66, 950),
        (x, y, z, 66, 450),
        (x, y, z, gap, 320),
        (x, y, 195, gap, 1260),
    ]


def drop(x, y, z, gap=34):
    return [
        (x, y, 195, gap, 1420),
        (x, y, z + 20, gap, 1080),
        (x, y, z + 0.8, gap, 540),
        (x, y, z + 0.8, 68, 310),
        (x, y, 195, 68, 1200),
    ]


def xyz(d, name):
    return d.body(name).xpos * 1000


def near(d, name, goal, tol=4):
    return (
        np.max(abs(xyz(d, name) - goal)) < tol
        and d.body(name).xmat[8] > 0.997
        and np.linalg.norm(d.body(name).cvel) < 0.04
    )


def loaded(d, a, b):
    ids = {d.body(a).id, d.body(b).id}
    f = np.zeros(6)
    for i, c in enumerate(d.contact):
        if set(d.model.geom_bodyid[c.geom]) == ids:
            mj.mj_contactForce(d.model, d, i, f)
            if f[0] > 0.05:
                return True
    return False


def _bridge(rng, level):
    h = rng.choice([36, 44, 52])
    heights = [h, h] + ([] if level == 1 else [h + rng.choice([-8, 8])])
    rng.shuffle(heights)
    y = rng.choice([-10, 0, 10])
    length = 144
    sites = [(150, y + sign * (43 + level * 5)) for sign in (-1, 1)]
    world = piece("deck", (34, -50, 16), length, 32, "brass", mass=0.16)
    skills = {"lift_deck": lift(34, -50, 16)}
    names = ["deck"]
    facts = {}
    supports = []
    for i, height in enumerate(heights):
        name = f"pier{i}"
        x, py = [(-155, -95), (-63, -95), (-115, 45)][i]
        world += piece(name, (x, py, height / 2), 40, height, ["ivory", "teal", "blue"][i])
        names.append(name)
        facts[name] = height
        if height == h:
            supports.append(name)
        skills[f"lift_{name}"] = lift(x, py, height / 2)
    for k, (x, py) in enumerate(sites):
        world += mark(x, py)
        for z in sorted(set(heights)):
            skills[f"set_{k}_height_{z}"] = drop(x, py, z / 2)
            skills[f"span_height_{z}"] = drop(x, y, z + 16)

    def grade(d):
        return (
            near(d, "deck", [150, y, h + 16], 6 - level)
            and all(loaded(d, "deck", n) for n in supports)
            and any(
                all(near(d, n, [*pt, h / 2]) for n, pt in zip(order, sites, strict=True))
                for order in permutations(supports)
            )
        )

    ref = [cmd for i, n in enumerate(supports) for cmd in (f"lift_{n}", f"set_{i}_height_{h}")]
    return (
        (
            f"Build a level bridge. Centre two matching piers on sites 0 and 1 at {sites} mm. "
            f"Pier heights in mm: {facts}. The brass deck must rest on both. "
            "set_I_height_H lowers a pier of height H onto site I. span_height_H lays the deck "
            "atop piers H mm high. lift grasps one piece at its starting point."
        ),
        world,
        skills,
        ref + ["lift_deck", f"span_height_{h}"],
        names,
        grade,
        6,
    )


def _lift(rng, level):
    count = 2 + int(level > 1)
    light = rng.randrange(count)
    world = mark(0, 105)
    skills = {"deliver": drop(0, 105, 20)}
    names = []
    starts = []
    for i in range(count):
        name = f"case{i}"
        names.append(name)
        pos = (int((i - (count - 1) / 2) * 119), -86, 20)
        starts.append(pos)
        mass = (0.055 + 0.013 * level) if i == light else rng.uniform(0.285, 0.345)
        world += piece(name, pos, 40, 40, "steel", mass=mass)
        # One weak grasp per candidate, before the final strong pickup.
        x, y, z = pos
        skills[f"sample_{i}"] = lift(x, y, z, 39.6)[:-1] + [(x, y, 30, 39.6, 540)]
        skills[f"return_{i}"] = [(x, y, 21, 39.6, 750), (x, y, 21, 66, 330), (x, y, 195, 66, 900)]
        skills[f"collect_{i}"] = lift(*pos)

    def grade(d):
        return all(
            near(d, n, [0, 105, 20] if i == light else starts[i], 5) for i, n in enumerate(names)
        )

    return (
        (
            f"Find the single light case among {count} sealed cases and place it on the rear mark "
            "at (0,105) mm. Leave the others at their original positions. sample_I attempts a "
            "weak lift of case I from 20 to 30 mm. Observe the height before using return_I "
            "to lower and release it. collect_I uses a strong grip at home. deliver places the "
            "held case on the mark. You can identify a case by elimination."
        ),
        world,
        skills,
        [cmd for i in range(min(count - 1, light + 1)) for cmd in (f"sample_{i}", f"return_{i}")]
        + [f"collect_{light}", "deliver"],
        names,
        grade,
        2 * count + 2 - int(level == 3),
    )


def _cantilever(rng, level):
    x = rng.choice([116, 135])
    base = -70
    n = 2 + int(level > 1)
    world = box(x, base, 16, 42, 100, 32, "slate")
    names = []
    skills = {}
    ref = []
    for i in range(n):
        name = f"bar{i}"
        names.append(name)
        pos = [(-155, -83, 16), (-51, -83, 16), (-104, 58, 16)][i]
        world += piece(name, pos, 100, 32, ["teal", "ivory", "brass"][i])
        skills[f"lift_{name}"] = lift(*pos)
        target = ([20, 60] if n == 2 else [10, 30, 70])[i]
        ref += [f"lift_{name}", f"stack_{i + 1}_offset_{target}"]
        for offset in range(0, 101, 10):
            skills[f"stack_{i + 1}_offset_{offset}"] = drop(x, base + offset, 48 + 32 * i)
    threshold = [50, 60, 68][level - 1]
    world += box(x, base + 50 + threshold, 0.1, 130, 3, 0.2, "red", paint=True)

    def grade(d):
        order = sorted(names, key=lambda name: xyz(d, name)[2])
        return xyz(d, order[-1])[1] + 50 >= base + 50 + threshold and all(
            near(d, name, [x, xyz(d, name)[1], 48 + 32 * i])
            and loaded(d, name, order[i - 1] if i else "world")
            for i, name in enumerate(order)
        )

    return (
        (
            f"Stack all {n} equal bars (100 mm long, 32 mm high) on a fixed 100 mm pedestal. "
            f"The top bar must project at least {threshold} mm beyond its far edge and stay free "
            "of the hand. lift_barI picks from the table. stack_L_offset_D lowers at layer L "
            "(1 is bottom), with centre D mm beyond the pedestal centre toward +Y. "
            "Each layer carries the entire stack above it."
        ),
        world,
        skills,
        ref,
        names,
        grade,
        2 * n,
    )


def _pin(rng, level):
    spacings = [26, 46] + ([66] if level > 1 else [])
    rng.shuffle(spacings)
    target = rng.choice(spacings)
    world = ""
    names = []
    y = 92
    x = rng.choice([-36, 0, 36])
    skills = {}
    for i, s in enumerate(spacings):
        name = f"plug{i}"
        names.append(name)
        px = 105 * (i - 1)
        extra = "".join(box(0, sign * s / 2, -26, 20, 10, 20, "steel", 0.018) for sign in (-1, 1))
        # Engraved stripes identify the axes of the two underside pins.
        extra += "".join(
            box(0, side * s / 2, 16.3, 18, 2, 0.15, "brass", paint=True) for side in (-1, 1)
        )
        world += piece(name, (px, -83, 36), 86, 32, ["blue", "ivory", "teal"][i], extra=extra)
        skills[f"lift_{name}"] = lift(px, -83, 36)
    gap = 10 + 2 * (5 - level)
    for py, length in (
        (0, target - gap),
        (-25 - (target + gap) / 4, 50 - (target + gap) / 2),
        (25 + (target + gap) / 4, 50 - (target + gap) / 2),
    ):
        world += box(x, y + py, 10, 52, length, 20, "slate")
    for sign in (-1, 1):
        world += box(x + sign * (18 + (5 - level) / 2), y, 10, 16 - (5 - level), 100, 20, "slate")
    for offset in (-10, -5, 0, 5, 10):
        skills[f"seat_y{y + offset}"] = drop(x, y + offset, 36)
    winner = names[spacings.index(target)]

    def grade(d):
        return (
            near(d, winner, [x, y, 36], 5 - level)
            and loaded(d, winner, "world")
            and d.body(winner).xmat[0] > 0.999
        )

    return (
        (
            f"Fully insert a two-tooth plug in the rear socket. Tooth centre spacing by plug "
            f"index is {spacings} mm. The slot centres lie at y={y - target / 2} and "
            f"y={y + target / 2} mm, with {5 - level} mm clearance per side. "
            "lift_plugI picks a plug. seat_yY lowers its centre at Y on the socket axis."
        ),
        world,
        skills,
        [f"lift_{winner}", f"seat_y{y}"],
        names,
        grade,
        2,
    )


def _pallet(rng, level):
    count = level + 1
    colors = ["teal", "ivory", "amber", "blue"][:count]
    rng.shuffle(colors)
    locs = [(-148, -92), (-47, -92), (54, -92), (155, -92), (0, 91)]
    world = mark(*locs[4], color="steel")
    skills = {}
    names = []
    for i, color in enumerate(colors):
        x, y = locs[i]
        world += mark(x, y, 56, colors[(i + 1) % count])
        world += piece(color, (x, y, 18), 43, 36, color)
        names.append(color)
    for i, (x, y) in enumerate(locs):
        if i < count or i == 4:
            skills[f"lift_{i}"] = lift(x, y, 18)
            skills[f"land_{i}"] = drop(x, y, 18)
    ref = ["lift_0", "land_4"]
    for i in range(1, count):
        ref += [f"lift_{i}", f"land_{i - 1}"]

    def grade(d):
        return all(near(d, color, [*locs[(i - 1) % count], 18]) for i, color in enumerate(colors))

    return (
        (
            f"Reorder the front row from {colors} to {colors[1:] + colors[:1]} left to right. "
            "Bays are numbered from 0. Bay 4 behind the row is empty and must finish empty. "
            "lift_I picks one pallet at bay I. land_I lowers it into an empty bay. "
            "The jaws cannot hold two pallets."
        ),
        world,
        skills,
        ref + ["lift_4", f"land_{count - 1}"],
        names,
        grade,
        2 * (count + 1),
    )


def build(slug, seed, level):
    if slug not in TASKS or level not in (1, 2, 3):
        raise ValueError("Invalid assembly or level")
    factory = dict(zip(TASKS, (_bridge, _lift, _cantilever, _pin, _pallet), strict=True))[slug]
    prompt, world, skills, ref, names, grade, budget = factory(
        Random(f"{slug}:{seed}:{level}"), level
    )

    def observe(data):
        return {name: (xyz(data, name).round(1) + 0.0).tolist() for name in names}

    # Seating two teeth at an angle can excite a finger transient at 2 ms.
    # Resolve the contact at 1 ms and check convergence again at 0.5 ms.
    substeps = 2 if slug == "twin-pin" else 1
    return Design(prompt, world, skills, ref, observe, grade, budget, substeps=substeps)
