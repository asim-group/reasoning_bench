"""Six tabletop experiments driven by friction, collisions and gravity.

Fixtures and tool waypoints use millimetres. Each moving item has six free
degrees of freedom. Decals and small trim pieces add no contact or inertia.
"""

from itertools import pairwise
from math import atan2, degrees, hypot, radians
from random import Random

import numpy as np

from .core import Design

TASKS = {
    "shuffleboard": ("Shuffleboard", "Infer sliding friction and time a release"),
    "relay-impact": ("Impact Relay", "Transfer momentum under a protective cover"),
    "elbow-route": ("Offset Gates", "Route a slider through staggered openings"),
    "rack-sort": ("Sliding Rack", "Plan a spatial permutation using one vacant station"),
    "slot-turn": ("Slot Turn", "Use a fence to rotate and feed a skewed billet"),
    "domino-fork": ("Domino Fork", "Predict separate cascades and preserve fragile branches"),
}


def _metres(values):
    return " ".join(f"{n / 1000:.7g}" for n in values)


def _geom(material, pos, half, *, mass=0, friction=0.45, solid=False, yaw=0):
    shape = "cylinder" if len(half) == 2 else "box"
    if mass:
        contact = (
            f'mass="{mass}" contype="2" conaffinity="3" priority="2" '
            f'friction="{friction} .0005 .00001"'
        )
    else:
        contact = 'mass="0" ' + (
            'contype="1" conaffinity="2"' if solid else 'contype="0" conaffinity="0"'
        )
    return (
        f'<geom type="{shape}" material="{material}" pos="{_metres(pos)}" '
        f'size="{_metres(half)}" euler="0 0 {yaw}" {contact}/>'
    )


def _loose(name, pos, contents, yaw=0):
    return (
        f'<body name="{name}" pos="{_metres(pos)}" euler="0 0 {yaw}"><freejoint/>{contents}</body>'
    )


def _post(x, y, half_x, half_y, height=25):
    """Bolted anodized fence with visible cap and countersinks."""
    rim = _geom("slate", (x, y, height / 2), (half_x, half_y, height / 2), solid=True)
    along = half_x > half_y
    offset = max(half_x, half_y) - 6
    for s in (-offset, offset):
        x1, y1 = (x + s, y) if along else (x, y + s)
        rim += _geom("steel", (x1, y1, height + 0.08), (2, 0.08))
        rim += _geom("rubber", (x1, y1, height + 0.2), (1, 0.11))
    return rim


def _xy(data, name):
    return np.round(data.body(name).xpos[:2] * 1000, 1).tolist()


def _landed(data, name, x, y, radius, half_h=12):
    body = data.body(name)
    a, b, c = body.xpos * 1000
    return (
        hypot(a - x, b - y) < radius
        and abs(c - half_h) < 0.6
        and body.xmat[8] > 0.995
        and np.linalg.norm(body.cvel[3:]) < 0.008
        and np.linalg.norm(body.cvel[:3]) < 0.2
    )


def _sweep(start, end, *, ms=800, z=14, lead=None):
    """Descend vertically behind a loose object. Execute one stroke, then clear it."""
    path = [(*start, 104, 0, 1150), (*start, z, 0, 580)]
    if lead is not None:
        path.extend([(*lead, z, 0, 400), (*lead, z, 0, 200)])
    path.extend([(*end, z, 0, ms), (*end, 104, 0, 750)])
    return path


def _puck(name, x, y, color, friction, mass=0.08):
    core = _geom(color, (0, 0, 0), (20, 12), mass=mass, friction=friction)
    trim = (
        _geom("steel", (0, 0, -6), (20.12, 1))
        + _geom("steel", (0, 0, 12.08), (17, 0.08))
        + _geom(color, (0, 0, 12.2), (15.6, 0.06))
        + _geom("ivory", (0, 0, 12.29), (3, 0.04))
    )
    return _loose(name, (x, y, 12), core + trim)


def _lane(y, target, radius, coverage=False, *, center_radius=3):
    track = "".join(_post(-5, y + sign * 44, 208, 3, 31 if coverage else 12) for sign in (-1, 1))
    track += _geom("ivory", (0, y, 0.02), (200, 34, 0.02))
    for k in range(-19, 20):
        for s in (-1, 1):
            track += _geom("slate", (k * 10, y + s * 30, 0.07), (0.4, 4 if k % 5 == 0 else 2, 0.02))
    if target is not None:
        track += _geom("teal", (target, y, 0.08), (radius, 0.04))
        track += _geom("ivory", (target, y, 0.14), (radius - 2, 0.03))
        track += _geom("teal", (target, y, 0.18), (center_radius, 0.02))
        # Print extensions in the margins so a puck can't hide its aiming mark.
        for sign in (-1, 1):
            track += _geom("teal", (target, y + sign * 29, 0.26), (1.5, 9, 0.04))
            for edge in (-1, 1):
                track += _geom(
                    "teal", (target + edge * radius, y + sign * 37, 0.22), (0.7, 3, 0.04)
                )
            track += _geom("teal", (target, y + sign * 37, 0.14), (radius, 1.5, 0.04))
    return track


def _shuffle(rng, level):
    # Keep target distribution independent of the hidden wax.
    mu = rng.choice((0.12, 0.16))
    # Nominal stopping marks for this finite-bandwidth Panda stroke. The reference
    # uses an offline calibration. Each landing is evaluated from the free body.
    calibration = {0.12: (360, 410, 440), 0.16: (320, 360, 400)}
    index = rng.randrange(3)
    duration = calibration[mu][index]
    target = (86, 56, 36)[index] + rng.randint(-2, 2)
    radius = (23, 17, 12)[level - 1]
    y = -62
    world = _lane(y, target, radius) + _puck("slider", -108, y, "blue", mu)
    lanes = {"blue": y}
    if level > 1:
        lanes["brass"] = 62
        world += _lane(62, None, 0) + _puck("witness", -108, 62, "brass", mu)
    actions = {}
    for color, cy in lanes.items():
        for ms in range(320, 461, 10):
            actions[f"{color}_{ms}"] = _sweep((-184, cy), (-43.15, cy), lead=(-143.15, cy), ms=ms)
    hint = (
        f"The coefficient of sliding friction is {mu}."
        if level == 1
        else "The brass test slider shares the blue slider's wax (coefficient either 0.12 or "
        "0.16). You may try it once before launching blue. Read its final position."
    )
    prompt = (
        f"Stop the blue slider's center within {radius} mm of the ring at "
        f"({target}, {y}) mm. {hint} Each name gives color and duration in ms for "
        "a 100 mm eastward push. Shorter is faster. After leaving the fingers, "
        "the slider coasts. A launched slider is out of the tool's reach."
    )

    def observe(data):
        obs = {"blue_mm": _xy(data, "slider"), "target_mm": [target, y], "radius_mm": radius}
        if level > 1:
            obs["brass_mm"] = _xy(data, "witness")
        return obs

    return Design(
        prompt,
        world,
        actions,
        (["brass_360"] if level > 1 else []) + [f"blue_{duration}"],
        observe,
        lambda d: _landed(d, "slider", target, y, radius),
        1 if level == 1 else 2,
    )


def _relay_puck(name, x, color, friction, mass):
    # A thin rubber bumper projects 1.2 mm from the sides. The grip and
    # puck-to-puck impacts then load a narrow band near the centre of mass,
    # rather than alternating between the top and bottom edges of a cylinder.
    # Treat the bumper as part of the specified payload mass and approximate
    # inertia by the cylindrical core. Contact compliance is a model estimate.
    body = _geom(color, (0, 0, 0), (18.8, 12), mass=mass, friction=friction)
    body += (
        f'<geom name="{name}_bumper" type="cylinder" size=".020 .001" material="rubber" '
        'contype="2" conaffinity="3" priority="3" mass="0" friction=".16 .0005 .00001" '
        'solref=".0018 .85" solimp=".10 .98 .00025"/>'
    )
    body += _geom("steel", (0, 0, -6), (18.85, 1))
    body += _geom("steel", (0, 0, 12.08), (17, 0.08))
    body += _geom(color, (0, 0, 12.2), (15.6, 0.06))
    body += _geom("ivory", (0, 0, 12.29), (3, 0.04))
    return _loose(name, (x, 0, 12), body)


def _relay(rng, level):
    # The transparent cover has collision thickness. It prevents a direct push on
    # the receiver while leaving a 31 mm passage for the two 24 mm pucks.
    mu = rng.choice((0.12, 0.16))
    calibration = {0.12: {240: 75, 280: 56, 320: 33}, 0.16: {240: 60, 260: 45, 320: 25}}
    ms = rng.choice(list(calibration[mu]))
    target = calibration[mu][ms]
    radius = (18, 14, 11)[level - 1]
    world = _lane(0, target, radius, coverage=True)
    world += _relay_puck("striker", -125, "amber", mu, 0.08)
    world += _relay_puck("receiver", 6, "blue", mu, 0.06)
    world += _geom("guard", (91, 0, 33), (96, 47, 2), solid=True)
    world += _geom("red", (20, 0, 0.39), (1.5, 40, 0.04))
    actions = {
        f"strike_{t}": _sweep((-184, 0), (-80.15, 0), lead=(-160.15, 0), ms=t)
        for t in range(220, 381, 20)
    }
    prompt = (
        f"Send the blue 60 g receiver into the ring at ({target},0) mm beneath "
        f"the transparent guard (center tolerance {radius} mm). Stop the amber "
        "80 g striker center before the red line at x=20 mm. Strike once. "
        "The number gives the duration in ms of the same 80 mm eastward push. "
        f"Shorter is faster. Both pucks have sliding friction {mu}."
    )

    def grade(d):
        x = d.body("striker").xpos[0] * 1000
        return (
            _landed(d, "receiver", target, 0, radius) and x < 20 and _landed(d, "striker", x, 0, 14)
        )

    def observe(d):
        return {
            "amber_mm": _xy(d, "striker"),
            "blue_mm": _xy(d, "receiver"),
            "target_mm": [target, 0],
            "radius_mm": radius,
        }

    return Design(
        prompt,
        world,
        actions,
        [f"strike_{ms}"],
        observe,
        grade,
        1,
        assets='<material name="guard" rgba=".55 .84 .95 .19" specular=".82"/>',
        substeps=4,
    )


def _tile(color, x, y):
    # 34 mm square with a flush inset on top and two headed pins.
    parts = _geom(color, (0, 0, 0), (17, 17, 11), mass=0.075)
    parts += _geom("steel", (0, 0, 11.06), (13, 13, 0.06))
    parts += _geom(color, (0, 0, 11.15), (12, 12, 0.04))
    for sign in (-1, 1):
        parts += _geom("slate", (sign * 9, sign * 9, 11.24), (1.6, 0.05))
    return _loose(color, (x, y, 11), parts)


def _site(color, x, y):
    return (
        _geom("slate", (x, y, 0.03), (25, 25, 0.03))
        + _geom(color, (x, y, 0.09), (24, 24, 0.03))
        + _geom("ivory", (x, y, 0.15), (19, 19, 0.03))
    )


def _push(first, second):
    x, y = first
    u, v = second
    east = int(np.sign(u - x))
    north = int(np.sign(v - y))
    # Finger width differs between axes. Approach from outside the tile.
    return _sweep((x - 40 * east, y - 34 * north), (u - 32.2 * east, v - 25.75 * north), ms=920)


def _grid(xs, ys):
    return {f"{'ABC'[i]}{j + 1}": (x, y) for i, x in enumerate(xs) for j, y in enumerate(ys)}


def _rack(rng, level):
    goals = ["blue", "teal", "amber", "red", "slate", ""]
    sites = _grid((-96, 0, 96), (-45, 45))
    # Start on a uniformly sampled reachable board of known shortest depth.
    cells = list(sites)
    moves = {}
    for a, (x, y) in sites.items():
        moves[a] = [b for b, (u, v) in sites.items() if abs(x - u) + abs(y - v) in (90, 96)]
    actions = {f"{a}_{b}": _push(sites[a], sites[b]) for a in cells for b in moves[a]}
    done = tuple(goals)
    frontier = {done: []}
    seen = {done}
    length = (3, 5, 8)[level - 1]
    for _ in range(length):
        pending = {}
        for state, path in frontier.items():
            hole = state.index("")
            a = cells[hole]
            for b in moves[a]:
                next_state = list(state)
                j = cells.index(b)
                next_state[j], next_state[hole] = "", state[j]
                successor = tuple(next_state)
                if successor not in seen:
                    pending[successor] = [f"{a}_{b}", *path]
                    seen.add(successor)
        frontier = pending
    state = rng.choice(list(frontier))
    world = ""
    for cell, color, occupant in zip(cells, goals, state, strict=True):
        world += _site(color or "ivory", *sites[cell])
        if occupant:
            world += _tile(occupant, *sites[cell])
    for y in (-45, 45):
        for x in (-48, 48):
            world += _geom("slate", (x, y, 0.03), (20, 0.55, 0.03))
    for x in (-96, 0, 96):
        world += _geom("slate", (x, 0, 0.03), (0.55, 16, 0.03))
    targets = dict(zip(goals[:-1], cells[:-1], strict=True))
    prompt = (
        "Match all five square tiles to their colored station outlines. "
        "A_B pushes a tile from station A to the adjacent station B. Move one "
        "tile into the sole vacancy. Letters run left to right, numbers bottom to top. "
        "Keep centers within 9 mm of their marks. Pushing into an occupied "
        "station can knock other tiles out of reach."
    )

    def observe(data):
        return {
            "station_mm": sites,
            "goal_station": targets,
            "tile_mm": {name: _xy(data, name) for name in targets},
        }

    def grade(data):
        return all(_landed(data, name, *sites[site], 9, 11) for name, site in targets.items())

    return Design(prompt, world, actions, frontier[state], observe, grade, length + 1)


def _elbow(rng, level):
    first = rng.choice((1, 3))
    second = first if level == 1 else 4 - first
    sites = _grid((-130, 0, 130), (-66, 0, 66))
    width = (60, 52, 44)[level - 1]
    start, goal = rng.choice((("A2", "C2"), ("C2", "A2")))
    world = _tile("blue", *sites[start])
    for cell in sites:
        world += _site("teal" if cell == goal else "steel", *sites[cell])
    actions = {}
    for x, opening in ((-65, first), (65, second)):
        middle = sites[f"B{opening}"][1]
        for lo, hi in ((-114, middle - width / 2), (middle + width / 2, 114)):
            world += _post(x, (lo + hi) / 2, 4, (hi - lo) / 2)
    for a in sites:
        x, y = sites[a]
        for b in sites:
            u, v = sites[b]
            vertical = x == u and abs(y - v) == 66
            row = first if x + u < 0 else second
            horizontal = abs(x - u) == 130 and y == v == sites[f"B{row}"][1]
            if vertical or horizontal:
                actions[f"{a}_{b}"] = _push(sites[a], sites[b])
    route = ["A2", f"A{first}", f"B{first}"]
    if first != second:
        route += ["B2", f"B{second}"]
    route += [f"C{second}", "C2"]
    if start == "C2":
        route.reverse()
    plan = [f"{a}_{b}" for a, b in pairwise(route)]
    prompt = (
        f"Push the blue tile through both {width} mm gates to the teal station {goal}. "
        "Keep its center within 9 mm of the destination. Each stroke is named "
        "source_destination and moves along one straight grid edge. "
        "Letters increase rightward, numbers upward. The tile is 34 mm wide."
    )

    def observe(data):
        return {
            "station_mm": sites,
            "blue_mm": _xy(data, "blue"),
            "goal": goal,
            "openings_mm": [[-65, sites[f"B{first}"][1]], [65, sites[f"B{second}"][1]]],
        }

    return Design(
        prompt,
        world,
        actions,
        plan,
        observe,
        lambda d: _landed(d, "blue", *sites[goal], 9, 11),
        len(plan) + 1,
    )


def _domino(rng, level):
    # A stroke starts in the empty gap between two independent branches.
    count = 3 + level
    ys = ((0,), (-48, 48), (-88, 0, 88))[level - 1]
    world = ""
    plan, goals, actions = [], {}, {}
    lines = {}
    for row, y in enumerate(ys):
        lane = "ABC"[row]
        desired = rng.choice(("left", "right"))
        origin = rng.randint(-9, 9)
        spacing = rng.randint(17, 19)
        lines[lane] = [origin, y]
        for sign, direction in ((-1, "left"), (1, "right")):
            key = f"{lane}_{direction}"
            is_target = direction == desired
            goals[key] = "teal" if is_target else "red"
            if is_target:
                plan.append(key)
            actions[key] = _sweep((origin, y), (origin + sign * 39, y), ms=560, z=23)
            for i in range(count):
                x = origin + sign * (37 + i * spacing)
                color = goals[key] if i == count - 1 else "ivory"
                block = _geom(color, (0, 0, 0), (4, 14, 15.5), mass=0.018, friction=0.71)
                for side in (-1, 1):
                    block += _geom("slate", (side * 4.08, 0, 0), (0.08, 13, 0.55))
                    for dz in (-8, 8):
                        block += _geom("brass", (side * 4.12, 0, dz), (0.12, 2.4, 2.4))
                world += _loose(key + str(i), (x, y, 15.5), block)
            world += _geom(goals[key], (x, y, 0.04), (16, 28, 0.04))
    prompt = (
        "Topple each teal endpoint by starting its cascade at the middle gap. "
        "Leave the entire red-ended branch of each row standing. "
        "Letters increase from the front row toward the back (+Y). "
        "A_left sweeps the fingers left from row A's central gap. "
        "A successful cascade tips every piece by at least 45 degrees."
    )

    def upright(d, key, i):
        return float(d.body(key + str(i)).xmat[8])

    def observe(d):
        return {
            "gap_mm": lines,
            "endpoints_mm": {
                color: sorted(
                    _xy(d, key + str(count - 1)) for key, value in goals.items() if value == color
                )
                for color in ("teal", "red")
            },
            "fallen_counts": {
                k: sum(upright(d, k, i) < 0.707 for i in range(count)) for k in goals
            },
            "pieces_per_branch": count,
        }

    def grade(d):
        return all(
            (upright(d, key, i) < 0.707 if color == "teal" else upright(d, key, i) > 0.99)
            for key, color in goals.items()
            for i in range(count)
        )

    return Design(prompt, world, actions, plan, observe, grade, len(plan))


def _slot(rng, level):
    sx, sy = rng.choice((-1, 1)), rng.choice((-1, 1))
    angle = rng.choice((-1, 1)) * rng.randint(15 + 4 * level, 22 + 5 * level)
    half_web = (34, 38, 41)[level - 1]
    depth = rng.choice((70, 95, 120))
    x, y = sx * depth, sy * 64
    tolerance = (12, 10, 8)[level - 1]
    world = _post(0, 84, 201, 4) + _post(0, -84, 201, 4) + _post(sx * 93, 0, 96, half_web)
    body = _geom("amber", (0, 0, 0), (46, 16, 11), mass=0.125)
    body += _geom("slate", (0, 0, 11.06), (38, 1, 0.06))
    for sign in (-1, 1):
        body += _geom("steel", (38 * sign, 0, 11.15), (4, 0.15))
        body += _geom("rubber", (38 * sign, 0, 11.34), (1.8, 0.04))
    world += _loose("billet", (-sx * 85, 0, 11), body, radians(angle))
    for sign in (-1, 1):
        for stop in (70, 95, 120):
            world += _geom("ivory", (sx * stop, sign * 64, 0.05), (0.5, 14, 0.05))
    world += _geom("teal", (x, y, 0.15), (tolerance, 15, 0.05))
    world += _geom("ivory", (x, y, 0.24), (0.7, 15, 0.04))
    actions = {}
    for side, sign in (("north", 1), ("south", -1)):
        actions[f"press_{side}"] = _sweep((-sx * 85, -sign * 59), (-sx * 85, sign * 38.8), ms=1130)
        for travel in (70, 95, 120):
            actions[f"feed_{side}_{travel}"] = _sweep(
                (-sx * 172, sign * 64), (sx * (travel - 61.2), sign * 64), ms=1530
            )
    # Interpolating Panda angles bows the tip toward -Y. On the south side,
    # a straight-up target can pinch and lift the billet against the fence.
    # Back off by 12 mm during lift and angle the feed away from that fence.
    joint_skills = actions.copy()
    joint_skills["press_south"] = [
        *actions["press_south"][:-1],
        (-sx * 85, -26.8, 104, 0, 750),
    ]
    for travel in (70, 95, 120):
        joint_skills[f"feed_south_{travel}"] = _sweep(
            (-sx * 160, -54), (sx * (travel - 61.2), -60), ms=1530
        )
    prompt = (
        f"Align the amber 92 × 32 mm billet horizontally and feed it into the "
        f"{80 - half_web} mm slot with the teal stripe. Park its center within "
        f"{tolerance} mm of ({x},{y}) mm with yaw within 3 degrees of horizontal. "
        "North is +Y. A press sweeps across the loading bay toward one guide. "
        "A feed sweeps along that slot. Its number is the intended center depth "
        "from x=0 for an aligned billet."
    )
    side = "north" if sy > 0 else "south"

    def yaw(d):
        r = d.body("billet").xmat
        return degrees(atan2(r[3], r[0])) % 180

    def observe(d):
        return {
            "billet_mm": _xy(d, "billet"),
            "yaw_deg": round((yaw(d) + 90) % 180 - 90, 2),
            "target_mm": [x, y],
        }

    def grade(d):
        return _landed(d, "billet", x, y, tolerance, 11) and min(yaw(d), 180 - yaw(d)) < 3

    return Design(
        prompt,
        world,
        actions,
        [f"press_{side}", f"feed_{side}_{depth}"],
        observe,
        grade,
        3,
        joint_skills=joint_skills,
    )


FINE_CONTACT = {"elbow-route", "rack-sort", "slot-turn"}


def build(slug, seed, level):
    if slug not in TASKS or level not in (1, 2, 3):
        raise ValueError("Unknown sliding task or difficulty")
    rng = Random(seed)
    factory = {
        "shuffleboard": _shuffle,
        "relay-impact": _relay,
        "elbow-route": _elbow,
        "rack-sort": _rack,
        "slot-turn": _slot,
        "domino-fork": _domino,
    }
    design = factory[slug](rng, level)
    if slug in FINE_CONTACT:
        # A coarse step resolves final poses but misses intermittent sliding contact.
        design.substeps = 4
    return design
