"""Balance a sealed eccentric beam on a fixed pedestal and one movable pier."""

from random import Random

import mujoco as mj
import numpy as np

from .assembly import box, drop, lift, mm, near, piece, xyz
from .core import Design


def sensor_readings(payload, *, precision=False):
    """Apply finite sensor resolution to the actor's copy, including past observations."""

    def rounded(key, value):
        if key == "jacobian_mm_rad_per_rad":
            return (np.round(value, 4) + 0.0).tolist()
        if isinstance(value, dict):
            return {k: rounded(k, v) for k, v in value.items()}
        if isinstance(value, list):
            return [rounded(key, elem) for elem in value]
        if type(value) is float:
            if key == "finger_contact_n":
                return round(value * 2) / 2 + 0.0
            if precision and key == "downward_n":
                return round(value * 50) / 50 + 0.0
            if precision and key == "moment_y_nm":
                return round(value * 5000) / 5000 + 0.0
            if key in ("normal_n", "normal_impulse_ns", "opening_mm", "downward_n"):
                return round(value, 1) + 0.0
            if key == "moment_y_nm":
                return round(value, 3) + 0.0
            return value + 0.0
        return value

    return rounded("", payload)


def _deck(x, y, offset, end_g, center_g):
    # 60 g hollow enclosure, 30 g grip and rigidly attached inserts. Inserts
    # contribute inertia only. Contacts occur on the wall of the enclosure.
    shell = box(0, 0, 0, 190, 36, 18, "bridge_alloy", 0.06)
    grip = box(0, 0, 27, 40, 30, 36, "amber", 0.03)
    depth = ".013" if center_g is not None else ".012"
    end_mass = f"{end_g / 1000:g}" if center_g is not None else ".075"
    insert = (
        f'<geom name="sealed_insert" type="box" pos="{mm(offset, 0, 0)}" size=".014 {depth} .007" '
        f'mass="{end_mass}" rgba="0 0 0 0" contype="0" conaffinity="0" group="3"/>'
    )
    if center_g is not None:
        insert += (
            '<geom name="sealed_core" type="box" size=".041 .015 .007" '
            f'mass="{center_g / 1000:g}" rgba="0 0 0 0" contype="0" conaffinity="0" group="3"/>'
        )
    trim = box(0, 0, 45, 37, 27, 0.2, "rubber", paint=True)
    for sign in (-1, 1):
        trim += box(sign * 84, 0, 9.02, 2, 36, 0.1, "steel", paint=True)
        for side in (-1, 1):
            trim += (
                f'<geom type="cylinder" size=".002 .00025" material="steel" mass="0" '
                f'pos="{mm(sign * 90, side * 12, 9.1)}" contype="0" conaffinity="0"/>'
            )
    return f'<body name="beam" pos="{mm(x, y, 9)}"><freejoint/>{shell}{grip}{insert}{trim}</body>'


def reactions(d, part="beam", names=("pedestal", "pier"), *, face=None):
    """Signed vertical support forces on a free part in world coordinates."""
    beam = d.body(part).id
    supports = {d.body(name).id: name for name in names}
    loads = dict.fromkeys(supports.values(), 0.0)
    f = np.zeros(6)
    material = d.model.material(face).id if face else None
    for i, c in enumerate(d.contact):
        a, b = d.model.geom_bodyid[c.geom]
        if a != beam and b != beam:
            continue
        if material is not None and d.model.geom_matid[c.geom[0 if a == beam else 1]] != material:
            continue
        other = a if b == beam else b
        if other in supports:
            mj.mj_contactForce(d.model, d, i, f)
            vertical = c.frame.reshape(3, 3)[:, 2] @ f[:3]
            loads[supports[other]] += vertical if b == beam else -vertical
    return loads


def _weigh_before_moving(model):
    """Require a continuous, two-pad test lift before the first pier move."""
    beam = model.body("beam").id
    pier = model.body("pier").id
    origin = model.body_pos[pier]
    pads = {model.geom("pad_left").id, model.geom("pad_right").id}
    beam_geoms = set(np.flatnonzero(model.geom_bodyid == beam))
    force = np.zeros(6)
    done = moved = False
    since = last = None

    def check(d):
        nonlocal done, moved, since, last
        if done or moved:
            return done
        if np.max(abs(d.xpos[pier] - origin)) > 0.002:
            moved = True
            return False
        if d.xpos[beam, 2] < 0.020:
            since = None
            return False
        touching = set()
        for i, c in enumerate(d.contact):
            a, b = c.geom
            if a not in beam_geoms and b not in beam_geoms:
                continue
            mj.mj_contactForce(model, d, i, force)
            if force[0] > 0.05:
                # A tilted beam still resting on a corner is a partial lift.
                touching.add(b if a in beam_geoms else a)
        if touching != pads:
            since = None
            return False
        if since is None or d.time - last > 1.5 * model.opt.timestep:
            since = d.time
        last = d.time
        done = d.time - since >= 0.1 - 1e-10
        return done

    return check


def _transfer(seed):
    """Vary weight and pitch moment independently of visible geometry."""
    group, variant = divmod(seed - 8, 4)
    rng = Random(f"eccentric-{group}")
    direction = rng.choice((-1, 1))
    # The first pair has equal first moments. Light and heavy beams each
    # occur once on either side of the pedestal in a complete quartet.
    cases = [[(75, 0), (75, 255)], [(25, 50), (185, 145)]]
    for pair in cases:
        rng.shuffle(pair)
    end_g, center_g = cases[variant // 2][variant % 2]
    return (
        rng.choice((-12, 0, 12)),
        rng.choice((66, 78, 90)),
        rng.choice((36, 40, 44)),
        rng.choice((59, 61, 63)),
        direction * rng.choice((22, 22, 23)),
        direction * rng.choice((73, 74, 75)),
        end_g,
        center_g,
    )


def build(slug, seed, level):
    if (
        slug != "ballast-bridge"
        or type(seed) is not int
        or seed < 0
        or type(level) is not int
        or level not in (1, 2, 3)
    ):
        raise ValueError("Invalid task, seed or level")
    pair, parity = divmod(seed, 2)
    rng = Random(f"ballast-{pair}-{level}")
    sign = 1 if parity ^ rng.randrange(2) else -1
    x, y = rng.choice((-12, 0, 12)), rng.choice((66, 78, 90))
    height = rng.choice((36, 40, 44))
    span = rng.choice((66, 72, 76))
    tol = (7, 5, 3)[level - 1]
    offset = sign * (76, 66, 56)[level - 1]
    end_g, center_g, shift, width = 75, None, 0, 16
    pedestal = "The fixed 16 mm wide pedestal"
    if level == 3 and seed >= 8:
        x, y, height, span, shift, offset, end_g, center_g = _transfer(seed)
        width = 8
        pedestal = (
            f"There may also be a central insert. Fully suspend the beam during the lift. "
            f"The fixed 8 mm wide pedestal "
            f"at X = {x + shift} mm"
        )
    home = (x, -77, 36)
    world = _deck(*home[:2], offset, end_g, center_g)
    pivot = x + shift
    world += (
        '<body name="pedestal">' + box(pivot, y, height / 2, width, 48, height, "slate") + "</body>"
    )
    start = (158, -77, height / 2)
    world += piece("pier", start, 44, height, "teal")
    skills = {
        "lift_beam": lift(*home),
        "replace_beam": drop(*home),
        "lift_pier": lift(*start),
        "span": drop(x, y, height + 36),
    }
    sites = {}
    for side, dx in (("left", -span), ("right", span)):
        sites[side] = (pivot + dx, y, height / 2)
        skills[f"place_{side}"] = drop(*sites[side])
        for width, length, z, color in ((46, 50, 0.05, "brass"), (41, 45, 0.2, "slate")):
            world += box(pivot + dx, y, z, width, length, 0.1, color, paint=True)
    prompt = (
        f"Balance the sealed 190 x 36 x 18 mm beam level along X with its deck centered "
        f"at ({x}, {y}, {height + 9}) mm. One end contains a hidden weight. "
        f"{pedestal} and the movable teal pier must each carry "
        f"at least 10% of the load. Center the pier at ({pivot - span}, {y}) or "
        f"({pivot + span}, {y}) mm. Both supports are {height} mm tall. "
        f"Placement tolerance is {tol} mm per axis. The amber grip is 40 mm wide "
        "and its center is 27 mm above the deck center. Keep the beam's initial orientation. "
        "Before moving the pier more than 2 mm on any axis, lift the beam with both "
        "fingertips and keep the deck center at Z >= 20 mm for at least 100 ms."
    )

    def observe(d):
        return {k: (xyz(d, k).round(1) + 0.0).tolist() for k in ("beam", "pier")}

    def grade(d):
        if (
            not near(d, "beam", (x, y, height + 9), tol)
            or d.body("beam").xmat[0] < 0.997
            or not any(near(d, "pier", pt, tol) for pt in sites.values())
        ):
            return False
        loads = reactions(d)
        weight = -d.model.opt.gravity[2] * d.model.body("beam").mass[0]
        return (
            min(loads.values()) >= 0.1 * weight
            and abs(sum(loads.values()) - weight) < 0.02 * weight
        )

    # Only the private reachability witness uses the mass distribution.
    center_mm = x + offset * end_g / (90 + end_g + (center_g or 0))
    placement = "place_left" if center_mm < pivot else "place_right"
    return Design(
        prompt,
        world,
        skills,
        ["lift_beam", "replace_beam", "lift_pier", placement, "lift_beam", "span"],
        observe,
        grade,
        6,
        assets='<material name="bridge_alloy" rgba=".115 .17 .205 1" specular=".66" shininess=".54"/>',
        contact_rule=_weigh_before_moving,
    )
