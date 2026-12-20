"""Use a test lift to place a free bearing under a beam for a prescribed load split."""

from random import Random

import numpy as np

from .assembly import box, drop, lift, near, xyz
from .ballast_bridge import _deck, _weigh_before_moving, reactions
from .core import Design


def _rig(x, y, height, width):
    # Each steel bearing is 38 mm long and 2 mm high.
    h = height / 2
    pedestal = box(x, y, h - 1, 16, 48, height - 2, "slate")
    pedestal += box(x, y, height - 1, width, 38, 2, "steel")
    steel = 0.0006 * width
    pier = box(0, 0, -1, 40, 44, height - 2, "teal", round(0.115 - steel, 6))
    pier += box(0, 0, h - 1, width, 38, 2, "steel", round(steel, 6))
    world = (
        f'<body name="pedestal">{pedestal}</body>'
        f'<body name="pier" pos=".158 -.077 {h / 1000:g}"><freejoint/>{pier}</body>'
    )
    # The ruler is printed on the bench, outside the pier footprint.
    world += box(x, y - 33, 0.05, 214, 12, 0.1, "load_scale", paint=True)
    for i in range(-20, 21):
        length = 10 if i == 0 else (7 if i % 2 == 0 else 4)
        world += box(x + i * 5, y - 28 - length / 2, 0.15, 0.8, length, 0.08, "slate", paint=True)
    return world


def _transfer(seed):
    """Two goals for each group of four visually identical beams."""
    block, variant = divmod(seed - 4, 8)
    group, mirror = divmod(block, 2)
    rng = Random(f"share-transfer-{group}")
    low, high = 0.30, 0.35
    offset = rng.choice((-1, 1)) * rng.choice((65, 68, 71))
    if mirror:
        offset *= -1
    base = rng.choice((95, 100, 105))
    short = rng.uniform(68.5, 70.0)
    long = rng.uniform(87.0, 88.8)
    if group:
        # Vary the distance distribution and both goals beyond the first
        # calibration set. Keep even the shorter high-load span reachable.
        low = rng.randint(28, 34) / 100
        high = round(low + rng.choice((0.035, 0.04, 0.045)), 3)
        short = rng.uniform(58.5 * high / low, 71.8)
        long = rng.uniform(short + 16.8, 88.8)
    fraction = (low, high)[variant // 4]
    # First pair holds the first moment constant. Swap which total weight
    # needs the longer span in the second pair. This defeats a mass threshold.
    heavy, light = [round(abs(offset) * base / (low * d)) for d in (short, long)]
    small = round(light * low * short / abs(offset), 1)
    large = round(heavy * low * long / abs(offset), 1)
    pairs = [[(base, heavy), (base, light)], [(small, light), (large, heavy)]]
    for pair in pairs:
        rng.shuffle(pair)
    end_g, mass = pairs[(variant % 4) // 2][variant % 2]
    return (
        rng.choice((-12, 0, 12)),
        rng.choice((66, 78, 90)),
        rng.choice((36, 40, 44)),
        fraction,
        offset,
        end_g,
        round(mass - 90 - end_g, 1),
    )


def _layout(seed, level):
    if level == 3 and seed >= 4:
        return _transfer(seed)
    pair, parity = divmod(seed, 2)
    rng = Random(f"share-{pair}-{level}")
    fraction = rng.choice((30, 31, 32, 33, 34)) / 100
    sign = rng.choice((-1, 1))
    # One shared off-axis insert per pair. A central insert changes the
    # center of mass without changing the first moment about the handle.
    offset = sign * rng.choice((65, 68, 71))
    end_g = rng.choice((90, 95, 100))
    near_span = rng.uniform(59, 61)
    far_span = rng.uniform(85, 87)
    span = (near_span, far_span)[parity ^ rng.randrange(2)]
    center_g = round(abs(offset) * end_g / (fraction * span)) - 90 - end_g
    return (
        rng.choice((-12, 0, 12)),
        rng.choice((66, 78, 90)),
        rng.choice((36, 40, 44)),
        fraction,
        offset,
        end_g,
        center_g,
    )


def result(row):
    """Evaluator-only load split. Never normalize by just the two supports on a miss."""
    _, _, _, fraction, _, end_g, center_g = _layout(row["seed"], row["level"])
    force = sum(
        pair["force_n"]
        for pair in row["support_loads"]["vertical_contacts_n"]
        if pair["part"] == "beam" and pair["support"] == "pier"
    )
    weight = (90 + end_g + center_g) * 9.81 / 1000
    percent = 100 * force / weight
    return {
        "seed": row["seed"],
        "target_percent": round(100 * fraction, 2),
        "pier_force_n": force,
        "beam_weight_n": round(weight, 6),
        "load_percent": round(percent, 3),
        "error_pp": round(percent - 100 * fraction, 3),
    }


def build(slug, seed, level):
    if (
        slug != "load-share"
        or type(seed) is not int
        or seed < 0
        or type(level) is not int
        or level not in (1, 2, 3)
    ):
        raise ValueError("Invalid task, seed or level")
    x, y, height, target, offset, end_g, center_g = _layout(seed, level)
    home = (x, -77, 36)
    transfer = level == 3 and seed >= 4
    width = 0.8 if transfer else 2
    world = _deck(*home[:2], offset, end_g, center_g) + _rig(x, y, height, width)
    error = (0.02, 0.015, 0.012)[level - 1]
    center_tol = (1.5, 1.3, 1.2)[level - 1]
    alignment = 1.5
    if transfer:
        error, center_tol, alignment = 0.008, 0.7, 1.0
    skills = {
        "lift_beam": lift(*home),
        "replace_beam": drop(*home),
        "lift_pier": lift(158, -77, height / 2),
        "place_left": drop(x - 73, y, height / 2),
        "place_right": drop(x + 73, y, height / 2),
        "span": drop(x, y, height + 36),
    }
    prompt = (
        f"Place the sealed 190 x 36 x 18 mm deck level along X with its center "
        f"at ({x}, {y}, {height + 9}) mm, within {center_tol:g} mm on each axis. "
        f"The movable teal pier must carry {100 * target:g}% of the deck weight "
        f"within {100 * error:g} percentage points. The fixed pedestal at ({x}, {y}) mm "
        "must carry the rest. The deck has hidden ballast. Before moving the pier more than "
        "2 mm on any axis, fully suspend the deck with both fingers for 100 ms "
        "at center Z >= 20 mm. The 40 mm wide amber grip is 27 mm above the deck center. "
        f"Both supports are {height} mm tall with {width:g} mm wide steel bearing strips. "
        f"Place the pier center anywhere 55 to 90 mm left or right of the pedestal, "
        f"within 3 mm of Y = {y} mm. Ruler ticks are 5 mm apart. Keep both pieces "
        f"aligned within {alignment:g} degrees of their initial orientation."
    )

    def observe(d):
        return {k: (xyz(d, k).round(1) + 0.0).tolist() for k in ("beam", "pier")}

    def grade(d):
        px = xyz(d, "pier")[0]
        if (
            not near(d, "beam", (x, y, height + 9), center_tol)
            or not 55 <= abs(px - x) <= 90
            or not near(d, "pier", (px, y, height / 2), 3)
            or any(
                np.trace(d.body(k).xmat.reshape(3, 3)) < 1 + 2 * np.cos(np.deg2rad(alignment))
                for k in ("pier", "beam")
            )
        ):
            return False
        loads = reactions(d)
        weight = -d.model.opt.gravity[2] * d.model.body("beam").mass[0]
        return (
            abs(sum(loads.values()) / weight - 1) < 0.01
            and abs(loads["pier"] / weight - target) <= error
        )

    # Only the private reachability witness receives the computed bearing coordinate.
    distance = offset * end_g / ((90 + end_g + center_g) * target)
    placement = "place_left" if distance < 0 else "place_right"
    private = dict(skills)
    private[placement] = drop(x + distance, y, height / 2)
    return Design(
        prompt,
        world,
        skills,
        ["lift_beam", "replace_beam", "lift_pier", placement, "lift_beam", "span"],
        observe,
        grade,
        6,
        assets=(
            '<material name="bridge_alloy" rgba=".115 .17 .205 1" specular=".66" shininess=".54"/>'
            '<material name="load_scale" rgba=".88 .85 .76 1" specular=".25"/>'
        ),
        reference_skills=private,
        contact_rule=_weigh_before_moving,
        template_hint=(
            "waypoint_xyz_mm gives intended tool positions for the numeric templates. "
            "The two pier placements are calibration points. You can adjust any joint "
            "vector to place the pier at a continuous position."
        ),
        precision_load_cell=transfer,
    )
