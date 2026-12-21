"""Captive two-lug bayonet with a spring underneath the sliding spindle."""

from math import cos, degrees, radians, sin
from random import Random

from .assembly import box, mm
from .core import Design

CAMERAS = {
    "top": {"pos": "0 -.16 .52", "xyaxes": "1 0 0 0 .80857 .58840", "fovy": "24"},
    "side": {"pos": "0 -.31 .27", "xyaxes": "1 0 0 0 .35735 .93397", "fovy": "29"},
}


def sector(name, degrees_, radius, depth, width, z, height, finish):
    a = radians(degrees_)
    return (
        f'<geom name="{name}" type="box" pos="{mm(radius * cos(a), 150 + radius * sin(a), z)}" '
        f'euler="0 0 {a:.12g}" size="{mm(depth / 2, width / 2, height / 2)}" '
        f'material="{finish}" contype="1" conaffinity="2"/>'
    )


def housing(side, turn, other=None, *, stepped=False, gallery=False):
    # The base is bolted down. The bore lies at r < 11 mm. The captive
    # spindle's stroke limits represent the stops inside this sleeve.
    parts = [box(0, 150, 4, 126, 126, 8, "slate")]
    for x in (-52, 52):
        for y in (98, 202):
            parts.extend(
                [
                    f'<geom type="cylinder" size=".0055 .001" pos="{mm(x, y, 9)}" material="steel" contype="1" conaffinity="2"/>',
                    f'<geom type="cylinder" size=".002 .0001" pos="{mm(x, y, 10.05)}" material="slate" contype="0" conaffinity="0"/>',
                ]
            )
    # The bearing is hidden inside the fixed lower housing. The top face
    # remains below the sleeve at full compression.
    for i in range(24):
        parts.append(sector(f"pedestal{i}", 15 * i, 30.5, 39, 13.3, 30, 44, "steel"))
    first, last = (turn, turn) if other is None else sorted((turn, other))
    for j in (0, 1):
        # The upper support arcs leave sight lines to the two lugs.
        for i in range(9 + max(0, (last - 45 + 7) // 8)):
            parts.append(
                sector(
                    f"support{j}_{i}", 180 * j + side * (-10 + 8 * i), 46, 8, 7.05, 76, 48, "slate"
                )
            )
        # Arc segments overlap slightly. All pieces are fixed to the housing.
        for i in range(0 if gallery else (first - 17) // 4):
            parts.append(
                sector(f"bridge{j}_{i}", 180 * j + side * (11 + 4 * i), 36, 12, 3, 94, 10, "brass")
            )
        if other is not None:
            parts.append(
                sector(f"divider{j}", 180 * j + side * (first + 10), 36, 12, 3, 94, 10, "brass")
            )
        # Keep collision ordering, damping and friction identical across the pair.
        for angle in sorted({first, last}):
            name, finish = ("pocket", "teal") if angle == turn else ("decoy", "steel")
            deep = stepped and angle == other
            if deep:
                name = "deep"
            for i in range(4):
                parts.append(
                    sector(
                        f"{name}{j}_{i}",
                        180 * j + side * (angle - 6 + 4 * i),
                        36,
                        12,
                        3,
                        95.5 if deep else 97.5,
                        9 if deep else 5,
                        finish,
                    )
                )
        parts.append(sector(f"wrong{j}", 180 * j - side * 10, 36, 12, 3, 89, 22, "red"))
        parts.append(sector(f"end{j}", 180 * j + side * (last + 10), 36, 12, 3, 89, 22, "slate"))
    return "".join(parts)


def spindle(stiffness=180, *, springref=".014"):
    # 150 g total. The radial pin extends from the hub to the spherical
    # end of each exposed lug. These contact shapes are also visible.
    return f"""
    <body name="plug" pos="0 .15 .096">
      <joint name="press" type="slide" axis="0 0 1" limited="true" range="-.014 0"
             stiffness="{stiffness}" springref="{springref}" damping="2.4" solreflimit=".003 1"/>
      <joint name="turn" type="hinge" axis="0 0 1" damping=".0004" frictionloss=".0008"/>
      <geom name="hub" type="cylinder" size=".018 .028" mass=".048" material="steel" contype="2" conaffinity="3"/>
      <geom name="handle" type="box" pos="0 0 .047" size=".014 .018 .019" mass=".078" material="amber" contype="2" conaffinity="3"/>
      <geom name="shaft" type="cylinder" pos="0 0 -.049" size=".010 .021" mass=".008" material="slate" contype="2" conaffinity="3"/>
      <geom name="lug0" type="capsule" fromto=".018 0 0 .035 0 0" size=".0035" mass=".008" material="steel" contype="2" conaffinity="3"/>
      <geom name="lug1" type="capsule" fromto="-.018 0 0 -.035 0 0" size=".0035" mass=".008" material="steel" contype="2" conaffinity="3"/>
    </body>"""


def layout(seed, level):
    if type(seed) is not int or seed < 0 or level not in (1, 2, 3):
        raise ValueError("Invalid bayonet fixture")
    pair, member = divmod(seed, 2)
    if seed >= 32:
        group = (seed - 32) // 4
        rng = Random(f"bayonet-choice-v1:{group}")
        side = (1, -1)[(pair % 2) ^ rng.getrandbits(1)]
        first = (29, 33, 37)[group % 3]
        turn = first + 20 * (member ^ rng.getrandbits(1))
        return side, turn, rng.randint(160, 220)
    rng = Random(f"bayonet-v1:{pair}")
    side = (1, -1)[member ^ (rng.getrandbits(1) if pair else 0)]
    if pair < 4:
        return side, 45, (180, 165, 210, 195)[pair]
    # Each block of six pairs samples every insertion angle once.
    angles = [33, 37, 41, 49, 53, 57]
    Random(f"bayonet-arc-v1:{(pair - 4) // 6}").shuffle(angles)
    return side, angles[(pair - 4) % 6], rng.randint(160, 220)


def build(seed, level):
    if type(seed) is int and seed >= 64:
        from .bayonet_load import build_load

        return build_load(seed, level)
    side, turn, k = layout(seed, level)
    other = (turn + 20 if turn < 40 else turn - 20) if seed >= 32 else None
    tolerance = (3, 2.5, 2)[level - 1]

    def observe(d):
        return {
            "press_mm": round(-1000 * float(d.qpos[0]), 3),
            "yaw_deg": round(degrees(d.qpos[1]), 4),
        }

    def grade(d):
        return bool(
            abs(d.qpos[0] + 0.0045) < 0.00025
            and abs(degrees(d.qpos[1]) - side * turn) < tolerance
            and abs(d.qvel[0]) < 0.001
            and abs(d.qvel[1]) < 0.075
            and d.qpos[-2:].sum() >= 0.045
        )

    prompt = (
        "Seat both silver pins beneath the teal pockets, release and withdraw the hand. "
        "Only touch the orange tab, centred at (0,150,143) mm, size 28 by 36 by 38 mm. "
        "The captive plug slides down under spring load and rotates about its vertical axis. "
        "The two pin centres start 96 mm above the table and sweep a 35 mm radius. "
        "Each pin is 7 mm across. The underside of the brass lip is at 89 mm. "
        "There is 14 mm of vertical travel. Read the angle and direction from the first oblique view. "
        "The turn is between 33 and 57 degrees. The pins start along X. "
        "Hitting either red stop ends the attempt. Let the spring seat both pins. "
        f"Stay within {tolerance} degrees of the pocket centres for 250 ms, "
        "with jaws open at least 45 mm and the tool tip above 180 mm."
    )
    if other is not None:
        prompt = prompt.replace("33 and 57", "29 and 57") + (
            " There are two pairs of recesses. Only the teal pair is correct. "
            "Loading either silver recess ends the attempt."
        )
    return Design(
        prompt,
        housing(side, turn, other) + spindle(k),
        {},
        [],
        observe,
        grade,
        16,
        cameras=CAMERAS,
        substeps=8,
        settle_ms=50,
        coupled_jaws=True,
    )
