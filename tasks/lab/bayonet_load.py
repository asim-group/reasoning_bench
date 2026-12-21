"""Select the seating depth that gives a specified sustained axial reaction."""

from math import degrees
from random import Random
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .bayonet import CAMERAS, housing, sector, spindle
from .core import Design

PROFILE = "bayonet-load-v1"
TARGET = 1.86
WINDOW = 0.15
CARTRIDGE = 224
GUIDE_LIMIT = 288
AXIAL_LIMIT = 12.0
YAW_LIMIT = 0.42
GUIDE_WINDOW_MS = 20


def condition(seed):
    if seed < 32:
        return "single"
    if seed < 64:
        return "marked"
    if seed < 88:
        return "load"
    if seed < 96:
        return "fragile"
    if seed < 128:
        return "interlock"
    if seed < 160:
        return "ledge"
    if seed < CARTRIDGE:
        return "grip"
    return "cartridge" if seed < GUIDE_LIMIT else "guide-limit"


def _insert(seed):
    # Repeat the same 64 physical cartridges under the handling specification.
    return seed if seed < GUIDE_LIMIT else seed - (GUIDE_LIMIT - CARTRIDGE)


def _layout(seed):
    if seed >= CARTRIDGE:
        # Groups of four vary only the inserts. Cross spring and pad in 16.
        group, member = divmod(_insert(seed) - CARTRIDGE, 16)
        return 128 + group * 8 + member % 8
    # Each new pair repeats one ledge fixture with two contact materials.
    return seed if seed < 160 else 128 + (seed - 160) // 2


def pad_friction(seed):
    if seed < 160:
        return None
    if seed >= CARTRIDGE:
        return (0.7, 1.1)[(_insert(seed) - CARTRIDGE) // 8 % 2]
    swap = Random(f"pad-order:{seed // 2}").getrandbits(1)
    return (0.7, 1.1)[(seed % 2) ^ swap]


def pattern(seed):
    """Cross two independent mechanical obstructions with both spring rates."""
    if seed >= CARTRIDGE:
        seed = _insert(seed)
        first = (seed // 2 % 2) ^ Random(f"guide:{seed // 4}").getrandbits(1)
        second = (seed % 2) ^ Random(f"insert:{seed // 2}").getrandbits(1)
        return first + 2 * second
    group, member = divmod(_layout(seed) - 96, 8)
    order = [0, 1, 2, 3]
    Random(f"gate-order:{group}").shuffle(order)
    return order[member % 4]


def gallery(side, code, *, ledge=False):
    parts = []
    for j in (0, 1):

        def part(name, a, *args, j=j):
            return sector(name, 180 * j + side * a, *args)

        # A continuous guard covers the gap between the spindle and outer wall.
        for i in range(20 if ledge else 17):
            parts.append(part(f"cap{j}_{i}", -57 + 6 * i, 35.5, 29, 5.5, 101.35, 2.7, "slate"))
            if ledge:
                parts.append(part(f"seal{j}_{i}", -57 + 6 * i, 20.05, 4, 2.4, 101.2, 3, "slate"))
                parts.append(part(f"base{j}_{i}", -57 + 6 * i, 23.6, 11.1, 3.3, 65, 26, "slate"))
        for i in range(6):
            parts.append(part(f"skirt{j}_{i}", -58 + 8 * i, 46, 8, 7.05, 76, 48, "slate"))
        for i in range(13 if ledge else 9):
            parts.append(part(f"cover{j}_{i}", 11 + 4 * i, 36, 12, 3, 98, 4, "brass"))
        for i, angle in enumerate((17, 44) if ledge else (11, 31)):
            if ledge:
                parts.append(part(f"ledge{j}_{i}", angle - 4.5, 36, 12, 4, 87.5, 0.8, "steel"))
            lo, hi = (52, 85.7) if code & (1 << i) else (88.2, 96)
            parts.append(part(f"gate{j}_{i}", angle, 36, 12, 2.4, (lo + hi) / 2, hi - lo, "slate"))
    return "".join(parts)


def fixture(seed):
    """Signed direction, teal and silver mark angles and spring rate."""
    if type(seed) is not int or seed < 64:
        raise ValueError("Expected a Bayonet load fixture")
    if seed >= 96:
        group, index = divmod(_layout(seed) - 96, 8)
        side = (-1, 1)[group // 2 % 2]
        shallow, deep = ((55, 75), (75, 55))[group % 2]
        if seed >= 128:
            shallow += 13
            deep += 13
        k = (238, 126)[(index // 4) ^ Random(f"gate-spring:{group}").getrandbits(1)]
        return side, shallow, deep, k
    group, index = divmod(seed - 64, 8)
    rng = Random(f"bayonet-load-v1:{group}")
    side = (1, -1)[(index // 4) ^ rng.getrandbits(1)]
    near = (29, 33, 37)[group % 3]
    shallow, deep = (near, near + 20)
    if (index // 2 % 2) ^ rng.getrandbits(1):
        shallow, deep = deep, shallow
    rate = (238, 126)[(index % 2) ^ rng.getrandbits(1)]
    return side, shallow, deep, rate


def cartridge(hardware, reversed_seats):
    """Retain solid seat blocks behind identical 5 mm witness plates.

    The keyed insert includes the second gate and the lower 4 mm of one
    seat. Use one collision box per sector to avoid a seam in the side wall.
    Only the common z=95..100 mm part of each seat is visible to the cameras.
    """
    root = ET.fromstring(f"<world>{hardware}</world>")
    internals = ET.Element("body", name="cartridge")
    for geom in list(root):
        name = geom.get("name", "")
        if name.startswith(("pocket", "deep")):
            deep = name.startswith("deep")
            teal = deep == reversed_seats
            mark = ET.Element("geom", geom.attrib.copy())
            mark.attrib.update(
                name=("teal" if teal else "silver") + name[-3:],
                material="teal" if teal else "steel",
                pos=geom.get("pos").rsplit(" ", 1)[0] + " .0975",
                size=".006 .0015 .0025",
                contype="0",
                conaffinity="0",
            )
            root.append(mark)
        elif not name.startswith("gate"):
            continue
        root.remove(geom)
        internals.append(geom)
    root.append(internals)
    return "".join(ET.tostring(child, encoding="unicode") for child in root)


def build_load(seed, level):
    if level not in (1, 2, 3):
        raise ValueError("Invalid Bayonet load level")
    side, shallow, deep, k = fixture(seed)
    keyed = seed >= CARTRIDGE
    reversed_seats = keyed and bool(pattern(seed) & 2)
    if reversed_seats:
        shallow, deep = deep, shallow
    tolerance = (1, 0.6, 0.4)[level - 1]

    def observe(d):
        return {
            "press_mm": round(-1000 * float(d.qpos[0]), 3),
            "yaw_deg": round(degrees(d.qpos[1]), 4),
        }

    def grade(d):
        # Either position is admissible. Only measured reactions decide whether
        # the load is correct. The evaluator never selects a seat from k.
        return bool(
            abs(d.qvel[0]) < 0.001
            and abs(d.qvel[1]) < 0.075
            and d.qpos[-2:].sum() >= 0.045
            and any(
                abs(d.qpos[0] + depth) < 0.00025
                and abs(degrees(d.qpos[1]) - side * angle) < tolerance
                for depth, angle in ((0.0045, shallow), (0.0085, deep))
            )
        )

    prompt = (
        f"Set the spring-loaded coupling to {TARGET:.2f} ± {WINDOW:.2f} N total vertical support "
        "across its two silver pins after withdrawal. Only touch the orange tab, centred at "
        "(0,150,143) mm, size 28 by 36 by 38 mm. Depress and rotate the plug. "
        "The net upward spring reaction at zero compression is 0.788 N after gravity. "
        "The hidden linear rate is 126 or 238 N/m. You may probe before turning. "
        "The 7 mm pins start along X at Z=96 mm and sweep a 35 mm radius. "
        "The brass lip underside is at 89 mm. Total downward travel is 14 mm. "
        "Read both angles from the oblique image. Teal seats at 4.5 mm compression, silver "
        "at 8.5 mm. Their centres are 20 degrees apart, each 29 to 57 degrees from X. "
        "The first loaded seat commits your choice. A red stop strike or changing seats ends "
        "the attempt. Let the spring lift both pins onto their seats. Clear the surrounding "
        "edges and withdraw with jaws open at least 45 mm and the tip above 180 mm. "
        "Pad forces are rounded to 0.1 N and impulses to 0.01 N s. "
        f"Hold within {tolerance} degrees for 250 ms."
    )
    gates = seed >= 96
    ledge = seed >= 128
    if gates:
        prompt = prompt.replace("29 to 57", "55 to 75").replace(
            "The brass lip underside is at 89 mm.",
            "Inside the covered guide a 96 mm ceiling spans the entry path. "
            "Two hidden obstructions lie at 11 and 31 degrees from the start in the seating direction. "
            "Each independently rises to Z=85.7 mm or hangs down to Z=88.2 mm. "
            "Sense the resistance, adjust height and pass both. A divider between seats reaches Z=89 mm.",
        )
    if ledge:
        prompt = prompt.replace("55 to 75", "68 to 88").replace("11 and 31", "17 and 44")
        prompt += " A 0.8 mm steel ledge at Z=87.5 mm precedes each obstruction by 4.5 degrees."
    if seed >= 160:
        prompt = prompt.replace(
            "The first loaded seat commits your choice.",
            "A normal reaction over 0.05 N on a flat seat underside commits your choice.",
        )
        prompt += " Both fingertips have the same unknown sliding friction coefficient, 0.7 or 1.1."
    if keyed:
        prompt = prompt.replace(
            "Teal seats at 4.5 mm compression, silver at 8.5 mm.",
            "The marks identify two ports with hidden undersides. One seats at 4.5 mm compression, "
            "the other at 8.5 mm. The second obstruction and a 4 mm extension under one port "
            "are parts of the same insert. If the second obstruction rises from the floor "
            "(pass high), teal seats at 8.5 mm. If it hangs from the roof (pass low), silver "
            "seats at 8.5 mm. The first obstruction is independent.",
        )
    if condition(seed) == "fragile":
        prompt += " Fragile seats. Keep the sum of vertical seat reactions below 6 N over every 5 ms window."
    if seed >= GUIDE_LIMIT:
        prompt += (
            " Protect the guide. For the combined reaction of both pins on gates, ledges and "
            f"the guide ceiling, keep every {GUIDE_WINDOW_MS} ms mean within "
            f"±{AXIAL_LIMIT:g} N along Z and ±{YAW_LIMIT:g} N m about the spindle. "
            "A hard push against a blocked path can exceed these limits."
        )
    world = housing(side, shallow, deep, stepped=True, gallery=gates) + spindle(
        k, springref=2.259 / k
    )
    if gates:
        world += gallery(side, pattern(seed), ledge=ledge)
    if keyed:
        world = cartridge(world, reversed_seats)
    return Design(
        prompt,
        world,
        {},
        [],
        observe,
        grade,
        20 if ledge else 16,
        cameras=(
            {**CAMERAS, "side": {"pos": "0 -.31 .44", "xyaxes": "1 0 0 0 .6 .8", "fovy": "25"}}
            if ledge
            else CAMERAS
        ),
        substeps=8,
        settle_ms=50,
        coupled_jaws=True,
        concealed_bodies=("cartridge",) if keyed else (),
        pad_friction=pad_friction(seed),
        sensor_profile=PROFILE,
    )


class LoadGauge:
    """Measure world-Z load carried by each recess, rejecting support at the edges."""

    def __init__(self, m, *, fragile=False):
        self.faces = {
            m.geom(f"{prefix}{i}_{j}").id: (name, i)
            for name, prefix in (("shallow", "pocket"), ("deep", "deep"))
            for i in range(2)
            for j in range(4)
        }
        self.choice = None
        self.wrench = np.zeros(6)
        self.peak = 0.0
        self.off_target = 0
        self.window = np.zeros(round(0.005 / m.opt.timestep)) if fragile else None
        self.peak_mean = 0.0
        self.samples = 0
        self.begin()

    def begin(self):
        self.vertical = [0.0, 0.0]
        self.edge = 0.0

    def contact(self, t, j, lug, fixture, i):
        c = t.data.contact[j]
        mj.mj_contactForce(t.model, t.data, j, self.wrench)
        face = self.faces.get(fixture)
        # MuJoCo reports the force on geom 1 in the contact frame.
        sign = 1 if c.geom[0] == lug else -1
        if face is None or face[1] != i or sign * c.frame[2] < 0.99999:
            self.edge += float(self.wrench[0])
            return
        if self.wrench[0] > 0.05:
            if self.choice is None:
                self.choice = face[0]
            elif self.choice != face[0]:
                t.error = t.error or "changed_seat"
        self.vertical[i] += sign * float(self.wrench[:3] @ c.frame.reshape(3, 3)[:, 2])

    def check(self, t):
        total = sum(self.vertical)
        self.peak = max(self.peak, total)
        if self.window is not None:
            self.window[self.samples % len(self.window)] = total
            self.samples += 1
            self.peak_mean = max(self.peak_mean, float(self.window.mean()))
            if self.peak_mean >= 6:
                t.error = t.error or "seat_overload"
        supported = min(self.vertical) > 0.05 and self.edge <= 0.02 and self.choice is not None
        if not supported:
            self.off_target = 0
            return False
        valid = abs(total - TARGET) <= WINDOW
        if not valid and t.success() and t.arm.tip(t.data)[2] >= 0.180:
            self.off_target += 1
            if self.off_target * t.dt >= 0.05:
                t.error = t.error or "load_miss"
        else:
            self.off_target = 0
        return valid

    def result(self):
        return {
            "first_seat": self.choice,
            "vertical_n": [round(f, 5) for f in self.vertical],
            "other_normal_n": round(self.edge, 5),
            "peak_vertical_n": round(self.peak, 5),
            **({"peak_5ms_n": round(self.peak_mean, 5)} if self.window is not None else {}),
        }
