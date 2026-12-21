"""Visual hardware and two calibrated lenses for the passive pendulum rig.

All dimensions passed to the geometry helpers are millimetres. Nothing here
adds mass, a collision pair or a sensor to the two moving bodies.
"""

from random import Random

from .assembly import box, mm

# Reuse the rail fixture's brushed steel, anodized blue, rubber and enamel
# finishes in Cycles. The same surfaces have fixed MuJoCo reflectances.
ASSETS = """
<material name="catch_rail" rgba=".65 .70 .745 1" specular=".64" shininess=".49"/>
<material name="catch_cup" rgba=".045 .32 .64 1" specular=".49" shininess=".43"/>
<material name="catch_latch" rgba=".905 .335 .07 1" specular=".21"/>
<material name="catch_shoe" rgba=".85 .6 .195 1" specular=".67" shininess=".51"/>
<material name="catch_index" rgba=".93 .895 .755 1" specular=".16"/>
<material name="catch_stop" rgba=".085 .097 .12 1" specular=".13"/>
<material name="catch_finish" rgba=".87 .068 .04 1" specular=".19"/>
"""

CAMERAS = {
    # The oblique camera resolves front and rear jaw clearance.
    "top": {"pos": ".15 -.52 .62", "xyaxes": ".67 .15 0 -.07725 .34505 .4714", "fovy": "37"},
    # Look along Y, normal to the swing plane. Both the ruler face and the
    # tip stripe are at Y = 106 mm to within the thickness of the paint.
    "side": {"pos": "0 -.750 .102", "xyaxes": "1 0 0 0 0 1", "fovy": "31.5"},
}


def shifted(seed):
    """Whether the seed uses the paired camera registration challenge."""
    return 64 <= seed < 96


def cameras(seed):
    """Translate each camera mount once per pair in the registration block.

    World-space shifts, in mm, include a small depth change. The two
    renderers thus share the same parallax, focal length and principal point.
    No offset depends on the ballast or on motion after reset.
    """
    if not shifted(seed):
        return CAMERAS
    pair = (seed - 64) // 2
    mounts = {}
    for name, spec in CAMERAS.items():
        rng = Random(f"pendulum-registration-v1:{name}:{pair}")
        dx = rng.choice((-1, 1)) * rng.uniform(1.2, 3.3)
        offset = (dx, rng.uniform(-1.2, 1.2), rng.uniform(-1.8, 1.8))
        origin = map(float, spec["pos"].split())
        position = mm(*(1000 * p + delta for p, delta in zip(origin, offset, strict=True)))
        mounts[name] = {**spec, "pos": position}
    return mounts


def _plate(x, y, z, width, length, height, finish):
    return box(x, y, z, width, length, height, finish, paint=True)


def _round(start, end, radius, finish, *, guide=False):
    return (
        f'<geom type="cylinder" fromto="{mm(*start, *end)}" size="{mm(radius)}" '
        f'material="{finish}" mass="0" contype="0" conaffinity="{16 if guide else 0}"/>'
    )


def _bolt(x, y, z, radius):
    """Flush cap with a dark drive on a face pointing toward the camera."""
    return _round((x, y, z), (x, y - 0.6, z), radius, "steel") + _round(
        (x, y - 0.6, z), (x, y - 0.68, z), 0.43 * radius, "catch_stop"
    )


def fixed(target_mm):
    """Pair of guide rods, bolted end cheeks and the front measuring rule."""
    # A thin enamelled steel guard spans the backs of both posts. The
    # carriage ends at Y=173 and its underside clears the guard by 2 mm.
    parts = box(0, 175, 48, 426, 2, 96, "catch_index")
    parts += _plate(0, 173.94, 94.5, 385, 0.12, 3, "catch_rail")
    parts += _plate(0, 173.94, 3, 385, 0.12, 6, "slate")
    for x in (-184, 184):
        for z in (12, 85):
            parts += _bolt(x, 174, z, 2.8)
    # The guide rods can contact the Panda (type 16). The prismatic joint
    # represents the two internal bushings passing over these same rods.
    for y in (146, 160):
        parts += _round((-193, y, 110), (193, y, 110), 3, "catch_rail", guide=True)
    for s in (-1, 1):
        x = s * 204
        # The feet meet the physical posts at Y=126. The bar's front-to-back
        # extent is Y=106..122, so these cheeks remain behind its sweep.
        parts += box(x, 116.25, 9.5, 22, 19.5, 19, "catch_rail")
        parts += box(x, 125.3, 70, 19, 1.4, 101, "catch_rail")
        parts += _plate(x, 124.55, 62, 10, 0.1, 55, "slate")
        for z in (26, 111):
            parts += _bolt(x, 124.6, z, 3.3)
        parts += _bolt(x, 106.5, 10, 3.1)
        for y in (146, 160):
            parts += _round((x + 11 * s, y, 110), (x + 12 * s, y, 110), 5, "catch_rail")
            parts += _round((x + 12 * s, y, 110), (x + 12.2 * s, y, 110), 3, "catch_stop")

    # The lowest possible corner of the 84 × 24 mm bob is 25.15 mm above
    # the table. The scale and both feet terminate at 19 mm.
    parts += box(0, 116.25, 9.5, 386, 19.5, 19, "catch_stop")
    parts += _plate(0, 106.27, 10, 386, 0.46, 15, "catch_index")
    for x in range(-190, 191, 5):
        if abs(x - target_mm) < 3.2:
            continue
        height = 13 if x % 50 == 0 else 8 if x % 10 == 0 else 4
        parts += _plate(x, 106, 17.5 - height / 2, 1.25, 0.08, height, "catch_stop")
    # The dark border separates the turquoise enamel from the bright rule
    # and preserves the exact 5 mm width on both exposed faces.
    parts += _plate(target_mm, 105.97, 10, 8, 0.14, 17, "catch_stop")
    parts += _plate(target_mm, 105.85, 10, 5, 0.1, 15, "teal")
    parts += _plate(target_mm, 105.75, 10, 1.25, 0.1, 15, "catch_index")
    parts += _plate(target_mm, 116.25, 19.05, 8, 19.5, 0.1, "catch_stop")
    parts += _plate(target_mm, 116.25, 19.15, 5, 19.5, 0.1, "teal")
    parts += _plate(target_mm, 116.25, 19.25, 1.25, 19.5, 0.1, "catch_index")
    return parts


def carriage():
    """Flush retaining screws and the end face of the rubber-covered handle."""
    parts = ""
    for s in (-1, 1):
        parts += _bolt(18 * s, -23, 0, 3)
        parts += _plate(9 * s, -18.05, 33, 1.1, 0.1, 31, "catch_stop")
    parts += _plate(0, 0, 54.1, 24, 31, 0.2, "catch_stop")
    parts += _plate(0, 0, 54.25, 1.5, 27, 0.1, "catch_index")
    return parts


def pendulum():
    """Rotating pivot cap and a 12 mm red end band with a narrow ivory centre."""
    parts = _round((0, -8, 0), (0, -8.7, 0), 7.5, "catch_stop")
    parts += _bolt(0, -8.7, 0, 5.9)
    parts += _plate(0, -8.05, -71.5, 24, 0.1, 1, "catch_stop")
    parts += _plate(0, -8.05, -78, 24, 0.1, 12, "catch_finish")
    parts += _plate(0, -8.15, -78, 1.5, 0.1, 12, "catch_index")
    for s in (-1, 1):
        parts += _plate(12.05 * s, 0, -78, 0.1, 16, 12, "catch_finish")
    return parts
