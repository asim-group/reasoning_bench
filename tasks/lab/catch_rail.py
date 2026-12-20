"""Paired spring returns, enclosed guides and passive brake shoes for Moving Catch."""

from itertools import pairwise
from math import dist

from .assembly import box, mm


def _bolt(x, y, z, radius=2):
    return (
        f'<geom type="cylinder" size="{mm(radius, 0.32)}" pos="{mm(x, y, z + 0.32)}" '
        'material="steel" mass="0" contype="0" conaffinity="0"/>'
        + box(x, y, z + 0.68, radius * 1.35, 0.55, 0.08, "catch_stop", paint=True)
    )


def _eye(name, x, y, z):
    return f'<site name="{name}" pos="{mm(x, y, z)}" size=".0001" rgba="0 0 0 0"/>'


def shoe():
    """Split the original envelope into a rubber bumper and a metal cap."""
    parts = box(0, 0, 14.4, 14, 15, 12.2, "catch_stop", 0.069)
    parts += box(0, 0, 21.25, 14, 15, 1.5, "catch_rail", 0.011)
    parts += box(0, 0, 22.07, 2.5, 14, 0.14, "catch_shoe", paint=True)
    for sign in (-1, 1):
        parts += _bolt(3.8 * sign, 0, 22, 1.6)
    return parts


def chute(y, *, high_contrast=False, port=None):
    """Split the exit lip so the thin shaft can ride out under the handle."""
    # The 32 mm foot fits through a single 36 mm square opening. The liner
    # puts the top of the foot at Z=38, below the Z=43 underside of the lid.
    x_port = 74 if port is None else port
    left, right = x_port - 18, x_port + 18
    parts = box((42 + left) / 2, y, 46, left - 42, 36, 6, "catch_stop")
    for sign in (-1, 1):
        parts += box(127, y + sign * 47, 46, 170, 58, 6, "catch_rail")
        parts += box(127, y + sign * 74, 21.5, 170, 4, 43, "catch_stop")
        parts += box((right + 212) / 2, y + sign * 14.5, 46, 212 - right, 7, 6, "catch_stop")
        for x in (49, 126, 205):
            parts += _bolt(x, y + sign * 73, 49, 2.45)
        parts += box(x_port, y + sign * 19, 49.05, 38, 2, 0.1, "catch_shoe", paint=True)
        if high_contrast:
            parts += box(right + 1, y + sign * 14.5, 49.05, 2, 7, 0.1, "catch_index", paint=True)
            midpoint, span = (126, 166) if port is None else (127, 168)
            parts += box(midpoint, y + sign * 51, 49.05, span, 12, 0.1, "catch_stop", paint=True)
        width = 1 if port is None else 2.5
        parts += box(x_port, y + sign * 34, 49.05, width, 22, 0.1, "catch_stop", paint=True)
        parts += box(58, y + sign * 61, 49.06, 3, 12, 0.12, "teal", paint=True)
        parts += box(114, y + sign * 61, 49.06, 3, 12, 0.12, "catch_finish", paint=True)
        for x in range(50, 211, 10):
            parts += box(
                x,
                y + sign * 51,
                49.16 if high_contrast else 49.05,
                1.5 if high_contrast else 0.6,
                9 if x % 50 == 0 else 4,
                0.1,
                "catch_index" if high_contrast else "catch_stop",
                paint=True,
            )
    parts += box(left - 1, y, 49.05, 2, 36, 0.1, "catch_shoe", paint=True)
    if port is not None:
        from .catch_finish import facade

        parts += facade(y, port)
    return f'<body name="chute">{parts}</body>'


def returns(y_center):
    """Build two independent tensile paths around fixed guides under the end caps."""
    track, moving, tendons = "", "", ""
    for sign, name in [(-1, "front"), (1, "rear")]:
        y = y_center + sign * 31
        # A low-profile return cassette fits underneath the travelling deck.
        track += box(50.5, y, 3.8, 401, 13, 7.6, "catch_stop")
        for dy in (-4.65, 4.65):
            track += box(50.5, y + dy, 8.05, 401, 3.2, 0.9, "catch_rail")
        track += box(242, y, 11.3, 16, 13, 7.4, "catch_rail")
        track += box(242, y, 15.05, 10, 9, 0.1, "catch_stop", paint=True)
        track += _bolt(242, y, 15.1, 2.6)
        track += _bolt(-142, y, 7.6, 2.1)
        # The shoe travels on the outer rail. Expose the guide slot and
        # bearing faces without changing the slide's mechanical clearance.
        guide = y_center + 48 * sign
        track += box(50.5, guide, 8.04, 370, 6, 0.08, "catch_stop", paint=True)
        track += box(50.5, guide, 8.1, 370, 2, 0.04, "catch_rail", paint=True)
        for x in (-26, 26):
            moving += _bolt(x, sign * 48, 22, 2.4)
        moving += box(34, sign * 31, 10.5, 8, 7, 3, "catch_shoe", paint=True)
        moving += _eye(f"pull_{name}", 38, sign * 31, 10.5)
        # The cable turns through a half circle and returns under the lid.
        # At parked X=-84 the moving end is at X=-46. Each spring supplies
        # half the requested force over the full 265 mm of carriage travel.
        path = [(242, 10.5), (244.1, 9.6), (245, 7.5), (244.1, 5.4), (242, 4.5), (-141, 4.5)]
        rest_mm = sum(dist(a, b) for a, b in pairwise([(-46, 10.5), *path])) - 450
        sites = f'<site site="pull_{name}"/>'
        for idx, (x, z) in enumerate(path):
            tag = f"return_{name}_{idx}"
            track += _eye(tag, x, y, z)
            sites += f'<site site="{tag}"/>'
        tendons += (
            f'<spatial name="spring_{name}" width=".0009" material="catch_shoe" '
            f'stiffness=".425" springlength="{rest_mm / 1000:.14f}">{sites}</spatial>'
        )
    return f'<body name="guides">{track}</body>', moving, tendons
