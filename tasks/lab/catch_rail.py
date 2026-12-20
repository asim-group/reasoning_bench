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
