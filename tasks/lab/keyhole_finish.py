"""Exterior hardware for the keyhole jig, independent of the two gate layouts."""

from .assembly import box, mm


def _disc(a, b, radius, material):
    """A visual detail that adds no mass or contact surface."""
    return (
        f'<geom type="cylinder" fromto="{mm(*a, *b)}" size="{mm(radius)}" '
        f'material="{material}" mass="0" contype="0" conaffinity="0"/>'
    )


def fixture():
    """Fixed pillar seats and cut edges, outside the usable flange passage."""
    parts = ""
    for sign in (-1, 1):
        x = sign * 96
        for y in (-29, 167):
            # Each post seats in a ferrule against a thin insulating washer.
            for z, inward in ((8, 1), (72, -1)):
                parts += box(x, y, z + inward * 0.5, 16, 18, 1, "rubber", paint=True)
                parts += box(x, y, z + inward * 3.5, 15.8, 17.8, 5, "steel", paint=True)
                parts += box(x, y, z + inward * 6.4, 14.6, 16.6, 0.8, "key_base", paint=True)

        # Thin exposed metal on the perimeter of both anodized plates.
        for z in (5.8, 73.2):
            parts += box(0, 69 + sign * 107.04, z, 207, 0.08, 1.1, "key_gate", paint=True)
            parts += box(sign * 104.04, 69, z, 0.08, 213, 1.1, "key_gate", paint=True)
    return f'<body name="pillar_seats">{parts}</body>'


def grip():
    """Shaft socket and retaining screw on the faces clear of the jaws."""
    parts = _disc((0, 0, 82), (0, 0, 84), 10, "steel")
    for side in (-1, 1):
        # A low transverse screw secures the handle to the stem.
        for inner, outer, radius, finish in (
            (15, 15.25, 3.25, "rubber"),
            (15.25, 15.7, 2.7, "steel"),
        ):
            parts += _disc((0, side * inner, 96), (0, side * outer, 96), radius, finish)
        parts += box(0, side * 15.74, 96, 3.7, 0.08, 0.8, "key_base", paint=True)
        parts += box(0, side * 15.04, 89, 38, 0.08, 0.38, "key_base", paint=True)
    return parts
