"""Removable exterior covers for the two sections of the catch shroud."""

from .assembly import box, mm


def _fastener(x, y, sign):
    """A washer, steel cap and dark drive on a vertical face."""
    parts = ""
    for offset, radius, depth, material in (
        (1.2, 4, 0.6, "rubber"),
        (1.8, 3.2, 1.2, "steel"),
        (3.0, 1.4, 0.08, "catch_stop"),
    ):
        start = y + sign * offset
        end = y + sign * (offset + depth)
        parts += (
            f'<geom type="cylinder" fromto="{mm(x, start, 23, x, end, 23)}" '
            f'size="{mm(radius)}" material="{material}" mass="0" contype="0" conaffinity="0"/>'
        )
    return parts


def facade(y, port_x):
    """Return visual-only geometry in the chute body's millimetre coordinates."""
    parts = ""
    # Leave the dark backing visible between the entry and exit covers.
    joint = port_x + 18
    for sign in (-1, 1):
        face = y + sign * 76
        for left, right in ((43, joint - 0.8), (joint + 0.8, 211)):
            parts += box(
                (left + right) / 2,
                face + sign * 0.6,
                23,
                right - left,
                1.2,
                36,
                "catch_rail",
                paint=True,
            )
            for x in (left + 8, right - 8):
                parts += _fastener(x, face, sign)

        # A folded lower edge bears on two pads outside the sliding mechanism.
        parts += box(127, face + sign * 1.5, 4, 168, 3, 2, "steel", paint=True)
        for x in (56, 198):
            parts += box(x, face + sign * 1.5, 1.5, 24, 3, 3, "rubber", paint=True)
    return parts
