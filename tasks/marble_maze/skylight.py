"""Offset soft light at the original 960 px Escapement inspection lens."""

import numpy as np

from . import inspection


def _rays():
    # Represent a 176 × 160 mm ellipse at an axial distance of 800 mm
    # using directional lights. Project its shadow away from the camera axis.
    # Opposite sample pairs keep the centre fixed at (-28, 154.4, 800) mm.
    ring = np.arange(12)
    phase = ring * np.pi * (3 - np.sqrt(5))
    radius = np.sqrt((ring + 0.5) / len(ring))
    offsets = radius[:, None] * np.column_stack(
        (0.088 * np.cos(phase), 0.080 * np.sin(phase), np.zeros_like(phase))
    )
    return (0.035, -0.193, -1.0) + np.vstack((offsets, -offsets)) / 0.80


_RAYS = _rays()


def image(trial):
    """Expose the fixed overhead camera with 24 deterministic light directions."""
    return inspection.image(trial, rays=_RAYS)
