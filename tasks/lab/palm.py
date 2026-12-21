"""Fit the Panda palm's contact surface to the three bundled visual meshes."""

from functools import cache
from itertools import pairwise
from xml.etree import ElementTree as ET

import numpy as np

from reasoning_bench.meshes import mesh_assets
from reasoning_bench.presets import PRESETS

PROFILE = "segmented-v1"
# Cuts in the original hand link's local Y and Z coordinates, in millimeters.
# Keep the cable separate so its convex hull cannot bridge the side recess.
LAYERS = (
    ("hand", (-70, -42, -23, 23, 42, 70), (7, 15, 23)),
    ("hand_alloy", (-25, 25), (8, 17)),
    ("hand_graphite", (), ()),
)


def validate(profile, task, seed):
    from .catalog import TASKS
    from .gimbal import PLANAR_START

    if profile != PROFILE or (
        task not in TASKS and not (task == "scale-transfer" and seed >= PLANAR_START)
    ):
        raise ValueError(
            f"--palm-profile {PROFILE} requires a core Panda lab task or Planar Scale Transfer (seeds >= 144)"
        )


def _triangles(data):
    """Read the vertices of a bundled binary STL, converting meters to mm."""
    facet = np.dtype([("normal", "<3f4"), ("vertices", "<f4", (3, 3)), ("tag", "<u2")])
    count = int.from_bytes(data[80:84], "little")
    if not count or len(data) != 84 + count * facet.itemsize:
        raise ValueError("Invalid Panda hand mesh")
    return np.frombuffer(data, dtype=facet, offset=84)["vertices"].astype(float) * 1000


def _vertices(triangles, ys, zs):
    """Collect all corners of the facets clipped to the Y/Z grid."""
    start = triangles.reshape(-1, 3)
    end = np.roll(triangles, -1, axis=1).reshape(-1, 3)
    points = [start]
    for axis, cuts in ((1, ys), (2, zs)):
        for cut in cuts:
            crossing = (start[:, axis] - cut) * (end[:, axis] - cut) < 0
            a = start[crossing]
            edge = end[crossing] - a
            points.append(a + edge * ((cut - a[:, axis]) / edge[:, axis])[:, None])

    # A grid line can pierce a triangle without crossing any edge inside the cell.
    # Solve for its two barycentric coordinates in the Y/Z projection.
    a, b, c = triangles.transpose(1, 0, 2)
    u, v = b - a, c - a
    det = u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]
    valid = abs(det) > 1e-14
    a, u, v, det = a[valid], u[valid], v[valid], det[valid]
    for y in ys:
        for z in zs:
            dy, dz = y - a[:, 1], z - a[:, 2]
            s = (dy * v[:, 2] - dz * v[:, 1]) / det
            t = (u[:, 1] * dz - u[:, 2] * dy) / det
            inside = (s >= 0) & (t >= 0) & (s + t <= 1)
            points.append(a[inside] + s[inside, None] * u[inside] + t[inside, None] * v[inside])
    return np.unique(np.vstack(points).round(6), axis=0)


@cache
def pieces():
    """Generate the convex mesh inputs once. Preserve URDF mass and inertia."""
    assets = mesh_assets(PRESETS["panda"])
    result = []
    for name, ys, zs in LAYERS:
        points = _vertices(_triangles(assets[name + ".stl"]), ys, zs)
        for left, right in pairwise((-np.inf, *ys, np.inf)):
            strip = points[(points[:, 1] >= left) & (points[:, 1] <= right)]
            for low, high in pairwise((-np.inf, *zs, np.inf)):
                part = strip[(strip[:, 2] >= low) & (strip[:, 2] <= high)]
                if len(part) < 4 or np.linalg.matrix_rank(part - part[0]) < 3:
                    continue
                # Overlap by one micrometer on each side so float conversion
                # cannot open a crack along a plane shared by adjacent hulls.
                for axis, lo, hi in ((1, left, right), (2, low, high)):
                    part[part[:, axis] == lo, axis] -= 0.001
                    part[part[:, axis] == hi, axis] += 0.001
                result.append(" ".join(f"{n:.9f}" for n in part.ravel() / 1000))
    if len(result) != 34:
        raise ValueError("Unexpected Panda palm decomposition")
    return tuple(result)


def apply(root):
    """Replace only the invisible palm collider. Keep the two jaws intact."""
    body = root.find(".//body[@name='hand']")
    original = body.find("geom[@mesh='collision_hand']")
    body.remove(original)
    for i, coords in enumerate(pieces()):
        name = f"palm_segment_{i}"
        ET.SubElement(root.find("asset"), "mesh", name=name, vertex=coords, inertia="convex")
        ET.SubElement(body, "geom", {**original.attrib, "mesh": name})
