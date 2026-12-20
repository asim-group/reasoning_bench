"""Verify area and topology of the collision-only rail partition."""

import unittest
from itertools import chain
from xml.etree import ElementTree as ET

import numpy as np
from marble_maze.layout import pair
from marble_maze.precision import PRECISION_SUITES
from marble_maze.rails import disjoint
from marble_maze.runoff import runoff_pair
from marble_maze.scene import WALL_HEIGHT, slot_walls, walls, xml


def coverage(boxes):
    """Every boundary is a grid line. Counting entire tiles is exact here."""
    centers, radii = np.array(list(boxes)).transpose(1, 0, 2)
    np.testing.assert_allclose(centers[:, 2], WALL_HEIGHT / 2)
    np.testing.assert_allclose(radii[:, 2], WALL_HEIGHT / 2)
    edges = np.hstack((centers[:, :2] - radii[:, :2], centers[:, :2] + radii[:, :2])) * 2000
    np.testing.assert_allclose(edges, np.rint(edges), rtol=0, atol=1e-9)
    counts = np.zeros((438, 438), dtype=int)
    for x0, y0, x1, y1 in np.rint(edges).astype(int) + 219:
        if not (0 <= x0 < x1 <= 438 and 0 <= y0 < y1 <= 438):
            raise ValueError("Invalid rail box")
        counts[x0:x1, y0:y1] += 1
    return counts


class RailTests(unittest.TestCase):
    def test_partition_changes_only_collision_geometry_under_the_cover(self):
        def pieces(layout):
            root = ET.fromstring(xml(layout, occlusion="hard"))
            return {
                g.get("name"): g
                for g in root.findall(".//body[@name='carriage']/geom")
                if g.get("name")
            }

        for old, new in zip(pair(0, maze="precision"), runoff_pair(0), strict=True):
            originals = pieces(old)
            changed = pieces(new)
            for name, g in originals.items():
                if name.startswith(("wall_", "slot_", "cover_")):
                    self.assertEqual(
                        changed[name].attrib, {**g.attrib, "contype": "0", "conaffinity": "0"}
                    )
            proxies = [g for name, g in changed.items() if name.startswith("rail_")]
            self.assertTrue(proxies)
            for g in proxies:
                self.assertEqual((g.get("contype"), g.get("conaffinity")), ("1", "2"))
                self.assertEqual((g.get("group"), g.get("rgba")), ("5", "0 0 0 0"))
                self.assertIsNone(g.get("material"))

    def test_all_eighty_layouts_keep_the_exact_occupied_volume(self):
        for seed in (*PRECISION_SUITES["dev"], *PRECISION_SUITES["test"]):
            for layout in pair(seed, maze="precision"):
                wall = list(walls(layout.edges))
                slots = list(slot_walls(layout.slots))
                original = coverage(chain(wall, slots))
                partition = list(disjoint(iter(wall), iter(slots)))
                self.assertEqual(partition, list(disjoint(reversed(wall), reversed(slots))))
                self.assertGreater(original.max(), 1)
                np.testing.assert_array_equal(coverage(partition), original > 0)

    def test_overlapping_lips_and_corners_share_one_contact_surface(self):
        # The first Astra 0A strike hit wall_8 and slot_0 on the same face.
        layout = pair(0, maze="precision")[0]
        wall = list(walls(layout.edges))
        slots = list(slot_walls(layout.slots))
        before = coverage(chain(wall, slots))
        after = coverage(disjoint(wall, slots))
        self.assertEqual(before[75, 75], 2)
        self.assertEqual(after[75, 75], 1)
        for corner in (0, -1):
            for opposite in (0, -1):
                self.assertEqual(before[corner, opposite], 2)
                self.assertEqual(after[corner, opposite], 1)
