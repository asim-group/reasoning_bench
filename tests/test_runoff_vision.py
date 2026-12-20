"""Public RGB tests for the Runoff Marble Maze controller."""

import unittest
from itertools import pairwise, product

import numpy as np

from examples.runoff_marble import Policy, separate
from examples.see_marble import red


def reset_view():
    """An open board with a horizontal and a vertical displaced warning frame."""
    rgb = np.full((640, 640, 3), 205, dtype=np.uint8)
    for x, y in product((103, 537), repeat=2):
        rgb[y - 3 : y + 3, x - 3 : x + 3] = [180, 130, 45]
    rgb[135:161, 479:505] = [10, 168, 92]
    rgb[482:502, 138:158] = [160, 50, 6]
    for x, y, w, h in ((406, 492, 32, 26), (148, 371, 26, 32)):
        rgb[y - h : y + h, x - w : x + w] = [242, 26, 22]
        rgb[y - h + 3 : y + h - 3, x - w + 3 : x + w - 3] = [135, 110, 82]
    return rgb


class RunoffVisionTests(unittest.TestCase):
    def test_orange_survives_red_removal(self):
        image = reset_view()
        original = image.copy()
        clean, rims = separate(image)
        np.testing.assert_array_equal(original, image)
        self.assertTrue(rims[492, 375])
        self.assertFalse(rims[492, 148])
        self.assertEqual(red(clean).sum(), 400)

    def test_approaches_remain_open_with_only_public_observations(self):
        policy = Policy()
        obs = {"rgb": reset_view(), "proprio": [0.0] * 7, "grasped": False}
        self.assertEqual(policy.act(obs), [1, 1, -1, -1, 0])
        self.assertEqual(policy.apertures, {(4, 0), (0, 2)})
        self.assertIn((0, 1), policy.graph)
        self.assertIn((3, 0), policy.graph)
        self.assertNotIn((4, 0), policy.graph[3, 0])
        self.assertNotIn((0, 2), policy.graph[0, 1])
        obs["proprio"][2] = 0.064
        obs["grasped"] = True
        self.assertEqual(len(policy.act(obs)), 5)
        np.testing.assert_allclose(policy.position, [-0.09, -0.09], atol=0.0005)

    def test_extra_braking_waypoint_before_visible_drop(self):
        path = [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (3, 1),
            (3, 2),
            (3, 3),
            (3, 4),
            (3, 5),
            (4, 5),
            (5, 5),
        ]
        policy = Policy()
        policy.graph = {a: [b] for a, b in pairwise(path)}
        policy.covers = set()
        policy.apertures = set()
        self.assertTrue(policy.replan((0, 0)))
        self.assertEqual(policy.points[0], (3, 0))
        policy.apertures = {(4, 0)}
        self.assertTrue(policy.replan((0, 0)))
        self.assertEqual(policy.points[:2], [(2, 0), (3, 0)])

    def test_blind_crossing_only_when_visible_approach_is_blocked(self):
        policy = Policy()
        policy.covers = {(4, 4), (5, 4)}
        start, sink = (3, 4), (5, 5)
        policy.graph = {
            start: [(4, 4), (3, 5)],
            (3, 5): [(4, 5)],
            (4, 5): [sink],
            (4, 4): [start],
            (5, 4): [sink],
        }
        self.assertEqual(policy.route(start), [start, (3, 5), (4, 5), sink])
        policy.graph[start].remove((3, 5))
        self.assertEqual(policy.route(start), [start, (4, 4), (5, 4), sink])
        self.assertEqual(policy.graph[4, 4], [start])
