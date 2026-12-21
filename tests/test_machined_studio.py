"""Verify the opt-in rail and coupling geometry without requiring Blender on CI."""

import runpy
import sys
import unittest
from collections import Counter
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from lab import bayonet
from lab.cameras import snapshot
from lab.core import Trial
from lab.reversing_rail import build


class MachinedStudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        studio = Path(__file__).resolve().parents[1] / "tools" / "render_studio.py"
        # Only the version check and numeric mesh generator run outside Blender.
        with patch.dict(sys.modules, {n: Mock() for n in ("bmesh", "bpy", "mathutils")}):
            cls.studio = runpy.run_path(str(studio))

    def test_explicit_version_and_measured_envelope(self):
        enabled = self.studio["uses_machined_rail"]
        for seed in (0, 96, 128):
            with self.subTest(seed=seed), closing(Trial(build(seed, 3))) as trial:
                scene = snapshot(trial)
                scene.update(lighting="dock-window-v1", lens="rail-lens-v1")
                self.assertFalse(enabled(scene))
                scene["hardware"] = "rail-machined-v1"
                self.assertTrue(enabled(scene))
                # The cap and counterbores assume the standard two end supports.
                scene["objects"] = [o for o in scene["objects"] if o["name"] != "post_204"]
                with self.assertRaisesRegex(ValueError, "Reversing Rail"):
                    enabled(scene)

    def test_unknown_hardware_cannot_silently_render_stock(self):
        enabled = self.studio["uses_machined_rail"]
        self.assertFalse(enabled({}))
        for value in (None, False, "", "rail-machined-v2"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Unknown"):
                enabled({"hardware": value})

    def test_sleeve_surface_is_closed_and_clears_the_guide(self):
        # Test all three housing lengths. A polygonal bore is narrowest
        # between adjacent vertices, so check the facet midpoints as well.
        for half, seat in ((5, False), (11, True), (25, False)):
            with self.subTest(half=half):
                points, faces = self.studio["rail_bush_mesh"](-4, 10, half, seat)
                edges = Counter((i, j) for face in faces for i, j in zip(face, face[1:] + face[:1]))
                self.assertTrue(edges)
                self.assertTrue(
                    all(count == 1 and edges[j, i] == 1 for (i, j), count in edges.items())
                )
                vertices = np.asarray(points) * 1000
                self.assertAlmostEqual(np.max(abs(vertices[:, 0])), half - 0.12)
                centers = vertices[np.asarray(list(edges))].mean(axis=1)
                self.assertGreater(np.linalg.norm(centers[:, 1:] - [-4, 10], axis=1).min(), 3)
                self.assertLess(np.linalg.norm(vertices[:, 1:] - [-4, 10], axis=1).max(), 5.49)

    def test_bayonet_substitution_only_matches_the_fixed_pedestal(self):
        sectors = self.studio["bayonet_pedestal"]
        with closing(Trial(bayonet.build(0, 3))) as trial:
            scene = snapshot(trial)
        ids = sectors(scene)
        self.assertEqual(len(ids), 24)
        self.assertEqual(
            [scene["objects"][i]["name"] for i in ids], [f"pedestal{i}" for i in range(24)]
        )
        # A later moving sector cannot be replaced by one fixed visual object.
        pose = scene["frames"][0]
        scene["frames"].append([p.copy() for p in pose])
        scene["frames"][1][ids[9]][0] += 0.0001
        self.assertFalse(sectors(scene))
        scene["frames"].pop()
        pose[ids[7]][3:] = [1, 0, 0, 0]
        self.assertFalse(sectors(scene))
        with closing(Trial(build(0, 3))) as trial:
            self.assertFalse(sectors(snapshot(trial)))

    def test_bayonet_annulus_is_closed_and_leaves_the_shaft_clear(self):
        points, faces = self.studio["pedestal_mesh"]()
        world_mm = np.asarray(points) * 1000 + (30.5, 150, 30)
        self.assertEqual(set(np.round(world_mm[:, 2], 8)), {8, 52})
        edges = Counter((i, j) for face in faces for i, j in zip(face, face[1:] + face[:1]))
        self.assertTrue(all(count == 1 and edges[j, i] == 1 for (i, j), count in edges.items()))
        # Check the midpoints of the horizontal circumferential edges.
        ends = world_mm[np.asarray(list(edges))]
        radii = np.linalg.norm(ends[:, :, :2] - [0, 150], axis=2)
        around = np.isclose(radii[:, 0], radii[:, 1]) & (ends[:, 0, 2] == ends[:, 1, 2])
        radial = np.linalg.norm(ends[around, :, :2].mean(axis=1) - [0, 150], axis=1)
        self.assertEqual(set(np.round(radial, 8)), {11, 50})

    def test_bayonet_guides_keep_both_pin_entrances_open(self):
        for seed in (0, 1, 32, 33):
            with self.subTest(seed=seed), closing(Trial(bayonet.build(seed, 3))) as trial:
                scene = snapshot(trial)
                for side in range(2):
                    ids = [
                        i
                        for i, o in enumerate(scene["objects"])
                        if o["name"].startswith(f"support{side}_")
                    ]
                    if bayonet.layout(seed, 3)[0] < 0:
                        ids.reverse()
                    verify = self.studio["bayonet_arc_matches"]
                    self.assertTrue(verify(scene, ids))
                    self.assertFalse(verify(scene, ids[:1] + ids[2:]))
                    xyz, faces = self.studio["bayonet_wall_mesh"](len(ids))
                    edges = Counter((a, b) for f in faces for a, b in zip(f, f[1:] + f[:1]))
                    self.assertTrue(all(n == 1 and edges[b, a] == 1 for (a, b), n in edges.items()))
                    v = np.asarray(xyz) * 1000 + (46, 0, 0)
                    self.assertGreater(np.linalg.norm(v[:, :2], axis=1).min(), 38.5)
                    np.testing.assert_allclose(v[:4, 1], -3.525)
                    a = np.deg2rad(8 * (len(ids) - 1))
                    np.testing.assert_allclose(v[-4:, :2] @ [-np.sin(a), np.cos(a)], 3.525)

    def test_molded_grip_preserves_visibility_across_hidden_materials(self):
        scenes = []
        for seed in (160, 161):
            with closing(Trial(bayonet.build(seed, 3))) as trial:
                scene = snapshot(trial)
                scene["hardware"] = "bayonet-molded-v1"
                self.assertIn(scene["hardware"], self.studio["BAYONET_HARDWARE"])
                self.assertFalse(self.studio["uses_machined_rail"](scene))
                visible = self.studio["bayonet_optical_scene"](scene)
                handle = next(obj for obj in visible["objects"] if obj["name"] == "handle")
                self.assertEqual(handle["body"], "plug")
                np.testing.assert_allclose(handle["size"], [0.014, 0.018, 0.019])
                meshes = Counter(obj.get("mesh") for obj in visible["objects"])
                self.assertEqual(meshes["finger_graphite"], 2)
                self.assertEqual(meshes["finger_alloy"], 2)
                scenes.append(visible)
        self.assertEqual(*scenes)

    def test_ledge_optics_only_excludes_the_four_concealed_gates(self):
        optical = self.studio["bayonet_optical_scene"]
        reference = None
        for seed in (128, 129, 130, 131, 144):
            with self.subTest(seed=seed), closing(Trial(bayonet.build(seed, 3))) as trial:
                capture = snapshot(trial)
                capture["hardware"] = "bayonet-machined-v1"
                self.assertFalse(self.studio["uses_machined_rail"](capture))
                visible = optical(capture)
                self.assertEqual(len(visible["objects"]), len(capture["objects"]) - 4)
                self.assertEqual(visible["cameras"], capture["cameras"])
                removed = {p["name"] for p in capture["objects"]} - {
                    p["name"] for p in visible["objects"]
                }
                self.assertEqual(removed, {"gate0_0", "gate0_1", "gate1_0", "gate1_1"})
                if reference is None:
                    reference = visible
                if seed < 144:
                    self.assertTrue(reference == visible)
                else:
                    self.assertFalse(reference == visible)
                # Refuse a damaged or moving guard, even if the sector names match.
                i = next(i for i, o in enumerate(capture["objects"]) if o["name"] == "seal1_9")
                capture["frames"].append([p.copy() for p in capture["frames"][0]])
                capture["frames"][1][i][0] += 0.001
                with self.assertRaisesRegex(ValueError, "Ledge"):
                    optical(capture)
        for seed in (0, 96):
            with (
                self.subTest(seed=seed),
                closing(Trial(bayonet.build(seed, 3))) as trial,
                self.assertRaisesRegex(ValueError, "Ledge"),
            ):
                optical(snapshot(trial))

    def test_ledge_cover_and_lower_bearing_leave_bore_and_entrance_open(self):
        for roof in (True, False):
            with self.subTest(roof=roof):
                points, faces = self.studio["ledge_mesh"](roof)
                edges = Counter((a, b) for face in faces for a, b in zip(face, face[1:] + face[:1]))
                self.assertTrue(all(n == 1 and edges[b, a] == 1 for (a, b), n in edges.items()))
                offset = (35.5, 0, 101.35) if roof else (23.6, 0, 65)
                v = np.asarray(points) * 1000 + offset
                mids = v[np.asarray(list(edges))].mean(axis=1)
                self.assertAlmostEqual(np.linalg.norm(mids[:, :2], axis=1).min(), 18.05)
                self.assertAlmostEqual(v[:, 2].min(), 99.7 if roof else 52)
                self.assertAlmostEqual(v[:, 2].max(), 102.7 if roof else 78)
                angles = np.rad2deg(np.arctan2(v[:, 1], v[:, 0])) - 57
                self.assertLess(np.max(np.abs(angles)), 63)
