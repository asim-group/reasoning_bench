"""Verify the contact surface against the visible finger, including during a grasp."""

import json
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from lab.cameras import snapshot
from lab.cli import _logs, _summary
from lab.core import Trial
from lab.experiment import run
from lab.reversing_rail import build

from tools.audit_rail_pads import compare, distances_mm


class PadTests(unittest.TestCase):
    def test_face_edge_corner_and_degenerate_triangle(self):
        triangles = (
            np.array([[[0, 0, 0], [4, 0, 0], [0, 4, 0]], [[6, 0, 0], [6, 0, 0], [6, 0, 0]]]) / 1000
        )
        pts = np.array([[1, 1, 2], [3, 3, 0], [-1, -1, 0], [6, 0, 1]]) / 1000
        np.testing.assert_allclose(distances_mm(pts, triangles), [2, np.sqrt(2), np.sqrt(2), 1])

    def test_pads_preserve_the_arm_and_grip_plane(self):
        design = build(0, 3)
        with (
            closing(Trial(design)) as old,
            closing(Trial(replace(design, fitted_pads=True))) as new,
        ):
            self.assertNotEqual(old.scene_hash, new.scene_hash)
            a, b = old.model, new.model
            for key in ("body_mass", "body_inertia", "actuator_ctrlrange", "actuator_gainprm"):
                np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
            for side in ("left", "right"):
                name = "pad_" + side
                p = b.geom(name)
                self.assertEqual(p.type[0], mj.mjtGeom.mjGEOM_MESH)
                self.assertEqual(p.group[0], 3)
                self.assertEqual(p.rgba[3], 0)
                np.testing.assert_array_equal(p.friction, a.geom(name).friction)
                mesh = b.mesh("rail_pad_hull")
                start = mesh.vertadr[0]
                verts = b.mesh_vert[start : start + mesh.vertnum[0]]
                mat = np.empty(9)
                mj.mju_quat2Mat(mat, p.quat)
                y = (verts @ mat.reshape(3, 3).T + p.pos)[:, 1]
                stock = a.geom(name)
                np.testing.assert_allclose(
                    [min(y), max(y)], stock.pos[1] + np.array([-1, 1]) * stock.size[1], atol=1e-8
                )
            for t, material in ((old, "panda_graphite"), (new, "rubber")):
                rubbers = [
                    o["material"]
                    for o in snapshot(t)["objects"]
                    if o.get("mesh") == "finger_graphite"
                ]
                self.assertEqual(rubbers, [material, material])

    def test_frozen_grasp_contacts_follow_the_visible_mesh(self):
        evidence = compare(0, 0.002)
        self.assertGreater(evidence["urdf"]["max_mm"], 1)
        self.assertGreater(evidence["fitted"]["points"], 1000)
        self.assertLess(evidence["fitted"]["max_mm"], 0.1)

    def test_no_silent_change_to_archived_profiles(self):
        with self.assertRaisesRegex(ValueError, "Reversing Rail"):
            run("pendulum-dock", 0, 3, fitted_pads=True)
        folder = Path(__file__).resolve().parents[1] / "docs/research/trials/rail-fitted-001"
        row = next(iter(_logs(folder).values()))
        with self.assertRaisesRegex(ValueError, "separately"):
            _summary([row, {k: v for k, v in row.items() if k != "fitted_pads"}])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = json.loads((folder / "run.json").read_text())
            del manifest["fitted_pads"]
            (root / "run.json").write_text(json.dumps(manifest))
            case = root / manifest["case_ids"][0]
            case.mkdir()
            (case / "episode.json").write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Fingertip profile"):
                _logs(root)
