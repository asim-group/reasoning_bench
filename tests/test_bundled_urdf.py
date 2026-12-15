"""Verify the bundled robot descriptions against the benchmark arm definitions."""

import unittest
import xml.etree.ElementTree as ET
from importlib.resources import files

import mujoco as mj
from marble_maze.bimanual import _left

from reasoning_bench.presets import PRESETS
from reasoning_bench.robots import robot_config
from reasoning_bench.urdf import parse_urdf

ASSETS = files("reasoning_bench") / "assets"
PANDA = ASSETS / "panda" / "panda.urdf"
G1 = ASSETS / "g1" / "g1.urdf"


class BundledUrdfTests(unittest.TestCase):
    def test_presets_preserve_recorded_kinematics(self):
        # Pin the identity of runs made before the URDFs became the source of the presets.
        for name, digest in (
            ("g1", "b7289183139f8551e24abda691c9021a7b53c29fb28aae34703e0535a46445d0"),
            ("panda", "b00d480c1b9841a37e494bd32dea796f6736038961330a69d0ea815cef010ffe"),
        ):
            self.assertEqual(robot_config(name)["robot_sha256"], digest)

    def test_panda_chain_matches_preset(self):
        panda = PRESETS["panda"]
        self.assertEqual(parse_urdf(PANDA, home=panda["home"]), panda)

    def test_g1_both_chains_match_the_bimanual_model(self):
        right = PRESETS["g1"]
        left = _left(right)
        for arm in (left, right):
            with self.subTest(palm=arm["ee_link"]):
                actual = parse_urdf(G1, ee_link=arm["ee_link"], home=arm["home"])
                self.assertEqual(actual, arm)

    def test_local_visual_meshes_load_in_mujoco(self):
        for path, dofs, meshes in ((PANDA, 7, 8), (G1, 14, 16)):
            with self.subTest(robot=path.name):
                visuals = ET.parse(path).findall("./link/visual/geometry/mesh")
                names = [mesh.attrib["filename"] for mesh in visuals]
                bundled = [p.name for p in path.parent.iterdir() if p.name.lower().endswith(".stl")]
                self.assertCountEqual(names, bundled)
                model = mj.MjModel.from_xml_path(str(path))
                self.assertEqual((model.nq, model.nmesh), (dofs, meshes))
                self.assertFalse(model.geom_contype.any())
                self.assertFalse(model.geom_conaffinity.any())


if __name__ == "__main__":
    unittest.main()
