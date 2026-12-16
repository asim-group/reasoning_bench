"""Verify the bundled robot descriptions against the benchmark arm definitions."""

import unittest
import xml.etree.ElementTree as ET
from importlib.resources import files

import mujoco as mj
from marble_maze.bimanual import _left

from reasoning_bench.presets import PRESETS
from reasoning_bench.robots import robot_config, select_robot
from reasoning_bench.urdf import parse_urdf

ASSETS = files("reasoning_bench") / "assets"
PANDA = ASSETS / "panda" / "panda.urdf"


class BundledUrdfTests(unittest.TestCase):
    def test_presets_preserve_recorded_kinematics(self):
        # Pin the identity of runs made before the URDFs became the source of the presets.
        for name, digest in (
            ("taku", "24971e75395f129aed7bb782dd1ed2541253b7c4d28c2558a55f354507ec0286"),
            ("panda", "b00d480c1b9841a37e494bd32dea796f6736038961330a69d0ea815cef010ffe"),
        ):
            self.assertEqual(robot_config(name)["robot_sha256"], digest)

    def test_panda_chain_matches_preset(self):
        panda = PRESETS["panda"]
        self.assertEqual(parse_urdf(PANDA, home=panda["home"]), panda)

    def test_tabletop_pairs_use_two_copies_of_the_manufacturer_chain(self):
        for name, tip, dofs in (
            ("so101", "gripper_link", 5),
            ("wx250s", "wx250s/ee_arm_link", 6),
            ("yam", "gripper", 6),
        ):
            with self.subTest(robot=name):
                _, right = select_robot(name, task="marble-maze")
                source = ASSETS / name / f"{name}.urdf"
                chain = parse_urdf(source, ee_link=tip, home=right["home"])
                self.assertEqual(len(chain["home"]), dofs)
                self.assertEqual(right["pairing"], "identical")
                for arm in (_left(right), right):
                    self.assertEqual({key: arm[key] for key in chain}, chain)

    def test_panda_visual_meshes_load_in_mujoco(self):
        visuals = ET.parse(PANDA).findall("./link/visual/geometry/mesh")
        names = [mesh.attrib["filename"] for mesh in visuals]
        bundled = [p.name for p in PANDA.parent.iterdir() if p.name.lower().endswith(".stl")]
        self.assertCountEqual(names, bundled)
        model = mj.MjModel.from_xml_path(str(PANDA))
        self.assertEqual((model.nq, model.nmesh), (7, 8))
        self.assertFalse(model.geom_contype.any())
        self.assertFalse(model.geom_conaffinity.any())


if __name__ == "__main__":
    unittest.main()
