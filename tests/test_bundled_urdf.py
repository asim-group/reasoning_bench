"""Verify the bundled robot descriptions against the benchmark arm definitions."""

import hashlib
import unittest
import xml.etree.ElementTree as ET
from contextlib import closing
from importlib.resources import files

import mujoco as mj
import numpy as np
from balance.control import BalanceTrial
from marble_maze.bimanual import _left

from reasoning_bench.presets import PRESETS
from reasoning_bench.protocol import BALANCE, TASKS
from reasoning_bench.robots import robot_config, select_robot
from reasoning_bench.urdf import parse_urdf

ASSETS = files("reasoning_bench") / "assets"
PANDA = ASSETS / "panda" / "panda.urdf"


class BundledUrdfTests(unittest.TestCase):
    def test_presets_preserve_recorded_kinematics(self):
        # Include the Panda manufacturer joint names and the two separate fixed frames.
        for name, digest in (
            ("taku", "24971e75395f129aed7bb782dd1ed2541253b7c4d28c2558a55f354507ec0286"),
            ("panda", "a3f0082e135f06d74dacc6bb7700bf719d6eb0d6d780f0019d23ec78971143e0"),
        ):
            self.assertEqual(robot_config(name)["robot_sha256"], digest)

    def test_panda_chain_matches_preset(self):
        panda = PRESETS["panda"]
        self.assertEqual(parse_urdf(PANDA, ee_link="panda_hand", home=panda["home"]), panda)
        self.assertEqual(select_robot(urdf=PANDA, task=BALANCE), ("urdf", panda))
        self.assertEqual(panda["base_link"], "panda_link0")
        self.assertEqual(panda["ee_link"], "panda_hand")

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

    def test_panda_description_and_meshes_load_in_mujoco(self):
        names = {m.attrib["filename"] for m in ET.parse(PANDA).iter("mesh")}
        files = sorted(PANDA.parent.glob("*.stl"))
        self.assertCountEqual(names, [p.name for p in files])
        self.assertEqual(
            hashlib.sha256(PANDA.read_bytes()).hexdigest(),
            "aeca808c2e9266391aa79b9de7ae1352c3e55404629deaa86ccc232a067742ec",
        )
        digest = hashlib.sha256()
        for path in files:
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        self.assertEqual(
            digest.hexdigest(), "14d91f5a7bfdeb77ea77f2a3fea95d5b18e208bcbcfcba514150d3070cf8ef95"
        )
        model = mj.MjModel.from_xml_path(str(PANDA))
        self.assertEqual((model.nq, model.nmesh), (9, 35))
        self.assertEqual(model.geom_contype.sum(), 17)  # 9 hulls and 4 boxes per finger
        self.assertAlmostEqual(model.body("panda_link1").mass[0], 4.970684)
        self.assertAlmostEqual(model.body("panda_hand").mass[0], 0.73)
        for i in (1, 2):
            joint = model.joint(f"panda_finger_joint{i}")
            self.assertEqual(joint.type[0], mj.mjtJoint.mjJNT_SLIDE)
            np.testing.assert_allclose(joint.range, [0, 0.04])

    def test_balance_visual_frames_match_direct_urdf_import(self):
        # Catch incorrect fixed-joint transforms, missing parts, or flipped fingers.
        reference = mj.MjModel.from_xml_path(str(PANDA))
        data = mj.MjData(reference)
        layout = TASKS[BALANCE].cases("smoke")[0].layout

        def visual_meshes(model):
            return [
                (i, model.mesh(mesh).name)
                for i, mesh in enumerate(model.geom_dataid)
                if model.geom_type[i] == mj.mjtGeom.mjGEOM_MESH and model.geom_group[i] == 1
            ]

        with closing(BalanceTrial(layout, arm=PRESETS["panda"])) as trial:
            data.qpos[:] = trial.data.qpos[-9:]
            mj.mj_forward(reference, data)
            mount = trial.data.body("mount")
            rot = mount.xmat.reshape(3, 3)
            for (i, name), (j, actual) in zip(
                visual_meshes(reference), visual_meshes(trial.model), strict=True
            ):
                self.assertEqual(name, actual)
                np.testing.assert_allclose(
                    trial.data.geom_xpos[j], rot @ data.geom_xpos[i] + mount.xpos, atol=1e-8
                )
                np.testing.assert_allclose(
                    trial.data.geom_xmat[j].reshape(3, 3),
                    rot @ data.geom_xmat[i].reshape(3, 3),
                    atol=1e-8,
                )


if __name__ == "__main__":
    unittest.main()
