"""Check the robot actually compiled into each task against MuJoCo's URDF reader."""

import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from linked_mazes.layout import pair
from linked_mazes.sim import Trial
from marble_maze.control import MarbleTrial
from marble_maze.layout import pair as marble_pair

from reasoning_bench import native
from reasoning_bench.robots import robot_config, select_robot

# Pin the document plus the actual bytes of each referenced STL and texture.
EXPECTED = {
    "yam": (9, 149642, "985cc88ac2cbd9b271fa5071918658c3464cd0c63352b483413afe4fd7f3508d"),
    "wx250s": (11, 10866, "3e5ea703d3984e99df390262d97a3eb5e4ff766f33ce200b2ab458cae5d6da8e"),
    "so101": (17, 322564, "3c487a93a51b321a9412fae379e1fef3d528e5e916a8878d36adee1b9b1dc42a"),
}
EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "arms"


def original(name):
    # Load directly with visual geometry enabled. No task, adapters or actuators.
    robot = ET.parse(native.path_for(name)).getroot()
    ET.SubElement(
        ET.SubElement(robot, "mujoco"), "compiler", discardvisual="false", fusestatic="false"
    )
    return mj.MjModel.from_xml_string(
        ET.tostring(robot, encoding="unicode"), assets=native.assets(name)
    )


class ManufacturerModelTests(unittest.TestCase):
    def test_exact_sources_and_no_filename_guessing(self):
        for name, (_, _, digest) in EXPECTED.items():
            source = native.path_for(name)
            with self.subTest(model=name):
                self.assertEqual(source.read_bytes(), (EXAMPLES / source.name).read_bytes())
                arm = select_robot(name)[1]
                self.assertEqual(arm, select_robot(urdf=source)[1])
                self.assertEqual(arm["asset_sha256"], digest)
                with self.assertRaises(ValueError):
                    robot_config("urdf", dict(arm, asset_sha256="changed"))
                with self.assertRaises(ValueError):
                    robot_config("urdf", dict(arm, native="../" + name))
                with tempfile.TemporaryDirectory() as tmp:
                    copy = Path(tmp) / source.name
                    copy.write_bytes(source.read_bytes() + b"\n")
                    generic = select_robot(
                        urdf=copy, ee_link=arm["ee_link"], home=",".join(map(str, arm["home"]))
                    )[1]
                    self.assertNotIn("native", generic)
                    self.assertNotEqual(
                        robot_config("urdf", generic)["robot_sha256"],
                        robot_config("urdf", arm)["robot_sha256"],
                    )

    def test_visuals_and_inertias_match_direct_urdf_import(self):
        for name, (count, triangles, _) in EXPECTED.items():
            reference = original(name)
            for tray in (False, True):
                task = "marble-maze" if tray else "linked-mazes"
                arm = select_robot(name, task=task, passive_pitch=tray and name == "so101")[1]
                trial = (
                    MarbleTrial(marble_pair(0)[0], arm=arm) if tray else Trial(pair(0)[0], arm=arm)
                )
                with self.subTest(name=name, task=task), closing(trial):
                    m = trial.model
                    self.assertEqual(reference.nmeshface, triangles)
                    self.assertEqual(m.nu, len(arm["home"]) * (2 if tray else 1))
                    for prefix in ("left_", "right_") if tray else ("",):
                        seen = 0
                        for i in range(1, reference.nbody):
                            ref = reference.body(i)
                            key = "mount" if ref.name == arm["base_link"] else ref.name
                            body = m.body(prefix + key)
                            np.testing.assert_allclose(body.mass, ref.mass, atol=1e-10)
                            np.testing.assert_allclose(body.inertia, ref.inertia, atol=1e-10)
                            np.testing.assert_allclose(body.ipos, ref.ipos, atol=1e-10)
                            visible = np.flatnonzero(
                                (reference.geom_bodyid == i) & (reference.geom_group == 1)
                            )
                            actual = np.flatnonzero(m.geom_bodyid == body.id)
                            self.assertEqual(len(actual), len(visible))
                            seen += len(actual)
                            for a, b in zip(actual, visible, strict=True):
                                self.assertEqual(m.geom_type[a], mj.mjtGeom.mjGEOM_MESH)
                                self.assertEqual(
                                    m.mesh(m.geom_dataid[a]).name,
                                    reference.mesh(reference.geom_dataid[b]).name,
                                )
                                np.testing.assert_allclose(
                                    m.geom_pos[a], reference.geom_pos[b], atol=2e-6
                                )
                                self.assertAlmostEqual(
                                    abs(np.dot(m.geom_quat[a], reference.geom_quat[b])),
                                    1.0,
                                    places=8,
                                )
                        self.assertEqual(seen, count)
                        for joint in arm["joints"]:
                            if joint["type"] == "fixed":
                                continue
                            ref = reference.joint(joint["name"])
                            actual = m.joint(prefix + joint["name"])
                            np.testing.assert_allclose(actual.axis, ref.axis)
                            np.testing.assert_allclose(actual.range, ref.range)
                            np.testing.assert_allclose(
                                m.jnt_actfrcrange[actual.id], reference.jnt_actfrcrange[ref.id]
                            )
