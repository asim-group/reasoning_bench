"""Cross-check the exported passive balance against its MJCF in MuJoCo."""

import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from tools.calibrate_workshop import _loaded_model
from tools.export_workshop_urdf import SOURCE, export

URDF = SOURCE.with_suffix(".urdf")


def _tensor(body):
    frame = np.empty(9)
    mj.mju_quat2Mat(frame, body.iquat)
    rotation = frame.reshape(3, 3)
    return (rotation * body.inertia) @ rotation.T


class WorkshopUrdfTests(unittest.TestCase):
    def test_self_contained_visuals_passive_joints_and_loads(self):
        tree = ET.parse(URDF)
        files = {m.attrib["filename"] for m in tree.iter("mesh")}
        self.assertEqual(files, {"upright.stl", "cheek.stl", "pan_shell.stl"})
        model = mj.MjModel.from_xml_path(str(URDF))
        original = mj.MjModel.from_xml_path(str(SOURCE))
        self.assertEqual((model.nmesh, model.nv, model.nu, model.neq), (3, 3, 0, 0))
        self.assertFalse(model.geom_contype.any())
        self.assertFalse(model.geom_conaffinity.any())
        self.assertEqual(model.opt.timestep, original.opt.timestep)
        self.assertEqual(model.opt.integrator, original.opt.integrator)
        np.testing.assert_array_equal(model.opt.gravity, original.opt.gravity)
        for name in ("fulcrum", "swing_left", "swing_right"):
            left, right = model.joint(name), original.joint(name)
            self.assertEqual(left.type[0], mj.mjtJoint.mjJNT_HINGE)
            np.testing.assert_array_equal(left.axis, right.axis)
            np.testing.assert_array_equal(left.range, right.range)
            self.assertEqual(left.limited[0], right.limited[0])
            self.assertEqual(
                model.dof_damping[left.dofadr[0]], original.dof_damping[right.dofadr[0]]
            )
        for name in ("standard", "yoke", "pan_left", "pan_right"):
            body, expected = model.body(name), original.body(name)
            for attr in ("pos", "mass", "ipos"):
                np.testing.assert_allclose(getattr(body, attr), getattr(expected, attr), atol=1e-10)
            np.testing.assert_allclose(_tensor(body), _tensor(expected), atol=1e-10)

    def compare_motion(self, model, original, initial):
        data = mj.MjData(model)
        reference = mj.MjData(original)
        data.qpos[:] = reference.qpos[:] = initial
        for _ in range(160):  # sample the entire eight-second motion at 20 Hz
            mj.mj_step(model, data, nstep=50)
            mj.mj_step(original, reference, nstep=50)
            np.testing.assert_allclose(data.qpos, reference.qpos, rtol=0, atol=1e-8)
            np.testing.assert_allclose(data.qvel, reference.qvel, rtol=0, atol=1e-7)
        return data

    def test_bundled_free_swing_matches_mjcf(self):
        model = mj.MjModel.from_xml_path(str(URDF))
        original = mj.MjModel.from_xml_path(str(SOURCE))
        data = self.compare_motion(model, original, [0.12, -0.16, -0.05])
        self.assertLess(np.max(np.abs(data.qpos)), 0.01)

    def test_rebuilt_unequal_loads_swing_to_the_same_side(self):
        source = SOURCE.read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "one-gram.urdf"
            export(out, left_g=50, right_g=51)
            model = mj.MjModel.from_xml_path(str(out))
            original = _loaded_model(source, 50, 51)
            data = self.compare_motion(model, original, [0, 0, 0])
            mj.mj_step(model, data, nstep=16000)
            self.assertAlmostEqual(np.degrees(data.joint("fulcrum").qpos[0]), 5.0437, delta=0.001)
