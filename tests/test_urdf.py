"""URDF extraction and inline manifest validation without MuJoCo or robot assets."""

import json
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from reasoning_bench.urdf import parse_urdf, validate_arm

ROBOT = """<robot name="example">
  <link name="base"/>
  <link name="shoulder"/>
  <link name="elbow"/>
  <link name="wrist"/>
  <link name="tool">
    <visual><geometry><mesh filename="package://missing/part.stl"/></geometry></visual>
  </link>
  <joint name="adapter" type="fixed">
    <parent link="wrist"/><child link="tool"/>
    <origin xyz="0.05 0 0"/>
  </joint>
  <joint name="swing" type="revolute">
    <parent link="base"/><child link="shoulder"/>
    <origin xyz="0.1 0.2 0.3" rpy="1 2 -3"/>
    <axis xyz="0 3 4"/>
    <limit lower="-2" upper="1"/>
  </joint>
  <joint name="extend" type="prismatic">
    <parent link="shoulder"/><child link="elbow"/>
    <limit lower="0" upper="0.4"/>
  </joint>
  <joint name="spin" type="continuous">
    <parent link="elbow"/><child link="wrist"/>
  </joint>
</robot>"""


class UrdfTests(unittest.TestCase):
    def parse(self, xml=ROBOT, **options):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "robot.urdf"
            path.write_text(xml, encoding="utf-8")
            return parse_urdf(path, **options)

    def test_normalized_chain_without_assets(self):
        spec = self.parse()
        self.assertEqual((spec["base_link"], spec["ee_link"]), ("base", "tool"))
        self.assertEqual(spec["home"], [0.0, 0.2, 0.0])
        a, b, c, d = spec["joints"]
        self.assertEqual([j["name"] for j in (a, b, c, d)], ["swing", "extend", "spin", "adapter"])
        self.assertEqual(a["xyz"], [0.1, 0.2, 0.3])
        self.assertEqual(a["rpy"], [1, 2, -3])
        self.assertEqual(a["axis"], [0.0, 0.6, 0.8])
        self.assertEqual(b["axis"], [1, 0, 0])
        self.assertEqual((c["lower"], c["upper"]), (-math.tau, math.tau))
        self.assertEqual((d["lower"], d["upper"]), (0, 0))
        self.assertEqual(d["xyz"], [0.05, 0, 0])
        data = json.dumps(spec, allow_nan=False)
        self.assertNotIn("part.stl", data)
        self.assertEqual(validate_arm(json.loads(data)), spec)

    def test_branch_and_subchain_selection(self):
        extra = """<link name="finger"/>
            <joint name="grip" type="prismatic">
              <parent link="wrist"/><child link="finger"/><mimic joint="extend"/>
            </joint>"""
        tree = ROBOT.replace("</robot>", extra + "</robot>")
        with self.assertRaisesRegex(ValueError, "ee_link"):
            self.parse(tree)
        self.assertEqual(self.parse(tree, ee_link="tool"), self.parse())
        with self.assertRaisesRegex(ValueError, "mimic"):
            self.parse(tree, ee_link="finger")
        arm = self.parse(tree, base_link="shoulder", ee_link="wrist", home=[0.1, 1])
        self.assertEqual(arm["home"], [0.1, 1.0])
        self.assertEqual([j["name"] for j in arm["joints"]], ["extend", "spin"])
        for base, tip in [
            ("tool", "finger"),
            ("missing", "tool"),
            ("base", "missing"),
            ("base", "base"),
            ("wrist", "tool"),
        ]:
            with self.subTest(base=base, tip=tip), self.assertRaises(ValueError):
                self.parse(tree, base_link=base, ee_link=tip)

    def test_home_positions(self):
        close = ROBOT.replace('lower="-2"', 'lower="-0.01"')
        self.assertAlmostEqual(self.parse(close)["home"][0], 0.495)
        self.assertEqual(self.parse(home=[-2, 0.4, math.tau])["home"], [-2.0, 0.4, math.tau])
        for bad in [(), [], [1], [1, 0, 1, 1], [1, 1, 1], [0, 0, 7], [True, 0, 0], ["1", 0, 0]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.parse(home=bad)

    def test_malformed_xml_and_disconnected_graph(self):
        cycle = """<link name="a"/><link name="b"/>
          <joint name="ja" type="fixed"><parent link="a"/><child link="b"/></joint>
          <joint name="jb" type="fixed"><parent link="b"/><child link="a"/></joint>"""
        for xml in [
            "<robot>",
            "<notrobot/>",
            "<robot/>",
            '<!DOCTYPE robot [<!ENTITY x "test">]>' + ROBOT,
            ROBOT.replace("</robot>", cycle + "</robot>"),
            ROBOT.replace("</robot>", '<link name="other"/></robot>'),
            ROBOT.replace("</robot>", '<link name="tool"/></robot>'),
            ROBOT.replace('name="swing"', 'name="extend"'),
            ROBOT.replace('<child link="elbow"/>', '<child link="tool"/>'),
            ROBOT.replace('<parent link="base"/>', '<parent link="missing"/>'),
            ROBOT.replace('<parent link="base"/>', ""),
        ]:
            with self.subTest(xml=xml), self.assertRaises(ValueError):
                self.parse(xml)

    def test_invalid_joint_parameters(self):
        for old, new in [
            ("revolute", "floating"),
            ('upper="1"', ""),
            ('upper="1"', 'upper="-2"'),
            ('upper="1"', 'upper="inf"'),
            ('rpy="1 2 -3"', 'rpy="0 0"'),
            ('rpy="1 2 -3"', 'quat_xyzw="0 0 0 1"'),
            ("0 3 4", "0 0 0"),
            ("0 3 4", "0 nan 1"),
            ("0 3 4", "0 bad 1"),
            ("0.1 0.2 0.3", "0 0 1e99"),
            ('<axis xyz="0 3 4"/>', "<axis/><axis/>"),
        ]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.parse(ROBOT.replace(old, new))

    def test_manifest_validation(self):
        valid = self.parse()
        for invalid in [
            None,
            {},
            [],
            dict(valid, source="part.stl"),
            dict(valid, home=[0, 0, math.nan]),
            dict(valid, base_link="tool"),
            dict(valid, joints=[]),
            dict(valid, joints=[None]),
            dict(valid, joints=valid["joints"] * 33),
        ]:
            with self.assertRaises(ValueError):
                validate_arm(invalid)
        for index, key, bad in [
            (0, "name", 'a" /><include file="bad"/>'),
            (0, "name", "spin"),
            (0, "type", []),
            (0, "axis", [0, 3, 4]),
            (0, "xyz", [0, 0, 10**400]),
            (0, "rpy", [0, False, 0]),
            (0, "upper", math.inf),
            (0, "lower", 1),
            (0, "mesh", "external.stl"),
            (1, "axis", None),
            (2, "lower", -1.0),
            (3, "upper", 1.0),
        ]:
            spec = deepcopy(valid)
            spec["joints"][index][key] = bad
            with self.subTest(field=key, bad=bad), self.assertRaises(ValueError):
                validate_arm(spec)
