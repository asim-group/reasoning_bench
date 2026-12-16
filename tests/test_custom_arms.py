"""Use real robot descriptions through the public URDF interface."""

import io
import json
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
from marble_maze.bimanual import ANCHORS, _left
from marble_maze.control import MarbleTrial
from marble_maze.layout import pair

from reasoning_bench.cli import main
from reasoning_bench.robots import robot_config, select_robot
from reasoning_bench.urdf import validate_arm

ARMS = Path(__file__).resolve().parents[1] / "examples" / "arms"
CHAINS = {
    "yam": ("gripper", "0,1.875,1.1219,-0.8177,0,0"),
    "wx250s": ("wx250s/ee_arm_link", "0,0.3,0.1,0,1.17,0"),
    "so101": ("gripper_link", "0,0.2,0.4,0.97080284,0"),
}


def flags(name):
    tip, home = CHAINS[name]
    return [str(ARMS / f"{name}.urdf"), "--ee-link", tip, f"--home={home}"]


def paired(name):
    tip, home = CHAINS[name]
    return select_robot(
        task="marble-maze", urdf=ARMS / f"{name}.urdf", ee_link=tip, home=home, pairing="identical"
    )[1]


class CustomArmTests(unittest.TestCase):
    def cli(self, *args, status=0):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            result = main(list(args))
        self.assertEqual(result, status, err.getvalue())
        return out.getvalue() + err.getvalue()

    def test_inventory_and_chain_order_skip_finger_branch(self):
        tree = self.cli("inspect-urdf", flags("so101")[0])
        self.assertIn("moving_jaw_so101_v1_link", tree)
        arm = self.cli("inspect-urdf", *flags("so101"))
        self.assertNotIn("moving_jaw", arm)
        self.assertIn("5 moving joints", arm)
        self.assertLess(arm.index("shoulder_pan"), arm.index("wrist_roll"))

    def test_reach_probes_and_rigid_wrist_limit(self):
        for name in CHAINS:
            with self.subTest(name=name):
                out = self.cli("inspect-urdf", *flags(name), "--task", "linked-mazes")
                self.assertIn("175/175", out)
                out = self.cli(
                    "inspect-urdf",
                    *flags(name),
                    "--task",
                    "marble-maze",
                    "--pairing",
                    "identical",
                    status=2 if name == "so101" else 0,
                )
                self.assertIn("IK failed at pitch" if name == "so101" else "29/29", out)

    def test_identical_asymmetric_mount_is_centered_and_recorded(self):
        arm = paired("yam")
        # A nonzero shoulder pan makes both neutral tool offsets asymmetric.
        arm["home"][0] = 0.3
        self.assertEqual(_left(arm), arm)
        with closing(MarbleTrial(pair(0)[0], arm=arm)) as trial:
            tips = trial.data.xpos[trial.adapters]
            np.testing.assert_allclose(tips, ANCHORS + [0, 0, 0.032], atol=3e-6)
            self.assertEqual(trial.model.nu, 12)
        mirrored = arm.copy()
        del mirrored["pairing"]
        self.assertNotEqual(_left(mirrored), mirrored)
        self.assertNotEqual(
            robot_config("urdf", arm)["robot_sha256"],
            robot_config("urdf", mirrored)["robot_sha256"],
        )
        with self.assertRaises(ValueError):
            robot_config("urdf", arm, task="linked-mazes")
        with self.assertRaises(ValueError):
            validate_arm(dict(arm, pairing=True))
        self.cli(
            "inspect-urdf",
            *flags("yam"),
            "--task",
            "linked-mazes",
            "--pairing",
            "identical",
            status=2,
        )

    def test_identical_pair_has_a_portable_replay(self):
        with tempfile.TemporaryDirectory() as out:
            self.cli(
                "run",
                "--task",
                "marble-maze",
                "--policy",
                "oracle",
                "--urdf",
                *flags("wx250s"),
                "--pairing",
                "identical",
                "--out",
                out,
            )
            config = json.loads((Path(out) / "run.json").read_text())
            self.assertEqual(config["arm"], paired("wx250s"))
            self.assertEqual(json.loads((Path(out) / "summary.json").read_text())["successes"], 2)
            self.assertIn("Verified 2", self.cli("replay", out))
