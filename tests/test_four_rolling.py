"""Conservation of real Four Marbles contacts under per-sphere seam filtering."""

import unittest
from contextlib import closing

import mujoco as mj
import numpy as np
from four_marbles.control import FourMarblesTrial
from four_marbles.deck import MovingDeck, UnionDeck
from four_marbles.layout import pair
from four_marbles.scene import xml
from four_marbles.servo import FourServoTrial

from reasoning_bench.robots import select_robot
from tools.check_four_rolling import STEPS, fixture, free_fall, pockets, slope


class RollingTests(unittest.TestCase):
    def setUp(self):
        self.layout = pair(0)[0]

    def test_native_materials_and_free_fall(self):
        native = mj.MjModel.from_xml_string(xml(self.layout))
        for mode in ("solid", "split"):
            m, _, _ = fixture(self.layout, mode, 1)
            self.assertEqual((m.nq, m.nv, m.nu), (28, 24, 0))
            np.testing.assert_array_equal(m.opt.gravity, native.opt.gravity)
            self.assertEqual(m.opt.integrator, native.opt.integrator)
            self.assertEqual(m.opt.cone, native.opt.cone)
            for name in ("deck_0", *(f"marble_{i}" for i in range(4))):
                for key in ("friction", "solref", "solimp", "contype", "conaffinity", "condim"):
                    np.testing.assert_array_equal(
                        getattr(m.geom(name), key), getattr(native.geom(name), key)
                    )
        for dt in STEPS:
            np.testing.assert_allclose(free_fall(dt), [-9.81] * 4, atol=1e-8)

    def test_seam_disappears_at_each_resolution(self):
        for dt in STEPS:
            for angle, duration in ((0.001, 1000), (0.020, 200)):
                solid, split, union = (
                    slope(mode, dt, angle, duration) for mode in ("solid", "split", "union")
                )
                self.assertEqual(solid, union)
                self.assertIsNotNone(union["cross_ms"])
                self.assertEqual(union["extra_contact_ms"], 0)
                self.assertGreater(split["extra_contact_ms"], 0)
                self.assertGreater(union["speed_mm_s"], split["speed_mm_s"] + 1)
                if angle == 0.001:
                    self.assertIsNone(split["cross_ms"])
                    self.assertLess(split["speed_mm_s"], 0)

    def test_moving_tray_contacts_are_per_ball_and_reversible(self):
        callbacks = (mj.get_mjcb_contactfilter(), mj.get_mjcb_control())
        with closing(FourMarblesTrial(self.layout)) as t:
            m, d = t.model, t.data
            original = (m.geom_contype.copy(), m.geom_conaffinity.copy())
            deck = MovingDeck(t)
            # Do not refresh xmat until update has selected the faces from qpos.
            d.qpos[:3] = [0.002, 0.006, 0.055]
            d.qpos[3:7] = [np.cos(0.06), 0, np.sin(0.06), 0]
            rotation = np.empty(9)
            mj.mju_quat2Mat(rotation, d.qpos[3:7])
            local = np.array(
                [
                    [0.07499, 0.04, 0.00599],
                    [0.07501, -0.04, 0.00599],
                    [-0.07499, 0.04, 0.00599],
                    [-0.07501, -0.04, 0.00599],
                ]
            )
            d.qpos[7:35].reshape(4, 7)[:, :3] = local @ rotation.reshape(3, 3).T + d.qpos[:3]
            q, v = d.qpos.copy(), d.qvel.copy()
            deck.update()
            mj.mj_forward(m, d)
            np.testing.assert_array_equal(d.qpos, q)
            np.testing.assert_array_equal(d.qvel, v)
            for i, owner in enumerate((0, 11, 0, 4)):
                contacts = [c for c in d.contact if deck.balls[i] in c.geom]
                self.assertEqual(len(contacts), 1)
                self.assertIn(m.geom(f"deck_{owner}").id, contacts[0].geom)
            deck.restore()
            np.testing.assert_array_equal(m.geom_contype, original[0])
            np.testing.assert_array_equal(m.geom_conaffinity, original[1])
            mj.mj_forward(m, d)
            self.assertEqual(d.ncon, 8)
        self.assertEqual(callbacks, (mj.get_mjcb_contactfilter(), mj.get_mjcb_control()))

    def test_serialized_slab_positions_do_not_reintroduce_the_seam(self):
        m, d, deck = fixture(self.layout, "union", 1)
        slab = m.geom("deck_12")
        inner = slab.pos[0] - slab.size[0]
        outer = m.geom("deck_0").size[0]
        self.assertLess(abs(outer - inner), 1e-9)
        points = d.qpos.reshape(4, 7)[:, :3]
        points[0] = [(inner + outer) / 2, slab.pos[1], 0.00599]
        deck.select(points)
        mj.mj_forward(m, d)
        self.assertEqual(sum(deck.balls[0] in c.geom for c in d.contact), 1)

    def test_simultaneous_ball_pair_socket_and_two_lips(self):
        m, d, _ = fixture(self.layout, "split", 1)
        p, q = self.layout.pockets[:2]
        d.qpos.reshape(4, 7)[:, :3] = [
            [-0.00599, 0.02, 0.00599],
            [0.00599, 0.02, 0.00599],
            [*p, 0.00493],
            [q[0] + 0.00897, q[1] - 0.00897, 0.00599],
        ]

        def contacts():
            mj.mj_forward(m, d)
            return [frozenset(m.geom(i).name for i in c.geom) for c in d.contact]

        baseline = contacts()
        self.assertIn({"marble_0", "marble_1"}, baseline)
        self.assertEqual(sum("marble_2" in c for c in baseline), 4)
        self.assertEqual(
            sum("marble_3" in c and any(g.startswith("deck_") for g in c) for c in baseline),
            2,
        )
        UnionDeck(m).select(d.qpos.reshape(4, 7)[:, :3])
        self.assertCountEqual(contacts(), baseline)

    def test_direct_gripper_wrenches_unchanged_away_from_seams(self):
        _, arms = select_robot("so101", task="four-marbles")
        kwargs = {"arm": arms, "wrist_sensors": True}
        with (
            closing(FourServoTrial(self.layout, **kwargs)) as unfiltered,
            closing(FourServoTrial(self.layout, union_deck=True, **kwargs)) as filtered,
        ):
            self.assertNotEqual(unfiltered.scene_hash, filtered.scene_hash)
            for trial in (unfiltered, filtered):
                trial.step([1, 1] + [0.0] * 10)
                self.assertTrue(trial.grasped)
                self.assertFalse(trial.done)
                self.assertGreater(trial.max_load, 0.8)
            np.testing.assert_allclose(unfiltered.wrenches, filtered.wrenches, atol=1e-10)
            np.testing.assert_allclose(unfiltered.local, filtered.local, atol=1e-10)
        np.testing.assert_array_equal(unfiltered.model.geom_contype, filtered.model.geom_contype)
        np.testing.assert_array_equal(
            unfiltered.model.geom_conaffinity, filtered.model.geom_conaffinity
        )

    def test_roll_into_deep_and_shallow_sockets(self):
        for layout in (self.layout, pair(1)[1]):
            result = pockets(layout, "union", 1)
            self.assertTrue(all(result["first_0.3mm_drop_ms"]))
            self.assertGreater(result["final_simultaneous_still_ms"], 400)
            self.assertLess(result["final_max_height_error_um"], 3)
