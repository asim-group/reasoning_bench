"""Public observations, contact obstructions and release on a two-stage latch."""

import os
import unittest
from contextlib import closing
from xml.etree import ElementTree as ET

import numpy as np
from lab import double_keeper
from lab.cameras import snapshot
from lab.core import Trial
from lab.experiment import decision_request, joint_library, picture
from lab.pads import PadFeedback


class DoubleKeeperTests(unittest.TestCase):
    def test_only_collision_geometry_depends_on_depth_at_reset(self):
        for seed, level in ((159, 1), (184, 1), (160, 2), (167, 3)):
            self.assertFalse(double_keeper.covered(seed, level))
            with self.assertRaises(ValueError):
                double_keeper.build(seed, level)
        initial = {}
        for seed in range(160, 184):
            with closing(Trial(double_keeper.build(seed, 1))) as t:
                self.assertEqual(t.budget, 20)
                self.assertEqual(t.initial, {})
                self.assertEqual(set(joint_library(t)), {"approach"})
                hidden = np.flatnonzero(t.model.geom_group == 5)
                self.assertEqual(len(hidden), 12)
                self.assertTrue(np.all(t.model.geom_contype[hidden] != 0))
                public = (snapshot(t), decision_request(t, [], "servo", None, camera_only=True))
                group = (seed - 160) // 8
                self.assertEqual(public, initial.setdefault(group, public))
        self.assertEqual(len(initial), 3)
        self.assertNotEqual(initial[0][0], initial[1][0])
        self.assertNotEqual(initial[0][0], initial[2][0])

    def test_frozen_witness_supports_both_ears_after_withdrawal(self):
        for seed in range(160, 184):
            first, second = double_keeper._DEPTHS_MM[160 + seed % 8]
            for dt in (0.002, 0.001):
                with (
                    self.subTest(seed=seed, dt=dt),
                    closing(Trial(double_keeper.build(seed, 1), dt=dt)) as t,
                ):
                    if dt == 0.002:
                        commands = joint_library(t, privileged=True)["seat"]
                    for n, command in enumerate(commands, 1):
                        t.act(command)
                        if n in (4, 5):
                            y, z = t.data.qpos[:2] * 1000
                            self.assertTrue(31 < y < 36)
                            self.assertAlmostEqual(-z, first if n == 4 else second, delta=0.8)
                        if n == 6:
                            self.assertGreater(t.force, 1)
                            self.assertFalse(t.success())
                    self.assertTrue(t.success())
                    self.assertGreater(t.arm.tip(t.data)[2], 0.08)
                    released = t.data.qpos[:2].copy()
                    t._settle(0.5)
                    self.assertTrue(t.success())
                    self.assertFalse(t.external)
                    self.assertLess(t.penetration, 0.0005)
                    np.testing.assert_allclose(t.data.qpos[:2], released, atol=0.0001)
                    # Spring preload balances weight. Each side supports half
                    # the remaining force after the 3 mm upward return.
                    np.testing.assert_allclose(
                        double_keeper.ceiling_loads(t.data), (second - 3) * 0.34 / 2, atol=0.05
                    )

    def test_front_bar_changes_only_the_slot_entrance(self):
        for seed in range(168, 176):
            original = double_keeper.build(seed - 8, 1)
            bar = double_keeper.build(seed, 1)
            self.assertEqual(bar.reference_skills, original.reference_skills)
            root = ET.fromstring(f"<world>{bar.world}</world>")
            fixture = root.find("body[@name='fixture']")
            beam = fixture.find("geom[@name='nose_bar']")
            self.assertEqual(beam.get("contype"), "1")
            fixture.remove(beam)
            restored = "".join(ET.tostring(child, encoding="unicode") for child in root)
            self.assertEqual(restored, original.world)

    def test_cheeks_follow_the_plunger_and_prevent_slipping_off_a_blocked_cap(self):
        for dt in (0.002, 0.001):
            with closing(Trial(double_keeper.build(178, 1), dt=dt)) as t:
                self.assertNotIn("nose_bar", t.design.world)
                spring = t.model.body("spring_A")
                self.assertAlmostEqual(spring.mass[0], 0.09)
                for side in ("front", "rear"):
                    geom = t.model.geom(f"cheek_{side}")
                    self.assertEqual(geom.bodyid[0], spring.id)
                    self.assertAlmostEqual(abs(geom.pos[1]) - geom.size[1], 0.014)
                    self.assertAlmostEqual(geom.pos[2] + geom.size[2], 0.029)
                # Reuse the shallow witness on the deep first channel.
                with closing(Trial(double_keeper.build(160, 1))) as source:
                    commands = joint_library(source, privileged=True)["seat"][:4]
                rear = t.model.geom("cheek_rear").id
                for cmd in commands:
                    t.act(cmd)
                self.assertIn(rear, t.data.contact.geom)
                self.assertEqual(t.error, "overload")
                self.assertLess(t.data.qpos[0], 0.010)
                self.assertFalse(t.success())

    def test_front_edge_probe_hits_the_real_bar(self):
        # Descend directly over the cap's front edge. Only the added bar
        # intercepts the front of the pad before it reaches the cap.
        for dt in (0.002, 0.001):
            for seed in (160, 168):
                fixture = double_keeper.build(seed, 1)
                fixture.reference_skills = {
                    "probe": [(0, -12, 156, 0, 1250), (0, -12, 108, 0, 740), (0, -12, 71.5, 0, 710)]
                }
                with closing(Trial(fixture, dt=dt)) as t:
                    if seed == 160 and dt == 0.002:
                        commands = joint_library(t, privileged=True)["probe"]
                    for cmd in commands:
                        t.act(cmd)
                    if seed == 160:
                        self.assertFalse(t.error)
                        self.assertLess(t.data.qpos[1], -0.02)
                    else:
                        self.assertEqual(t.error, "overload")
                        self.assertIn(t.model.geom("nose_bar").id, t.data.contact.geom)
                        self.assertFalse(t.success())

    def test_shallow_stroke_meets_each_obstruction_independently(self):
        readings = {}
        for seed in (160, 161, 162):
            with closing(Trial(double_keeper.build(seed, 1))) as t:
                if seed == 160:
                    commands = joint_library(t, privileged=True)["seat"]
                t.pads = PadFeedback(t.model, t.dt)
                for command in commands:
                    t.act(command)
                self.assertFalse(t.error)
                self.assertEqual(t.success(), seed == 160)
                readings[seed] = t.pads.history
                if seed != 160:
                    stop = 36 if seed == 161 else 9
                    self.assertAlmostEqual(t.data.qpos[0] * 1000, stop, delta=0.5)
                    self.assertFalse(double_keeper.ceiling_loads(t.data).any())
        for seed, first_difference in ((161, 5), (162, 3)):
            self.assertEqual(readings[160][:first_difference], readings[seed][:first_difference])
            self.assertNotEqual(readings[160][first_difference], readings[seed][first_difference])

    @unittest.skipUnless(os.environ.get("BENCH_RENDER") == "1", "requires OpenGL")
    def test_identical_reset_views(self):
        images = {}
        for seed in range(160, 184):
            with closing(Trial(double_keeper.build(seed, 1))) as t:
                image = picture(t)
                self.assertEqual(image, images.setdefault((seed - 160) // 8, image))
        self.assertEqual(len(set(images.values())), 3)
