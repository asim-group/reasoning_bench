"""Cross-check analytical pin distances against the compiled guide geometry."""

import unittest
from contextlib import closing

import mujoco as mj
import numpy as np
from lab.bayonet import build
from lab.bayonet_load import fixture, pattern
from lab.bayonet_trace import Lock
from lab.core import Trial

from tools.audit_bayonet_ledge import ShallowContact, Trace, clearance, geometry


class BayonetLedgeTests(unittest.TestCase):
    def test_signed_gap_includes_pin_radius_and_sector_corner(self):
        for seed in (128, 130):
            with closing(Trial(build(seed, 3))) as trial:
                m, d = trial.model, trial.data
                side = fixture(seed)[0]
                gate = (52, 85.7) if pattern(seed) & 1 else (88.2, 96)
                for shape, centre, width, lo, hi in (
                    ("ledge", 12.5, 2, 87.1, 87.9),
                    ("gate", 17, 1.2, *gate),
                ):
                    for offset, z in ((0, hi + 3.55), (0, lo - 3.45), (8.5, 84), (10, 87.9)):
                        d.qpos[0] = (z - 96) / 1000
                        d.qpos[1] = side * np.deg2rad(centre + offset)
                        mj.mj_forward(m, d)
                        gap = clearance(centre + offset, z, centre, width, lo, hi)
                        for i in range(2):
                            a = m.geom(f"lug{i}").id
                            b = m.geom(f"{shape}{i}_0").id
                            dist = mj.mj_geomDistance(m, d, a, b, 0.05, None) * 1000
                            # Fixture centres are rounded to the MJCF precision.
                            self.assertAlmostEqual(dist, gap, delta=0.0001)

    def test_two_clear_corridors_and_a_blocked_pass(self):
        yaw = np.deg2rad(np.linspace(0, 55, 551))
        for z, bits, margin in ((91.6, 3, 0.2), (83.5, 0, 0.1)):
            path = np.column_stack((np.full_like(yaw, (z - 96) / 1000), -yaw))
            data = geometry(path, -1, bits)
            for i in range(2):
                self.assertAlmostEqual(data[f"ledge{i}"]["min_mm"], margin)
                self.assertGreater(data[f"ledge{i}"]["swept_mm"], 0)
                self.assertEqual(data[f"gate{i}"]["cross_z_mm"], z)
                self.assertGreater(data[f"gate{i}"]["swept_mm"], 0)
            wrong = geometry(path, -1, 3 - bits)
            self.assertLess(wrong["gate0"]["min_mm"], 0)

    def test_hidden_intersection_not_certified_and_unpassed_gate(self):
        # Raising the pin 10 mm at the centre of a ledge must cross its solid.
        path = np.array([[-0.013, np.deg2rad(12.5)], [-0.003, np.deg2rad(12.5)]])
        data = geometry(path, 1, 3)
        self.assertGreater(data["ledge0"]["min_mm"], 0)
        self.assertLess(data["ledge0"]["swept_mm"], 0)
        self.assertIsNone(data["gate0"]["cross_z_mm"])

    def test_firm_variant_changes_only_guide_response(self):
        with closing(Trial(build(128, 3))) as trial:
            model = trial.model
            original = model.geom_solref.copy()
            Trace().start(trial)
            np.testing.assert_array_equal(original, model.geom_solref)
            trace = Trace(firm=True)
            trace.start(trial)
            updated = np.flatnonzero(model.geom_solref[:, 0] != original[:, 0])
            self.assertEqual(len(updated), 8)
            self.assertTrue(all(model.geom(i).name.startswith(("gate", "ledge")) for i in updated))
            # Directly check one contact in a deliberately offset static pose.
            trial.data.qpos[0] = -0.00465
            trial.data.qpos[1] = -np.deg2rad(12.5)
            mj.mj_forward(model, trial.data)
            contacts = [c for c in trial.data.contact if model.geom("ledge0_0").id in c.geom]
            self.assertTrue(contacts)
            self.assertAlmostEqual(contacts[0].solref[0], 0.001)

    def test_rim_load_does_not_commit_until_flat_contact(self):
        # The first pose is the archived, rounded end of Astra 128 command 8.
        # This checks static contact classification only. The force during the
        # actual motion is different because the hand is still gripping.
        with closing(Trial(build(128, 3))) as t:
            trace = ShallowContact(False)
            trace.start(t)
            lock = Lock(t, trace.step)
            t.used = 8
            t.data.qpos[:2] = [-0.004263, np.deg2rad(-56.7454)]
            mj.mj_forward(t.model, t.data)
            lock(t)
            rim = trace.summary(t.dt * 1000)
            self.assertGreater(rim["peak_vertical_n"], 0.05)
            self.assertGreater(rim["max_normal_z"], 0.93)
            self.assertLess(rim["max_normal_z"], 0.94)
            self.assertEqual(rim["peak_flat_normal_n"], 0)
            self.assertGreater(lock.gauge.edge, 0.05)
            self.assertIsNone(lock.gauge.choice)

            t.data.qpos[:2] = [-0.004499, np.deg2rad(-68)]
            mj.mj_forward(t.model, t.data)
            lock(t)
            self.assertEqual(lock.gauge.choice, "shallow")
            self.assertEqual(lock.gauge.edge, 0)
            self.assertGreater(trace.summary(t.dt * 1000)["peak_flat_normal_n"], 0.05)
