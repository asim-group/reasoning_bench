"""Independent mass, motion, energy and release tests for Pendulum Dock."""

import unittest
from contextlib import closing

import numpy as np
from lab import pendulum_dock as dock
from lab.core import Trial

from tools.check_pendulum import (
    STEPS,
    TASK,
    clearance,
    idle,
    measure,
    pivot,
    probe_prefix,
    probe_run,
    reference,
    ring,
    shell,
)


class PendulumPhysicsTests(unittest.TestCase):
    def test_equal_appearance_and_mass_but_distinct_ballast(self):
        renders = []
        periods = []
        for seed in (0, 1):
            design = dock.build(TASK, seed, 3)
            _, depth = dock.layout(seed, 3)
            with closing(Trial(design)) as t:
                self.assertFalse(t.success())
                self.assertFalse(t.error)
                m, d = t.model, t.data
                renders.append(
                    (
                        d.geom_xpos.copy(),
                        d.geom_xmat.copy(),
                        m.geom_size.copy(),
                        m.geom_matid.copy(),
                        m.geom_rgba.copy(),
                    )
                )
                self.assertAlmostEqual(m.body("cart").mass[0], 0.26)
                self.assertAlmostEqual(m.body("cart").subtreemass[0], 0.35)
                np.testing.assert_allclose(2000 * m.geom("bar").size, [24, 16, 84])
                # The bearing ends flush with the housing. The 12 mm deep
                # insert sits entirely inside the 13 mm inner width in Y.
                axle, bar = m.geom("axle"), m.geom("bar")
                face = d.geom_xpos[axle.id, 1] - axle.size[1]
                self.assertGreaterEqual(face + 1e-10, d.geom_xpos[bar.id, 1] + bar.size[1])
                self.assertGreaterEqual(depth - 12, 1.5)
                self.assertLessEqual(depth + 12, 84 - 1.5)
                assembled, measured = shell(depth), pivot(m, d)
                self.assertAlmostEqual(assembled["com_mm"], measured["length_m"] * 1000)
                self.assertAlmostEqual(
                    assembled["expected_pivot_kg_m2"], measured["pivot_kg_m2"], places=12
                )
                periods.append(measured["linear_period_s"])
        for a, b in zip(*renders, strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertGreater(abs(periods[0] - periods[1]), 0.14)

    def test_parked_native_and_frictionless_recoil(self):
        for seed in (0, 1):
            design = dock.build(TASK, seed, 3)
            for condition in ("parked", "gliding", "native"):
                with self.subTest(seed=seed, condition=condition):
                    coarse, fine = [ring(design, dt, condition=condition) for dt in STEPS]
                    self.assertLess(abs(coarse["period_ms"] - fine["period_ms"]), 0.05)
                    self.assertLess(
                        fine["max_energy_defect_fraction"],
                        0.6 * coarse["max_energy_defect_fraction"],
                    )
                    for row in (coarse, fine):
                        self.assertLess(row["max_energy_defect_fraction"], 0.005)
                        self.assertGreater(row["lost_uj"], 0)
                        self.assertGreater(row["remaining_uj"], 0)
                        if condition != "native":
                            self.assertLess(abs(row["period_error_fraction"]), 0.0004)
                        else:
                            self.assertLess(row["max_travel_mm"], 0.001)
                        if condition == "gliding":
                            self.assertLess(row["peak_net_momentum_kg_m_s"], 2e-8)
                            self.assertGreater(row["max_travel_mm"], 0.3)

    def test_no_startup_drift_or_premature_timeout(self):
        for seed in (0, 1):
            row = idle(dock.build(TASK, seed, 3), STEPS[0])
            self.assertFalse(row["reason"])
            self.assertFalse(row["timer_started"])
            self.assertEqual(row["contacts"], 0)
            self.assertGreater(row["elapsed_ms"], 5000)
            self.assertLess(abs(row["travel_mm"]), 1e-6)
            self.assertLess(abs(row["swing_deg"]), 1e-6)

    def test_full_working_arc_is_clear_until_actual_post_contact(self):
        row = clearance(dock.build(TASK, 0, 3))
        self.assertGreater(row["poses"], 4000)
        self.assertEqual(row["contact_poses"], 0)
        self.assertEqual(row["post_penetration_at_x_plus_minus_168_05_mm"], [0.05, 0.05])

    def test_release_is_stable_and_the_same_commands_fail_on_the_other_cart(self):
        for seed in (0, 1):
            commands = reference(seed, 3)
            coarse, fine = [measure(seed, 3, seed, commands, dt) for dt in STEPS]
            self.assertEqual(coarse["commands_sha256"], fine["commands_sha256"])
            self.assertLess(abs(fine["error_mm"] - coarse["error_mm"]), 0.1)
            for row in (coarse, fine):
                self.assertEqual(row["outcome"], "success")
                self.assertTrue(row["journey"]["handle_contact"])
                self.assertLessEqual(row["journey"]["elapsed_ms"], dock.DEADLINE[2])
                self.assertEqual(row["physics"]["warnings"], 0)
                self.assertFalse(row["physics"]["external"])
                self.assertEqual(row["pendulum_contact_ms"], 0)
                hold = row["last_250ms"]
                self.assertEqual(hold["duration_ms"], 250)
                self.assertEqual(hold["peak_hand_force_n"], 0)
                self.assertGreaterEqual(hold["min_aperture_mm"], 45)
                self.assertLess(hold["peak_angle_deg"], 1)
                self.assertLess(hold["peak_rate_rad_s"], 0.21)
                self.assertLess(hold["peak_error_mm"], 2.5)
                self.assertLess(hold["peak_speed_mm_s"], 5)
                self.assertLess(row["coast_peak_deg"], 1)
                self.assertLess(row["coast_max_drift_mm"], 0.01)
            swapped = measure(1 - seed, 3, seed, commands, STEPS[0])
            self.assertEqual(swapped["outcome"], "plan_ended")
            # The deep profile still delivers the shallow cart to its target.
            # The converse can also miss the cart tolerance by about 0.1 mm.
            if seed == 0:
                self.assertLess(abs(swapped["error_mm"]), 2.5)
            self.assertGreater(abs(swapped["final_angle_deg"]), 10)

    def test_waiting_while_gripping_times_out_mid_command(self):
        commands = reference(0, 3)
        delayed = [*commands[:-1], commands[-2][:-1] + [5000]]
        for dt in STEPS:
            row = measure(0, 3, 0, delayed, dt)
            self.assertEqual(row["outcome"], "transport_deadline")
            self.assertEqual(row["journey"]["elapsed_ms"], dock.DEADLINE[2] + row["integration_ms"])

    def test_submillimeter_probe_only_free_on_departure_clock(self):
        path = probe_prefix([reference(i, 3) for i in (0, 1)])
        readings = []
        for seed in (0, 1):
            baseline = probe_run(seed, STEPS[0], path)
            strict = probe_run(seed + dock.CONTACT_START, STEPS[0], path)
            self.assertEqual(baseline["executed"], 8)
            self.assertLess(baseline["peak_probe_travel_mm"], 0.5)
            self.assertIsNone(baseline["elapsed_ms"])
            self.assertGreater(strict["elapsed_ms"], 1000)
            self.assertEqual(
                baseline["after_eight"]["stripe_x_mm"], strict["after_eight"]["stripe_x_mm"]
            )
            readings.append(baseline["after_eight"]["stripe_x_mm"])
        self.assertGreater(abs(readings[0] - readings[1]), 5.5)
