"""Small reproducibility checks for the local reference sensitivity worker."""

import fcntl
import json
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import mujoco as mj

from tools import check_brake_glides as glides
from tools import continuous_lab as study
from tools import refine_brake


class ContinuousLabTests(unittest.TestCase):
    def test_extra_refinements_leave_the_nominal_control_clock_unchanged(self):
        self.assertEqual(glides.FINE_STEPS[:4], glides.STEPS)
        design = glides.build("blind-brake", 0, 3)
        for dt, substeps in glides.FINE_STEPS[-2:]:
            with closing(glides.Trial(replace(design, substeps=substeps), dt=dt)) as t:
                self.assertEqual(t.dt, 0.001 / substeps)
                self.assertAlmostEqual(t.data.time, 0.2)
                start = t.ticks
                t._settle(0.01)
                self.assertEqual(t.ticks - start, 10 * substeps)
                self.assertAlmostEqual(t.data.time, 0.21)
        for invalid in (3, 0, 128, True):
            with self.assertRaisesRegex(ValueError, "power of two"):
                glides.Trial(replace(design, substeps=invalid))

    def test_cylinder_overlap_uses_axis_and_plane_pose(self):
        model = mj.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <geom type="plane" size="1 1 .01" pos="0 0 .1"/>
          <geom type="cylinder" size=".02 .012" pos="0 0 .111"/>
          <geom type="cylinder" size=".02 .012" euler="90 0 0" pos=".1 0 .121"/>
        </worldbody></mujoco>""")
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        self.assertEqual(study._plane_cylinder_mm(model, data, (0, 1)), 1.0)
        self.assertEqual(study._plane_cylinder_mm(model, data, (2, 0)), -1.0)
        self.assertIsNone(study._plane_cylinder_mm(model, data, (1, 2)))

    def test_refine_complete_prefix_without_touching_live_journal(self):
        row = {
            "index": 0,
            "version": study.VERSION,
            "status": "held",
            "factors": {"family": "mass"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "journal.jsonl"
            original = json.dumps(row) + '\n{"index":1'
            path.write_text(original)
            report = refine_brake.audit(1, path)
            self.assertEqual(report["counts"], {"held": 1})
            self.assertEqual(report["refined"], [])
            with self.assertRaisesRegex(ValueError, "complete"):
                refine_brake.audit(2, path)
            self.assertEqual(path.read_text(), original)

    def test_refinement_rejects_an_unreproduced_plan(self):
        path = Path(__file__).resolve().parents[1] / "docs/research/trials/refined-013.json"
        original = json.loads(path.read_text())
        with patch.object(refine_brake, "sample", return_value=original):
            report = refine_brake.refine(original)
            self.assertEqual(report["held"], [True, False, True, False])
            self.assertTrue(report["resolution"]["unresolved"])
            with self.assertRaisesRegex(ValueError, "commands_sha256"):
                refine_brake.refine({**original, "commands_sha256": "wrong"})

    def test_invalid_coarse_record_retains_its_reason(self):
        path = Path(__file__).resolve().parents[1] / "docs/research/trials/refined-208.json"
        row = json.loads(path.read_text())
        with patch.object(refine_brake, "sample", return_value=row):
            report = refine_brake.refine(row)
        self.assertEqual(report["held"], [None, True, True, True])
        self.assertEqual(report["invalid_reasons"], [["penetration"], [], [], []])
        self.assertFalse(refine_brake._flipped(*report["held"][:2]))
        self.assertFalse(refine_brake._flipped(False, None))
        self.assertTrue(refine_brake._flipped(False, True))

    def test_matched_factors_and_recompiled_physics(self):
        size = len(study.CONDITIONS)
        self.assertEqual(len(set(study.CONDITIONS)), 32)
        for i in range(0, size, 2):
            self.assertEqual(study.parameters(i), study.parameters(i + 1))
            self.assertNotEqual(study.parameters(i), study.parameters(i + size))
        self.assertEqual(
            {study.parameters(i)["family"] for i in range(0, 4 * size, size)},
            {"mass", "friction", "bumper", "combined"},
        )
        base = study.build("blind-brake", 0, 3)
        factors = study.parameters(0)
        changed = study.perturb(base, factors)
        self.assertEqual(base.reference_skills, changed.reference_skills)
        with closing(study.Trial(base)) as a, closing(study.Trial(changed)) as b:
            for name in ("rear_amber", "front_blue"):
                u, v = (t.model.body(name) for t in (a, b))
                self.assertAlmostEqual(v.mass[0] / u.mass[0], factors[name.split("_")[1] + "_mass"])
                self.assertAlmostEqual(v.inertia[0] / u.inertia[0], v.mass[0] / u.mass[0])
                u, v = (t.model.geom(name + "_bumper") for t in (a, b))
                self.assertAlmostEqual(v.solref[0] / u.solref[0], factors["time_constant"])
                self.assertAlmostEqual(v.solref[1] / u.solref[1], factors["damping_ratio"])
                u, v = (t.model.geom(t.model.body(name).geomadr[0]) for t in (a, b))
                self.assertAlmostEqual(v.friction[0] / u.friction[0], factors["friction"])

    def test_real_pair_reuses_one_plan(self):
        with patch.object(study, "replay", wraps=study.replay) as replay:
            row = study.sample(0)
        self.assertEqual(replay.call_count, 2)
        self.assertEqual(replay.call_args_list[0].args[1], replay.call_args_list[1].args[1])
        self.assertEqual([x["integration_ms"] for x in row["runs"]], [0.5, 0.25])
        for run in row["runs"]:
            self.assertFalse(run["invalid"])
            self.assertGreater(run["normal_impulse_ns"], 0)
        self.assertNotEqual(row["status"], "invalid")
        self.assertNotIn("score", row)
        for field in ("impacts", "refinement", "resolution"):
            self.assertNotIn(field, row)
        json.dumps(row, allow_nan=False)

    def test_invalid_is_never_an_ordinary_miss(self):
        with patch.object(
            study, "replay", return_value={"landing_mm": [0, 0], "invalid": ["speed"]}
        ):
            self.assertEqual(study.sample(1)["status"], "invalid")
        with patch.object(
            study,
            "replay",
            side_effect=[
                {"landing_mm": [50, 0], "invalid": [], "held": True},
                {"landing_mm": [53, 0], "invalid": [], "held": True},
            ],
        ):
            self.assertEqual(study.sample(1)["status"], "step_sensitive")

    def test_refinement_keeps_original_classification_and_same_commands(self):
        def replay(design, actions, dt, *, hold):
            return {
                "integration_ms": 1000 * dt / design.substeps,
                "landing_mm": [50, 0],
                "invalid": [],
                "held": dt == 0.001,
            }

        with patch.object(study, "replay", side_effect=replay) as simulate:
            row = study.sample(5, refine=True)
            self.assertEqual(row["status"], "step_sensitive")
            self.assertEqual(
                [r["integration_ms"] for r in row["runs"] + row["refinement"]],
                [0.5, 0.25, 0.125, 0.0625],
            )
            self.assertTrue(
                all(c.args[1] == simulate.call_args.args[1] for c in simulate.call_args_list)
            )
        with self.assertRaises(ValueError):
            study.sample(-1, refine=True)

    def test_refined_landing_is_unresolved_if_the_shift_exceeds_the_margin(self):
        def held(x):
            return {"held": True, "invalid": [], "landing_mm": [x, 0]}

        stable = study._resolution(held(4.0), held(5.0), [0, 0], 6)
        self.assertFalse(stable["unresolved"])
        near = study._resolution(held(4.0), held(5.5), [0, 0], 6)
        self.assertEqual(near["reasons"], ["shift_exceeds_margin"])
        self.assertEqual(near["smaller_radial_margin_mm"], 0.5)
        miss = {**held(4.0), "held": False}
        flip = study._resolution(held(4.0), miss, [0, 0], 6)
        self.assertEqual(flip["reasons"], ["classification_flip"])
        bad = {**miss, "invalid": ["speed"], "held": None}
        self.assertEqual(study._resolution(bad, bad, [0, 0], 6)["reasons"], ["invalid"])

    def test_index_thirteen_bumper_impulse_and_separation(self):
        row = study.sample(13, refine=True)
        # A boundary flip is machine-sensitive. Test the rule against the recorded
        # case and its relation to the new measurements on this particular CPU.
        path = Path(__file__).resolve().parents[1] / "docs/research/trials/refined-013.json"
        recorded = json.loads(path.read_text())
        self.assertIn("classification_flip", recorded["resolution"]["reasons"])
        self.assertEqual(
            study._resolution(*recorded["refinement"], [60, -62], 6), recorded["resolution"]
        )
        self.assertEqual(study._resolution(*row["refinement"], [60, -62], 6), row["resolution"])
        self.assertEqual([r["integration_ms"] for r in row["impacts"]], [0.5, 0.25, 0.125, 0.0625])
        for trace, run in zip(row["impacts"], row["runs"] + row["refinement"], strict=True):
            peak = trace["deepest_contact"]
            self.assertEqual(peak["penetration_mm"], run["physics"]["penetration_mm"])
            self.assertGreater(peak["normal_force_n"], 0)
            self.assertGreater(peak["step_end_s"], 0)
            self.assertEqual(len(peak["bodies"]), 2)
            self.assertTrue(all(peak["geoms"]))
        for hold, run in zip(row["holds"], row["runs"] + row["refinement"], strict=True):
            self.assertEqual(hold["steps"] * hold["integration_ms"], 250)
            self.assertEqual(hold["failed_steps"] == 0, run["held"])
            self.assertEqual(hold["first_failure"] is None, run["held"])
        for trace in row["impacts"][-2:]:
            self.assertAlmostEqual(trace["front_bumper_x_impulse_ns"], 0.0295, delta=0.002)
            self.assertAlmostEqual(trace["blue_exit_x_m_s"], 0.400, delta=0.03)
            self.assertAlmostEqual(trace["separation_speed_m_s"], 0.124, delta=0.035)
        json.dumps(row, allow_nan=False)

    def test_pause_resume_recover_partial_and_exclude_second_writer(self):
        def fake(index):
            return {
                "index": index,
                "version": study.VERSION,
                "seed": index,
                "level": 3,
                "status": "held",
                "step_shift_mm": 0.1,
                "factors": study.parameters(index),
            }

        with tempfile.TemporaryDirectory() as folder, patch.object(study, "sample", fake):
            out = Path(folder)
            journal = out / "journal.jsonl"
            self.assertEqual(study.worker(out, interval=0, samples=2)["pairs"], 2)
            with journal.open("ab") as f:
                f.write(b'{"index":')
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    study.worker(out, interval=0, samples=1)
            stop = out / "STOP"
            stop.touch()
            self.assertEqual(study.worker(out, interval=0, samples=1)["pairs"], 2)
            stop.unlink()
            result = study.worker(out, interval=0, samples=1)
            self.assertEqual(result["counts"], {"held": 3})
            self.assertEqual(result, json.loads((out / "summary.json").read_text()))
            self.assertEqual(
                [json.loads(s)["index"] for s in journal.read_text().splitlines()], [0, 1, 2]
            )
