"""The task generator consumes data and verifies every proposed load path."""

import json
import unittest
from contextlib import closing
from unittest.mock import patch

from lab import designer
from lab.core import Trial


class DesignerTests(unittest.TestCase):
    def test_examples_are_reproducible_and_stable_at_half_step(self):
        for level in (1, 2, 3):
            with self.subTest(level=level):
                blueprint = designer.example(0, level)
                self.assertEqual(blueprint, designer.example(0, level))
                design = designer.build(json.loads(json.dumps(blueprint)))
                self.assertEqual(len(design.reference), 2 * (level + 2))
                self.assertNotIn(design.reference[0], design.prompt)
                with closing(Trial(design, dt=0.001)) as t:
                    for command in design.reference:
                        self.assertFalse(t.success())
                        t.act(command)
                        self.assertFalse(t.error)
                    self.assertTrue(t.success())
                    t._settle(0.6)
                    self.assertTrue(t.success())
                    self.assertFalse(t.external)
                    self.assertGreater(t.contacts, 0)
                    self.assertLess(t.penetration, 0.002)
                    self.assertLess(t.peak_speed, 1.0)

    def test_alternate_solution_counts_and_no_cached_state_leaks(self):
        blueprint = designer.example(0, 1)
        # Keep the long base and exchange the two caps on the fork.
        design = designer.build(blueprint)
        action = design.reference
        action[2], action[4] = action[4], action[2]
        with closing(Trial(design)) as t:
            for stroke in action:
                t.act(stroke)
            self.assertTrue(t.success())
        again = designer.build(blueprint)
        self.assertNotEqual(again.reference, action)

    def test_no_geometry_injection_or_override_of_scoring(self):
        invalid = []
        for field, value in (
            ("seed", True),
            ("level", 0),
            ("version", 2),
            ("height_mm", 3.1),
            ("feet_mm", [-10, 10]),
            ("forks", -1),
            ("reference", ["solve"]),
        ):
            invalid.append({**designer.example(1, 1), field: value})
        for field, value in (
            ("finish", '"><include file="foo"/>'),
            ("mass_g", float("nan")),
            ("length_mm", 5000),
            ("xml", "<script/>"),
        ):
            b = designer.example(1, 1)
            b["beams"][0][field] = value
            invalid.append(b)
        for i, b in enumerate(invalid):
            with self.subTest(case=i), self.assertRaises(ValueError):
                designer.build(b)

    def test_impossible_contacts_overlap_and_unsafe_assembly_order(self):
        wrong_counts = designer.example(0, 1)
        wrong_counts["bridges"] = 1
        overlap = designer.example(0, 2)
        for site in overlap["sites"]:
            if site["tier"] == 2:
                site["y_mm"] = overlap["feet_mm"][0]
        # The completed structure would be balanced. The first 180 g cap
        # would topple a 65 g base long before a second cap could help.
        unsafe = designer.example(0, 1)
        for beam in unsafe["beams"]:
            if beam["length_mm"] > 100:
                beam["mass_g"] = 65
            else:
                beam.update(mass_g=180, length_mm=40)
        for b in (wrong_counts, overlap, unsafe):
            with self.subTest(blueprint=b), self.assertRaises(ValueError):
                designer.build(b)

    def test_novel_model_geometry_is_verified_without_receiving_a_plan(self):
        # Two independent lower piers, one shared deck and an offset cap.
        # Neither offline four-beam example has this contact graph.
        fields = {
            "height_mm": 31,
            "feet_mm": [-48, 48],
            "sites": [
                {"tier": 1, "y_mm": -47},
                {"tier": 3, "y_mm": 14},
                {"tier": 2, "y_mm": 2},
                {"tier": 1, "y_mm": 50},
            ],
            "beams": [
                {"length_mm": l, "mass_g": g, "finish": finish}
                for l, g, finish in (
                    (52, 100, "teal"),
                    (63, 80, "amber"),
                    (143, 162, "blue"),
                    (44, 95, "ivory"),
                )
            ],
            "forks": 0,
            "bridges": 1,
        }
        with patch.object(designer.agents, "ask", return_value=(fields, "model")) as ask:
            result = designer.propose("model", 19, 2, feedback="Prefer an asymmetric top.")
            self.assertIn("asymmetric", ask.call_args.args[2])
            self.assertEqual(set(ask.call_args.args[3]["properties"]), set(fields))
        self.assertEqual(result, {**fields, "level": 2, "seed": 19, "version": 1})
        self.assertEqual(len(designer.build(result).reference), 8)
        with (
            patch.object(designer.agents, "ask", return_value=({**fields, "seed": 0}, "model")),
            self.assertRaises(ValueError),
        ):
            designer.propose("model", 19, 2)
