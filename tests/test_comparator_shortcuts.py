"""Audit shortcut accuracy on each uniform six-case mechanical comparator block."""

import json
import unittest
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from itertools import product
from unittest.mock import patch

from lab.cameras import snapshot
from lab.comparator import build
from lab.core import Trial
from lab.experiment import completion_prompt, decision_request, run, sense
from lab.keeper import PadMonitor

from examples.comparator_sweep import BlindSweep, SingleSweep

# Independent offline calibration. First depress by 11.5 mm at the center.
_START = (
    (-0.1946, 0.293545, 0.015453, -2.370913, -0.009735, 2.664406, 0.614239, 0, 1200),
    (-0.193655, 0.357431, 0.014066, -2.363268, -0.012043, 2.720639, 0.615982, 0, 600),
)
# Move to a single gauge, then try 17.25, 20.75 and 24.25 mm in turn.
_PROBE = {
    "front": (
        (-0.190572, 0.376334, 0.014465, -2.329034, -0.01258, 2.705303, 0.619681, 0, 510),
        (-0.190299, 0.391052, 0.014095, -2.326579, -0.013058, 2.717564, 0.620031, 0, 510),
        (-0.190127, 0.400071, 0.013862, -2.324953, -0.013342, 2.724957, 0.62024, 0, 510),
        (-0.18995, 0.409134, 0.013626, -2.323228, -0.013621, 2.732294, 0.620446, 0, 510),
    ),
    "rear": (
        (-0.196844, 0.338714, 0.013654, -2.397072, -0.011491, 2.735733, 0.611991, 0, 510),
        (-0.196561, 0.354112, 0.013264, -2.394559, -0.012011, 2.748617, 0.612374, 0, 510),
        (-0.19638, 0.363543, 0.013018, -2.392896, -0.01232, 2.756385, 0.612603, 0, 510),
        (-0.196193, 0.373019, 0.012767, -2.391133, -0.012623, 2.764097, 0.612829, 0, 510),
    ),
}
_REAR_ONLY = (
    (-0.207821, 0.27989, 0.012209, -2.502637, -0.009597, 2.782492, 0.598297, 0, 940),
    (-0.209069, 0.209149, 0.013968, -2.510748, -0.007085, 2.719867, 0.596456, 0, 710),
)


def visible_request(t, history):
    """Include serialized signed zero, visible poses and camera inputs without a GPU."""
    request = decision_request(t, history, "servo", None, camera_only=True)
    state = sha256(json.dumps((request, snapshot(t)), allow_nan=False).encode())
    visible = t.model.geom_group != 5
    state.update(t.data.geom_xpos[visible].tobytes())
    state.update(t.data.geom_xmat[visible].tobytes())
    return state.digest()


def best_correct(keys, labels):
    """Optimal classification by majority vote within each observation class."""
    bins = defaultdict(Counter)
    for key, label in zip(keys, labels, strict=True):
        bins[key][label] += 1
    return sum(max(counts.values()) for counts in bins.values())


def one_bit_codes(readings):
    """Every deterministic mapping from one side's values to one bit."""
    values = sorted(set(readings))
    for bits in product((0, 1), repeat=len(values)):
        encode = dict(zip(values, bits, strict=True))
        yield [encode[value] for value in readings]


class ComparatorShortcutTests(unittest.TestCase):
    def depths(self, t):
        # The evaluator derives ground truth from the actual steel surfaces.
        ear = t.model.geom("latch_ear")
        bottom = t.data.geom_xpos[ear.id, 2] - ear.size[2]
        pair = []
        for end in ("front", "rear"):
            limits = []
            for side in ("left", "right"):
                stop = t.model.geom(f"{end}_{side}_stop")
                top = t.data.geom_xpos[stop.id, 2] + stop.size[2]
                limits.append(round(float(1000 * (bottom - top)), 3))
            self.assertEqual(*limits)
            pair.append(limits[0])
        return tuple(pair)

    def unilateral(self, seed, end):
        with closing(Trial(build(seed, 1))) as t:
            t.pads = t.pad_monitor = PadMonitor(t, "guard")
            t.design.prompt = completion_prompt(t.design.prompt, "withdraw-80mm")
            t.design.prompt += t.pad_monitor.description()
            pair = self.depths(t)
            history = []
            views = [visible_request(t, history)]
            with patch.object(t.arm, "solve", side_effect=AssertionError("online IK")):
                for command in _START + _PROBE[end]:
                    t.act(list(command))
                    self.assertFalse(t.error)
                    self.assertIsNone(t.pad_monitor.interruption)
                    history.append({"action": list(command), "after": sense(t)})
                    views.append(visible_request(t, history))
                    # The only decision is when to stop pushing on this side.
                    if sum(t.pads.history[-1]["normal_n"]) > 10:
                        break
            self.assertGreater(sum(t.pads.history[-1]["normal_n"]), 10)
            stops = {
                t.model.geom(int(g)).name
                for c in t.data.contact
                for g in c.geom
                if t.model.geom(int(g)).name.endswith("_stop")
            }
            self.assertEqual(stops, {f"{end}_left_stop", f"{end}_right_stop"})
            return pair, tuple(views)

    def test_unilateral_transcripts_and_binary_encoders(self):
        reset = None
        for start in (224, 230):
            labels, pairs = [], []
            for side, end in enumerate(("front", "rear")):
                transcripts, readings = [], []
                for i in range(6):
                    pair, views = self.unilateral(start + i, end)
                    if reset is None:
                        reset = views[0]
                    self.assertEqual(reset, views[0])
                    readings.append(pair[side])
                    transcripts.append(views)
                    if side == 0:
                        gap = abs(pair[0] - pair[1])
                        self.assertTrue(gap <= 1 or gap >= 3)
                        labels.append(gap <= 1)
                        pairs.append(pair)
                    else:
                        self.assertEqual(pairs[i], pair)
                # All three real stop heights are detectable. Neither height
                # nor the complete unilateral transcript resolves the route.
                self.assertEqual(len(set(readings)), 3)
                self.assertEqual(len(set(transcripts)), 3)
                self.assertEqual(len(set(zip(readings, transcripts, strict=True))), 3)
                self.assertEqual(best_correct(readings, labels), 3)
                self.assertEqual(best_correct(transcripts, labels), 3)

            front, rear = zip(*pairs, strict=True)
            self.assertEqual(best_correct(pairs, labels), 6)
            # Even independently chosen one-bit encoders followed by the
            # best possible decoder cannot distinguish every pair.
            optimum = max(
                best_correct(zip(a, b, strict=True), labels)
                for a in one_bit_codes(front)
                for b in one_bit_codes(rear)
            )
            self.assertEqual(optimum, 5)

    def test_blind_rear_stroke_hits_the_half_score_baseline(self):
        for start in (224, 230):
            results = Counter()
            for seed in range(start, start + 6):
                with closing(Trial(build(seed, 1))) as t:
                    for command in _START + _REAR_ONLY:
                        t.act(list(command))
                        if t.error:
                            break
                    if t.error:
                        results[t.error] += 1
                        continue
                    for _ in range(round(0.25 / t.dt)):
                        t._step()
                        self.assertTrue(t.success())
                        self.assertGreaterEqual(t.arm.tip(t.data)[2], 0.08)
                    results["success"] += 1
            self.assertEqual(results, Counter(success=3, wrong_bin=3))

    def test_passive_slip_can_route_without_observations(self):
        # Both fixtures have the same front stop. The deeper sweep lets
        # the hand catch the edge of just one cap in the off-center grip.
        def commands(actor):
            path = [actor.act(None) for _ in actor.path]
            self.assertEqual(actor.act(None), "stop")
            return path

        two = commands(BlindSweep())
        one = commands(SingleSweep())
        for seed, path, reason in (
            (231, two, "success"),
            (235, two, "success"),
            (235, one, "wrong_bin"),
        ):
            with self.subTest(seed=seed, commands=len(path)):
                result = run(
                    "spring-latch",
                    seed,
                    1,
                    model="custom",
                    interface="servo",
                    rgb=False,
                    pad_monitor="guard",
                    actions=path,
                )
                self.assertEqual(result["reason"], reason)
                for step in result["trajectory"]:
                    self.assertIsNone(step["after"]["pads"]["interruption"])
