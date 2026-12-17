"""Measure the effect of ignoring ballast, even with exact knowledge of the masses."""

import argparse
import json
from collections import Counter
from contextlib import closing
from dataclasses import replace

from balance.control import BalanceOracle, BalanceTrial
from balance.layout import SUITES, cases

from reasoning_bench.presets import PRESETS


def check(split):
    outcomes = Counter()
    pairs = Counter()
    for case in cases(split, level=4):
        # Give this controller the right cube, its mass and the reference motion.
        # Its only error is assuming a centred trim weight.
        policy = BalanceOracle(replace(case.layout, trim_x=0.0))
        with closing(BalanceTrial(case.layout, arm=PRESETS["panda"])) as trial:
            trial.step(policy.act({}))
            outcomes[trial.reason] += 1
            pairs[case.seed] += int(trial.result()["success"])
    return {
        "task": "balance",
        "level": 4,
        "split": split,
        "robot": "panda",
        "privileged": True,
        "omitted_variable": "trim_x",
        "episodes": sum(outcomes.values()),
        "outcomes": dict(outcomes),
        "pairs": len(pairs),
        "pairs_solved": sum(n == 2 for n in pairs.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SUITES, default="smoke")
    print(json.dumps(check(parser.parse_args().split), indent=2))
