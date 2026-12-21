"""Audit Balance v5 level 4 heaviest-ID leakage in the legacy camera interface.

Run this module directly to record all 80 episodes. Run with a saved JSON file
to re-score the rounded sensor vectors offline. The diagnostic only tests
identification. It neither places a cube nor claims a task success rate.
"""

import json
import sys
from contextlib import closing

import numpy as np


def probe(obs):
    """Read only legacy public observations. Values already have six decimals."""
    if "robot" not in obs or "proprio" not in obs:
        raise ValueError("This camera contract withholds arm telemetry")
    return [round(1e6 * obs["proprio"][2]), round(1e6 * obs["robot"]["qvel"][1])]


def record():
    from balance.control import BalanceTrial
    from balance.layout import PROMPT, cases

    from reasoning_bench.presets import PRESETS
    from reasoning_bench.protocol import observation

    rows = []
    for split in ("dev", "test"):
        for case in cases(split=split, level=4):
            with closing(BalanceTrial(case.layout, arm=PRESETS["panda"])) as trial:
                trial.robot = "panda"
                readings = []
                for i in range(3):
                    trial.step(f"probe {i} 110")
                    if trial.done:
                        raise ValueError(f"{case.id} ended early with {trial.reason}")
                    obs = observation(
                        trial,
                        "discrete",
                        PROMPT,
                        i + 1,
                        False,
                        True,
                        task="balance",
                        camera_only=True,
                    )
                    if "needle_deg" in obs:
                        raise ValueError("Expected camera-only observations")
                    readings.append(probe(obs))
                # Ground truth is used only after all three measurements are recorded.
                rows.append(
                    [case.id, int(np.argmax(case.layout.masses)), *np.array(readings).T.tolist()]
                )
    return rows


def score(rows):
    if not rows:
        raise ValueError("No trials to audit")
    correct = np.array([row[1] for row in rows])
    summary = {"episodes": len(rows)}
    for index, key in [(2, "tip_z_um"), (3, "joint2_speed_urad_s")]:
        x = np.array([r[index] for r in rows])
        rounded = np.rint(x / 1000)
        heavy = x[np.arange(len(x)), correct]
        distractor = x[np.arange(3)[None, :] != correct[:, None]]
        summary[key] = {
            "argmin_hits": int(np.sum(np.argmin(x, axis=1) == correct)),
            "rounded_argmin_hits": int(np.sum(np.argmin(rounded, axis=1) == correct)),
            "rounded_argmin_ties": int(
                np.sum((rounded == rounded.min(1, keepdims=True)).sum(1) > 1)
            ),
            "heavy_max": int(heavy.max()),
            "other_min": int(distractor.min()),
        }
    return summary


def report(rows):
    return {
        "task": "balance-v5",
        "level": 4,
        "robot": "panda",
        "view": "legacy --camera-only",
        "commands": [f"probe {i} 110" for i in range(3)],
        "metric": "heaviest ID by argmin, no placement attempted",
        "coarse": "nearest mm or nearest 0.001 rad/s",
        "summary": score(rows),
        "columns": ["case", "heaviest_id", "tip_z_um_by_id", "joint2_speed_urad_s_by_id"],
        "rows": rows,
    }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as src:
            data = json.load(src)
        if score(data["rows"]) != data["summary"]:
            raise ValueError("Saved summary disagrees with sensor readings")
        print(json.dumps(data["summary"], indent=2))
    else:
        print(json.dumps(report(record()), separators=(",", ":")))
