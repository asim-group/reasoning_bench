"""Audit saved rail policy frames and freeze commands for timestep comparisons."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from lab.cli import _logs, _summary
from lab.experiment import run
from lab.reversing_rail import layout
from PIL import Image

from examples.reversing_rail import Gentle, Slotted

POLICIES = {
    "custom/reversing_rail.py:Gentle": Gentle,
    "custom/reversing_rail.py:Slotted": Slotted,
}


def audit(folder):
    rows = _logs(folder)
    summary = _summary(list(rows.values()))
    if summary != json.loads((folder / "summary.json").read_bytes()):
        raise ValueError("Inconsistent recorded summary")
    results = []
    for case, row in rows.items():
        seed = row["seed"]
        if (row["task"], row["level"]) != ("reversing-rail", 3) or row["model"] not in POLICIES:
            raise ValueError("Expected a level 3 Reversing Rail Gentle or Slotted recording")
        policy = POLICIES[row["model"]]()
        actions, digests = [], []
        gain = None
        for i, (call, entry) in enumerate(zip(row["calls"], row["trajectory"], strict=True)):
            hashes = call["image_sha256"]
            if len(hashes) != 2:
                raise ValueError("Expected two camera images")
            for j, digest in enumerate(hashes):
                path = folder / case / f"observation-{i}-{j}.png"
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Incorrect image in {case}")
            with Image.open(path) as im:
                obs = {"prompt": row["prompt"], "rgb_side": np.array(im)}
            if i == 4:
                gain = policy.drive(obs)
            action = policy.act(obs)
            if action != call["response"] or action != entry["action"]:
                raise ValueError(f"Image policy mismatch on {case}")
            actions.append(action)
            digests.extend(hashes)
        if gain is None:
            raise ValueError("Incomplete probe")
        target, actual, _ = layout(seed)
        fine = run(
            row["task"],
            seed,
            3,
            interface="servo",
            model=row["model"],
            fitted_pads=row.get("fitted_pads", False),
            actions=actions,
            rgb=True,
            dt=0.001,
        )
        results.append(
            {
                "seed": seed,
                "target_mm": target,
                "measured_gain": gain,
                "actual_gain": actual,
                "commands_sha256": hashlib.sha256(json.dumps(actions).encode()).hexdigest(),
                "images_sha256": hashlib.sha256("".join(digests).encode()).hexdigest(),
                "reason": row["reason"],
                "fine_reason": fine["reason"],
                "final": row["final"]["measurements"],
                "fine_final": fine["final"]["measurements"],
            }
        )
    return {
        "scope": "Saved side frames drive the original policy. Frozen motor replay halves the integration step from 0.5 to 0.25 ms. Each image digest covers ordered, concatenated PNG SHA-256 hex strings.",
        "summary": summary,
        "episodes": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.folder)
    with args.out.open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)
