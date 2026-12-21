"""Verify the adaptive controller's probe, then vary only horizontal registration.

    python -m tools.check_dock_transfer runs/continuous/pendulum-adaptive-001 --out runs/offsets.json

The policy uses the side frame only after three strokes. Hold its grip feedback
fixed and perturb that one image. Grade each new sequence from a fresh reset.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from lab.experiment import run
from lab.pendulum_dock import CONTACT_START
from PIL import Image

from examples.pendulum_adaptive import Policy


def reconstruct(record, frame, shift):
    actor = Policy()
    observed = {"prompt": record["prompt"]}
    commands = [actor.act(observed) for _ in range(3)]
    # Just the mean forces used by this policy. No other history, hidden
    # measurements or subsequent exposures enter the reconstructed decision.
    forces = record["pad_history"][2]["normal_n"]
    if record["seed"] >= CONTACT_START:
        forces = [round(v, 1) for v in forces]
    observed.update(rgb_side=np.roll(frame, shift, axis=1), pad_history=[{"normal_n": forces}])
    commands.extend(actor.act(observed) for _ in range(3))
    if actor.act(observed) != "stop":
        raise ValueError("Unexpected policy horizon")
    return commands, actor.estimate_mm


def audit(folder):
    meta = json.loads((folder / "run.json").read_bytes())
    if (
        meta["task"] != "pendulum-dock"
        or meta["policy"] != "custom/pendulum_adaptive.py:Policy"
        or not meta["camera_only"]
        or meta["interface"] != "servo"
    ):
        raise ValueError("Expected the adaptive Pendulum Dock servo run with saved images")
    results = []
    for seed, case in zip(meta["seeds"], meta["case_ids"], strict=True):
        if case != f"pendulum-dock-{seed:04d}":
            raise ValueError("Invalid case")
        row = json.loads((folder / case / "episode.json").read_bytes())
        png = folder / case / "observation-3-1.png"
        digest = hashlib.sha256(png.read_bytes()).hexdigest()
        if digest != row["calls"][3]["image_sha256"][1] or row["seed"] != seed:
            raise ValueError("Archived probe mismatch")
        with Image.open(png) as im:
            frame = np.array(im.convert("RGB"))
        raw = [entry["action"] for entry in row["trajectory"]]
        for shift in (0, -1, 1):
            commands, estimate = reconstruct(row, frame, shift)
            if not shift and commands != raw:
                raise ValueError("Failed to reconstruct the recorded motor commands")
            measured = run(
                meta["task"],
                seed,
                meta["level"],
                interface="servo",
                model=meta["policy"],
                actions=commands,
                camera_only=True,
            )
            if measured["scene"] != row["scene"] or (
                not shift and measured["final"] != row["final"]
            ):
                raise ValueError("Changed fixture or nominal outcome")
            results.append(
                {
                    "seed": seed,
                    "probe_sha256": digest,
                    "shift_px": shift,
                    "estimate_mm": round(estimate, 4),
                    "success": measured["success"],
                    "final": measured["final"]["measurements"],
                }
            )
    return {
        "scope": "Horizontal offset of the side camera probe only. All other inputs fixed. No change to MuJoCo dynamics or grading.",
        "trials": results,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    opts = cli.parse_args()
    report = audit(opts.folder)
    opts.out.parent.mkdir(exist_ok=True, parents=True)
    with opts.out.open("x") as f:
        print(json.dumps(report, indent=2, allow_nan=False), file=f)
