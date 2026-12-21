"""Replay a registered Pendulum Dock run with individual sensor channels exchanged.

    python -m tools.check_dock_sensing runs/registered --out runs/sensing.json

The two loads share the same target, camera placements and probing commands.
The images come from actual policy calls. Substitute the other load's image or
pad readings at the decision point, then execute from the original reset.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from lab.experiment import run
from lab.pendulum_dock import CONTACT_PROFILE
from lab.pendulum_optics import shifted
from PIL import Image

from examples.pendulum_adaptive import Policy as Fixed
from examples.pendulum_registered import Policy as Registered

POLICY = "custom/pendulum_registered.py:Policy"


def load_probes(folder):
    meta = json.loads((folder / "run.json").read_bytes())
    seeds = meta["seeds"]
    if (
        meta["task"] != "pendulum-dock"
        or meta["policy"] != POLICY
        or not meta["camera_only"]
        or meta["interface"] != "servo"
        or not seeds
        or len(set(seeds)) != len(seeds)
        or any(not shifted(s) or s ^ 1 not in seeds for s in seeds)
    ):
        raise ValueError("Expected complete displaced camera pairs from the registered controller")
    probes = {}
    for seed, case in zip(seeds, meta["case_ids"], strict=True):
        if case != f"pendulum-dock-{seed:04d}":
            raise ValueError("Unexpected case name")
        row = json.loads((folder / case / "episode.json").read_bytes())
        png = folder / case / "observation-3-1.png"
        if (
            row["seed"] != seed
            or row["level"] != meta["level"]
            or row["renderer"] != meta["renderer"]
            or row["sensor_profile"] != CONTACT_PROFILE
            or row["model"] != POLICY
            or row["integration_ms"] != 0.5
            or hashlib.sha256(png.read_bytes()).hexdigest() != row["calls"][3]["image_sha256"][1]
        ):
            raise ValueError(f"Probe or protocol mismatch for {case}")
        with Image.open(png) as im:
            frame = np.array(im.convert("RGB"))
        pads = [round(v, 1) for v in row["pad_history"][2]["normal_n"]]
        probes[seed] = row, frame, pads
    return probes


def reconstruct(actor, prompt, frame, pads):
    commands = [actor.act({"prompt": prompt}) for _ in range(3)]
    obs = {"rgb_side": frame, "pad_history": [{"normal_n": pads}]}
    commands.append(actor.act(obs))
    commands.extend(actor.act({}) for _ in range(2))
    if actor.act({}) != "stop":
        raise ValueError("Controller used an unexpected horizon")
    return commands


def audit(folder):
    probes = load_probes(folder)
    results = []
    for seed, (row, frame, pads) in probes.items():
        other, other_frame, other_pads = probes[seed ^ 1]
        original = [item["action"] for item in row["trajectory"]]
        if row["prompt"] != other["prompt"] or original[:3] != [
            item["action"] for item in other["trajectory"][:3]
        ]:
            raise ValueError("Unmatched probe motions or goals")
        result = {
            "seed": seed,
            "side_sha256": row["calls"][3]["image_sha256"][1],
            "pads_n": pads,
        }
        cases = (
            ("registered", Registered(), frame, pads, 0.002),
            ("unregistered", Fixed(), frame, pads, 0.002),
            ("exchange_rgb", Registered(), other_frame, pads, 0.002),
            ("exchange_pads", Registered(), frame, other_pads, 0.002),
            ("finer_step", Registered(), frame, pads, 0.001),
        )
        for name, actor, rgb, normal, dt in cases:
            actions = reconstruct(actor, row["prompt"], rgb, normal)
            if actions[:3] != original[:3] or (
                name in ("registered", "finer_step") and actions != original
            ):
                raise ValueError(f"Failed to reproduce the recorded commands for {seed}")
            replay = run(
                "pendulum-dock",
                seed,
                row["level"],
                model=POLICY,
                interface="servo",
                actions=actions,
                camera_only=True,
                dt=dt,
            )
            if name == "registered":
                for key in ("scene", "final", "success", "journey", "pad_history"):
                    if replay[key] != row[key]:
                        raise ValueError(f"Nominal replay mismatch for {seed} in {key}")
            result[name] = {
                "changed_motion": actions != original,
                "estimated_depth_mm": round(actor.estimate_mm, 4),
                "success": replay["success"],
                "hold_ms": replay["journey"]["longest_hold_ms"],
                **replay["final"]["measurements"],
            }
        results.append(result)
    return {
        "scope": (
            "Exchange one observed signal between twins after the third stroke. "
            "All conditions use the original mechanism. The 0.25 ms replay holds "
            "the recorded commands fixed. Other conditions integrate at 0.5 ms."
        ),
        "trials": results,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    opts = cli.parse_args()
    report = audit(opts.folder)
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    with opts.out.open("x") as f:
        print(json.dumps(report, indent=2, allow_nan=False), file=f)
