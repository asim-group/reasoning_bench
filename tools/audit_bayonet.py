"""Reconstruct joint commands from archived reset exposures, then exchange the images."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from lab.experiment import run
from PIL import Image

from examples.bayonet import Policy, bearing


def decode(folder):
    log = json.loads((folder / "episode.json").read_bytes())
    frame = folder / "observation-0-0.png"
    if hashlib.sha256(frame.read_bytes()).hexdigest() != log["calls"][0]["image_sha256"][0]:
        raise ValueError(f"Reset image mismatch in {folder}")
    with Image.open(frame) as image:
        rgb = np.asarray(image.convert("RGB"))
    policy = Policy()
    commands = [policy.act({"rgb": rgb}) for _ in range(8)]
    if commands != [step["action"] for step in log["trajectory"]]:
        raise ValueError(f"Visual commands differ in {folder}")
    return round(bearing(rgb), 5), commands


def audit(root):
    manifest = json.loads((root / "run.json").read_bytes())
    if manifest["task"] != "bayonet" or manifest["level"] != 3 or not manifest["camera_only"]:
        raise ValueError("Expected a level 3 camera-only Bayonet run")
    plans = {
        seed: decode(root / case)
        for seed, case in zip(manifest["seeds"], manifest["case_ids"], strict=True)
    }
    if not plans or any(seed ^ 1 not in plans for seed in plans):
        raise ValueError("Require complete pairs")
    rows = []
    for seed in plans:
        for source in (seed, seed ^ 1):
            angle, commands = plans[source]
            for dt in (0.002, 0.001):
                result = run(
                    "bayonet",
                    seed,
                    3,
                    interface="servo",
                    actions=commands,
                    dt=dt,
                    joint_profile=manifest.get("joint_profile"),
                )
                physics = result["physics"]
                if physics["external"] or physics["warnings"]:
                    raise ValueError(f"Invalid physics for {seed}")
                rows.append(
                    {
                        "seed": seed,
                        "image_seed": source,
                        "estimated_deg": angle,
                        "step_ms": result["integration_ms"],
                        "reason": result["reason"],
                        "final": result["final"]["measurements"],
                        "peak_hand_n": physics["peak_hand_force_n"],
                        "lock": result["lock"],
                    }
                )
                print(seed, source, result["integration_ms"], result["reason"], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit(args.folder), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
