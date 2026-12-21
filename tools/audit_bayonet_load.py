"""Reproduce the two sensor inputs of the Bayonet load controller and swap only touch."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from lab.experiment import _public_state, run
from PIL import Image

from examples.bayonet import Load, RimLoad


def decode(case):
    log = json.loads((case / "episode.json").read_bytes())
    frame = case / "observation-0-0.png"
    if hashlib.sha256(frame.read_bytes()).hexdigest() != log["calls"][0]["image_sha256"][0]:
        raise ValueError(f"Reset image mismatch in {case}")
    if (
        log.get("sensor_profile") != "bayonet-load-v1"
        or not log["camera_only"]
        or log["level"] != 3
    ):
        raise ValueError("Expected a calibrated level 3 Bayonet load episode")
    with Image.open(frame) as image:
        rgb = np.asarray(image.convert("RGB"))
    return log, rgb


def history(log):
    return [
        {"downward_n": [round(f, 1) for f in pair["downward_n"]]} for pair in log["pad_history"][:4]
    ]


def before_press(log):
    return {
        "prompt": log["prompt"],
        "start": _public_state(log["initial"], True),
        "robot": [_public_state(s["after"], True) for s in log["trajectory"][:3]],
        "pads": log["pad_history"][:3],
        "cameras": [c["image_sha256"] for c in log["calls"][:4]],
    }


def controls(log, rgb, source):
    actor = {"custom/bayonet.py:Load": Load, "custom/bayonet.py:RimLoad": RimLoad}[log["model"]]()
    command = [actor.act({"rgb": rgb}) for _ in range(4)]
    reading = history(log)
    reading[3] = history(source)[3]
    command.extend(actor.act({"pad_history": reading}) for _ in range(4))
    return command


def audit(folder):
    manifest = json.loads((folder / "run.json").read_bytes())
    cases = {
        s: decode(folder / c) for s, c in zip(manifest["seeds"], manifest["case_ids"], strict=True)
    }
    if not cases or any(s ^ 1 not in cases for s in cases):
        raise ValueError("Expected complete paired trials")
    rows = []
    for seed, (log, rgb) in cases.items():
        other, _ = cases[seed ^ 1]
        if before_press(log) != before_press(other):
            raise ValueError(f"Distinguishable before compression on {seed}")
        same = controls(log, rgb, log)
        if same != [a["action"] for a in log["trajectory"]]:
            raise ValueError(f"Different command reconstruction for {seed}")
        for source in (log, other):
            commands = controls(log, rgb, source)
            for dt in (0.002, 0.001):
                result = run(
                    "bayonet",
                    seed,
                    3,
                    interface="servo",
                    actions=commands,
                    dt=dt,
                    joint_profile=log.get("joint_profile"),
                )
                if result["physics"]["external"] or result["physics"]["warnings"]:
                    raise ValueError(f"Invalid physics for {seed}")
                if dt == 0.002 and source is log and result["lock"] != log["lock"]:
                    raise ValueError("Changed nominal seating trace")
                gauge = result["lock"]["load"]
                rows.append(
                    {
                        "seed": seed,
                        "touch_seed": source["seed"],
                        "probe_n": round(-sum(history(source)[3]["downward_n"]), 2),
                        "replayed_probe_n": round(-sum(history(result)[3]["downward_n"]), 2),
                        "step_ms": result["integration_ms"],
                        "outcome": result["reason"],
                        "seat": gauge["first_seat"],
                        "support_n": round(sum(gauge["vertical_n"]), 5),
                        "edge_n": gauge["other_normal_n"],
                        "peak_n": gauge["peak_vertical_n"],
                        "held_ms": result["lock"]["longest_hold_ms"],
                    }
                )
                print(seed, source["seed"], result["integration_ms"], result["reason"], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit(args.folder), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
