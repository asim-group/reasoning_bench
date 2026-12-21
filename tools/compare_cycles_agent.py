"""Audit archived Cycles or Four Marbles frames and quantify re-render mismatches.

This is a diagnostic separate from check_marble_agent's strict replay.
Only the archived, digest-checked policy frames reconstruct the original
requests. Each distinct transmitted exposure also gets a fresh render.
"""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from four_marbles.servo import FourServoTrial
from marble_maze.cycles import CyclesCamera, exposure_cache
from PIL import Image

from reasoning_bench.protocol import FOUR_SERVO
from reasoning_bench.report import read_run
from tools.check_marble_agent import audit, events


def compare(folder):
    folder = Path(folder)
    meta, episodes, _ = read_run(folder)
    if meta.get("renderer") == "cycles":
        source = CyclesCamera
    elif meta.get("protocol") == FOUR_SERVO:
        source = FourServoTrial
    else:
        raise ValueError("Expected a Marble Maze Cycles or Four Marbles servo trial")
    records = {e["id"]: e["scene_sha256"] for e in episodes}
    targets = {}
    for event in events(folder):
        if event["status"] == "end":
            continue
        times = event["request"].get("image_times_ms", [])
        for ms, key in zip(times, event["image_sha256"], strict=True):
            where = records[event["episode"]], ms
            if targets.setdefault(where, key) != key:
                raise ValueError("Inconsistent archived exposure")
    if not targets:
        raise ValueError("No transmitted exposures")
    render = source.image
    results = []
    remaining = set(targets)

    def image(camera):
        t = camera.trial if source is CyclesCamera else camera
        where = t.scene_hash, round(t.data.time * 1000)
        with exposure_cache(enabled=False):
            actual = render(camera)
        if where not in targets:
            return actual
        key = targets[where]
        path = folder / "frames" / f"{key}.png"
        if (
            len(key) != 64
            or any(c not in "0123456789abcdef" for c in key)
            or hashlib.sha256(path.read_bytes()).hexdigest() != key
        ):
            raise ValueError("Invalid archived PNG")
        with Image.open(path) as im:
            archived = np.array(im.convert("RGB"))
        if archived.shape != actual.shape:
            raise ValueError("Camera resolution changed")
        delta = np.abs(archived.astype(np.int16) - actual)
        results.append(
            {
                "scene_sha256": where[0],
                "time_ms": where[1],
                "archived_png_sha256": key,
                "rendered_rgb_sha256": hashlib.sha256(actual.tobytes()).hexdigest(),
                "pixels_changed": int((delta.max(axis=2) > 0).sum()),
                "max_channel_error": int(delta.max()),
                "mean_channel_error": float(delta.mean()),
            }
        )
        remaining.discard(where)
        return archived

    with patch.object(source, "image", image):
        original = audit(folder)
    if remaining:
        raise ValueError("Missing exposure during replay")
    del original["scope"]
    return {
        "scope": "Archived PNGs reconstruct requests. Fresh renders are compared separately against every transmitted exposure. This diagnostic does not waive strict replay.",
        "archive": original,
        "fresh_pixels_exact": all(r["pixels_changed"] == 0 for r in results),
        "comparisons": results,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = compare(args.folder)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
