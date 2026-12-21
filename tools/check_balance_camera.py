"""Audit policy RGB against replayed Balance poses, including the complete visual history."""

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path

import numpy as np
from balance.control import BalanceTrial
from PIL import Image

from examples.see_balance import lens_deg
from reasoning_bench.report import read_run


def readings(rgb):
    """Fit the red shaft and the line through exposed deck marks independently."""
    if rgb.shape != (640, 640, 3):
        raise ValueError("Expected a 640 by 640 RGB scale exposure")
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    row, col = np.indices(r.shape)
    x = (col + 0.5 - 320) * 0.68 / 640
    # The indicator rotates about (0, .142, .18), in front of the dial.
    z = ((320 - row - 0.5) * 0.68 / 640 - (0.6 * 0.892 - 0.8 * 0.56)) / 0.8
    p = z + 1j * x
    mask = (
        (abs(x) < 0.053) & (z > 0.018) & (abs(p) < 0.106) & (r > 145) & (r - np.maximum(g, b) > 80)
    )
    if mask.sum() < 100:
        raise ValueError("Red shaft is not sufficiently visible")
    needle = np.degrees(0.5 * np.angle(np.sum(p[mask] ** 2)))
    teal = (np.minimum(g, b) - r > 35) & (g > 95) & (b > 95)
    y, x = np.nonzero(teal[170:353])
    order = np.argsort(x)
    groups = np.split(order, np.where(np.diff(x[order]) > 3)[0] + 1)
    dots = np.array([(np.mean(x[i]), np.mean(y[i])) for i in groups if len(i) >= 12])
    if len(dots) < 4:
        raise ValueError("Fewer than four visible deck marks")
    slope, _ = np.polyfit(dots[:, 0], dots[:, 1], 1)
    beam = np.degrees(np.arctan(slope / 0.8))
    return {
        "needle_deg": float(needle),
        "shaft_pixels": int(mask.sum()),
        "beam_deg": float(beam),
        "marks": len(dots),
    }


def audit(folder):
    manifest, episodes, cases = read_run(folder)
    if manifest["task"] != "balance" or not manifest["camera_only"]:
        raise ValueError("Use a camera-only Balance agent run with always-on saved images")
    calls = {}
    for line in (folder / "decisions.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event["status"] == "end":
            continue
        if event["status"] != "motion":
            raise ValueError("This audit expects one probe or placement per decision")
        calls.setdefault(event["episode"], []).append(event)
    frames = []
    count = 0
    for case, episode in zip(cases, episodes, strict=True):
        history = []
        with closing(BalanceTrial(case.layout, arm=manifest["arm"])) as trial:
            for i, (action, call) in enumerate(
                zip(episode["actions"], calls[case.id], strict=True)
            ):
                measurement = call["request"]["measurements"]
                if "needle_deg" in measurement or call["step"] != i:
                    raise ValueError("Wrong sensor or observation index")
                if manifest.get("camera") == "scale":
                    packets = [
                        measurement,
                        call["after"],
                        *[p["result"] for p in call["request"]["previous"]],
                    ]
                    if any({"robot", "needle_deg", "proprio"}.intersection(p) for p in packets):
                        raise ValueError("Unexpected arm or needle telemetry")
                hashes = call["image_sha256"]
                if len(hashes) != i + 1 or hashes[:-1] != history:
                    raise ValueError("Invalid probe image history")
                digest = hashes[-1]
                if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                    raise ValueError("Expected a SHA-256 digest")
                photo = folder / "frames" / (digest + ".png")
                if hashlib.sha256(photo.read_bytes()).hexdigest() != digest:
                    raise ValueError("Camera frame hash mismatch")
                with Image.open(photo) as im:
                    rgb = np.asarray(im.convert("RGB"))
                history = hashes
                count += len(hashes)
                if manifest.get("renderer") == "cycles-lens":
                    observation = {"needle_deg": lens_deg(rgb)}
                else:
                    observation = readings(rgb)
                frames.append(
                    dict(
                        episode=case.id, step=i, sha256=digest, angle_deg=trial.angle, **observation
                    )
                )
                trial.step(action)
    return {
        "scope": "Saved policy exposures compared with physical poses at decision time.",
        "image_references": count,
        "decoded_frames": len(frames),
        "reset_hashes": len({f["sha256"] for f in frames if not f["step"]}),
        "worst_needle_error_deg": max(abs(f["angle_deg"] - f["needle_deg"]) for f in frames),
        "worst_beam_error_deg": max(
            (abs(f["angle_deg"] - f["beam_deg"]) for f in frames if "beam_deg" in f), default=None
        ),
        "frames": frames,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2, allow_nan=False))
