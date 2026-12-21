"""Compare the two Escapement cameras using identical recorded motor histories.

    python -m tools.check_inspection RUN --seed 0 --out audit.json --frames frames/

This measures image registration offline. It does not evaluate a policy.
"""

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from marble_maze.servo import ServoTrial
from PIL import Image

from examples.turnstile_marble import vane_angle, violet
from reasoning_bench.report import read_run


def measure(t, rgb):
    """Report the projected slot width and apparent gate orientation."""
    cam = t.data.camera("top")
    east = t.model.geom("vane").size[1] > t.model.geom("vane").size[0]
    fovy = t.model.camera("top").fovy[0]
    focal = len(rgb) / (2 * np.tan(np.deg2rad(fovy) / 2))

    def project(x, y):
        point = np.array([y, x, 0] if east else [x, y, 0]) / 1000
        world = t.data.xpos[t.board] + t.data.xmat[t.board].reshape(3, 3) @ point
        local = (world - cam.xpos) @ cam.xmat.reshape(3, 3)
        return len(rgb) / 2 + np.array([-focal, focal]) * local[:2] / local[2]

    # Sample the cross section over the same physical extent for each lens.
    slots = []
    for x in (78, 102):
        width = np.linalg.norm(project(x, 63.7) - project(x, 66.3))
        u, v = project(x, 65).astype(int)
        h = int(np.ceil(1.6 * width))
        patch = (
            rgb[v - 1 : v + 2, u - h : u + h + 1].mean(axis=(0, 2))
            if east
            else rgb[v - h : v + h + 1, u - 1 : u + 2].mean(axis=(1, 2))
        )
        slots.append(
            {"width_px": round(float(width), 4), "rgb_range": round(float(np.ptp(patch)), 3)}
        )
    angle = vane_angle(rgb, east)
    return {
        "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        "size_px": len(rgb),
        "slots": slots,
        "purple_px": int(violet(rgb).sum()),
        "yaw_rad": round(float(t.data.joint("check").qpos[0]), 6),
        "apparent_rad": None if angle is None else round(float(angle), 6),
        "full_scale_channels": int((rgb == 255).sum()),
    }


def audit(run, seed, frames=None):
    meta, rows, cases = read_run(run)
    if (
        meta.get("maze") != "escapement"
        or meta.get("track") != "servo"
        or meta.get("occlusion") != "none"
    ):
        raise ValueError("Expected an uncovered Escapement servo run")
    pair = [(case, row) for case, row in zip(cases, rows, strict=True) if case.seed == seed]
    if len(pair) != 2:
        raise ValueError("Provide both variants for the requested seed")
    a, b = [row["actions"] for case, row in pair]
    end = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
    if not end:
        raise ValueError("The pair has no common motor commands")
    report = {
        "scope": "Offline paired RGB check before control divergence. No score.",
        "seed": seed,
        "common_steps": end,
        "mujoco": mj.__version__,
        "actions_sha256": hashlib.sha256(json.dumps(a[:end]).encode()).hexdigest(),
        "views": {},
    }
    if frames:
        frames.mkdir(exist_ok=True, parents=True)
    for camera in ("perspective", "inspection"):
        previous = {}
        view = report["views"][camera] = {}
        for index, (case, row) in enumerate(pair):
            with closing(ServoTrial(case.layout, arm=meta["arm"], camera=camera)) as t:
                if t.scene_hash != row["scene_sha256"]:
                    raise ValueError(f"Scene changed for {case.id}")
                for step in range(end + 1):
                    if step in (0, end - 1, end):
                        rgb = t.image()
                        entry = view.setdefault(str(step), {})
                        entry[case.id] = measure(t, rgb)
                        if frames:
                            Image.fromarray(rgb).save(frames / f"{camera}-{case.id}-{step}.png")
                        if index == 0:
                            previous[step] = rgb
                        else:
                            entry["different_pixels"] = int(
                                np.any(previous[step] != rgb, axis=2).sum()
                            )
                    if step < end:
                        t.step(a[step])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run, args.seed, args.frames)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
