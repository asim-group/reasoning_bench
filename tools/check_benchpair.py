"""Audit two archived Spring Latch poses and both physical camera apertures.

    python -m tools.check_benchpair --out runs/benchpair.json

Add --rerender NEW_DIRECTORY to repeat the eight exposures with local CPU Cycles.
The comparison always preserves the original archived RGB and reports any deltas.
"""

import argparse
import io
import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from lab import keeper, keeper_benchpair, keeper_camera, keeper_stereo
from lab.core import Trial
from PIL import Image

from tools.check_keeper_stereo import digest, fixture_groups, sightlines

ARCHIVE = Path("docs/research/trials/keeper-camera/benchpair")
VIEWS = keeper_stereo.VIEWS


def pupils(shot):
    """Sample each entrance pupil at its centre and eight points on the rim."""
    yield shot["cameras"]
    for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        cameras = {}
        for view, spec in shot["cameras"].items():
            lens = shot["lenses"][view]
            focal_mm = lens["sensor_mm"] / (2 * np.tan(np.deg2rad(spec["fovy"]) / 2))
            radius_m = focal_mm / (2000 * lens["fstop"])
            axis = np.reshape(spec["mat"], (3, 3)) @ [np.cos(angle), np.sin(angle), 0]
            cameras[view] = {"pos": np.array(spec["pos"]) + radius_m * axis}
        yield cameras


def coverage():
    groups = {}
    for family, seeds in fixture_groups():
        inputs = set()
        counts = {v: 0 for v in VIEWS}
        margins = {v: float("inf") for v in VIEWS}
        for seed in seeds:
            with closing(Trial(keeper.build(seed, 1))) as t:
                shot = keeper_benchpair.snapshot(t)
                inputs.add(digest(shot))
                for rays in pupils(shot):
                    for view, row in sightlines(t, rays).items():
                        counts[view] += row["rays"]
                        margins[view] = min(margins[view], row["min_interval_mm"])
        if len(inputs) != 1:
            raise ValueError(f"Different visible reset geometry in {family}")
        groups[family] = {
            "seeds": len(seeds),
            "reset_sha256": inputs.pop(),
            "rays": counts,
            "min_fixture_to_lip_mm": margins,
        }
    return groups


def measurements(rgb, cameras, approach):
    """Triangulate the front amber face centroid on the centre plane X = 0."""
    rows = []
    for view in VIEWS:
        cam = cameras[view]
        r, g, b = rgb[view][:, 301:339].mean(axis=1).T
        amber = np.flatnonzero((r - b > 130) & (r - g > 60) & (g > b * 1.35))
        if len(amber) < 3:
            raise ValueError(f"No usable amber face in {view}")
        focal = 320 / np.tan(np.deg2rad(cam["fovy"]) / 2)
        _, up, back = np.reshape(cam["mat"], (3, 3)).T
        normal = up - (amber.mean() + 0.5 - 320) / focal * back
        rows.append([*normal[1:], 1000 * (normal @ cam["pos"])])
    equations = np.array(rows)
    y, z = np.linalg.solve(equations[:, :2], equations[:, 2])
    # At rest the centre of the vertical face is at Y = -14 mm, Z = 75 mm.
    values = {"travel_mm": y + 14, "depression_mm": 75 - z}
    if approach:
        front = rgb["side"].mean(axis=-1)
        gap = front[286:307, 278:362]
        values.update(
            gap_std=gap.std(),
            gap_range=np.ptp(gap),
            pad_contrast=front[282:302, 295:345].mean() - front[250:270, 295:345].mean(),
            jaw_contrast=front[143:165, 249:265].mean() - front[143:165, 220:236].mean(),
        )
    return {name: round(float(value), 2) for name, value in values.items()}


def capture(t, meta, frames, step, rerender):
    shot = keeper_benchpair.snapshot(t)
    old = keeper_stereo.snapshot(t)
    if any(shot[k] != v for k, v in old.items()):
        raise ValueError("The camera poses or exported mechanism differ")
    record = {
        "travel_mm": round(1000 * float(t.data.joint("track_A").qpos[0]), 4),
        "depression_mm": round(-1000 * float(t.data.joint("spring_A").qpos[0]), 4),
    }
    for mode, camera in (("stereo", keeper_stereo), ("benchpair", keeper_benchpair)):
        rgb = {}
        delta = {}
        fresh = camera.render(t, VIEWS) if rerender else None
        for i, view in enumerate(VIEWS):
            name = f"{mode}-160-{step}-{view}.png"
            with Image.open(frames / name) as image:
                if image.mode != "RGB" or image.size != (640, 640) or image.info:
                    raise ValueError(f"Invalid image {name}")
                rgb[view] = np.asarray(image)
            if sha256(rgb[view].tobytes()).hexdigest() != meta["rgb_sha256"][name]:
                raise ValueError(f"Changed archive pixels in {name}")
            if fresh:
                (rerender / name).write_bytes(fresh[i])
                with Image.open(io.BytesIO(fresh[i])) as image:
                    diff = np.abs(np.asarray(image, dtype=np.int16) - rgb[view])
                delta[view] = {"channels": int(np.count_nonzero(diff)), "max": int(diff.max())}
        record[mode] = measurements(rgb, shot["cameras"], step == 1)
        if delta:
            record[mode]["rerender_delta"] = delta
    return record


def audit(frames, rerender=None):
    meta = json.loads((frames / "replay.json").read_text())
    if meta["seed"] != 160 or len(meta["actions"]) != 2 or meta["task"] != "spring-latch":
        raise ValueError("Expected the two archived latch commands for seed 160")
    if rerender:
        rerender.mkdir(parents=True, exist_ok=False)
    with closing(Trial(keeper.build(160, meta["level"]), dt=meta["integration_ms"] / 1000)) as t:
        if t.scene_hash != meta["scene"]:
            raise ValueError("Archived scene changed")
        t.pads = t.pad_monitor = keeper.PadMonitor(t, meta["pad_monitor"])
        shot = keeper_benchpair.snapshot(t)
        poses = []
        for step, action in enumerate(meta["actions"], 1):
            t.act(action)
            if t.error:
                raise ValueError(t.error)
            poses.append(capture(t, meta, frames, step, rerender))
    return {
        "scope": "Two fixed poses, RGB means in 8-bit levels. No policy score.",
        "mujoco": mj.__version__,
        "scene": meta["scene"],
        "samples": keeper_camera.SAMPLES,
        "calibration": {k: shot[k] for k in ("sweep", "cameras", "lenses")},
        "poses": poses,
        "rays": "125 samples per lip from nine points on each lens. Fixed fixture first.",
        "coverage": coverage(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, default=ARCHIVE)
    parser.add_argument("--rerender", type=Path, help="New directory for independent Cycles frames")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.frames, args.rerender)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
