"""Re-expose archived Escapement agent frames at the same motor commands.

    python -m tools.compare_skylight RUN --steps 268 275 --out paired.json --frames views/

By default all logged decision images, including history, are compared. No
policy is queried. A changed local OpenGL raster is reported against the archive.
"""

import argparse
import base64
import json
from contextlib import closing
from hashlib import sha256
from itertools import chain
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from examples.perspective_marble import Tracker
from examples.runoff_marble import separate
from reasoning_bench.policies import _wire_obs
from reasoning_bench.protocol import MARBLE, make_trial
from reasoning_bench.report import read_run
from tools.check_inspection import measure

CAMERAS = ("inspection", "skylight")


def state(t):
    spec = mj.mjtState.mjSTATE_INTEGRATION
    data = np.empty(mj.mj_stateSize(t.model, spec))
    mj.mj_getState(t.model, t.data, data, spec)
    return sha256(data.tobytes()).hexdigest()


def expose(t, saved, output, *, contrast=False):
    before = state(t)
    rgb = t.image()
    if state(t) != before:
        raise ValueError("Camera altered simulation state")
    result = measure(t, rgb)
    if contrast:
        result["contrast_268_gray_units"] = patch_contrast(rgb)
    estimate = Tracker().observe(separate(rgb)[0], None)
    if estimate is not None:
        d = t.data
        local = d.xmat[t.board].reshape(3, 3).T @ (d.body("ball").xpos - d.xpos[t.board])
        result["tracking_error_mm"] = round(1000 * float(np.linalg.norm(local[:2] - estimate)), 4)
    else:
        result["tracking_error_mm"] = None
    if saved is not None:
        raw = base64.b64decode(_wire_obs({"rgb": rgb})["rgb"])
        result["matches_request_png"] = sha256(raw).hexdigest() == saved.stem
        if saved.parent.is_dir():
            if not saved.is_file() or sha256(saved.read_bytes()).hexdigest() != saved.stem:
                raise ValueError("Changed archive PNG")
            with Image.open(saved) as im:
                delta = np.abs(rgb.astype(np.int16) - np.asarray(im))
            result["archive_changed_pixels"] = int(np.any(delta, axis=2).sum())
            result["archive_max_delta"] = int(delta.max())
    if output:
        Image.fromarray(rgb).save(output)
    return before, result


def patch_contrast(rgb):
    """Fixed lit-minus-shadow patch means for the calibrated seed 0 approach."""
    c = rgb.mean(axis=2)
    return {
        "ball": round(float(c[380:383, 678:688].mean() - c[371:374, 678:688].mean()), 2),
        "rail": round(float(c[492:499, 504:537].mean() - c[482:486, 504:537].mean()), 2),
        "ground": round(float(c[820:832, 412:551].mean() - c[757:769, 412:551].mean()), 2),
    }


def compare(run, steps=None, frames=None):
    meta, rows, cases = read_run(run)
    camera = meta.get("camera")
    if meta.get("maze") != "escapement" or camera not in CAMERAS or meta["track"] != "servo":
        raise ValueError("Expected inspection or skylight Escapement servo run")
    decisions = [json.loads(row) for row in (run / "decisions.jsonl").read_text().splitlines()]
    result = {
        "scope": "Offline matched camera comparison. No policy score.",
        "source": camera,
        "mujoco": mj.__version__,
        "episodes": {},
    }
    if frames:
        frames.mkdir(exist_ok=True, parents=True)
    requested = {50 * step for step in steps} if steps else None
    for case, row in zip(cases, rows, strict=True):
        expected = {}
        for call in decisions:
            if "step" in call and call["episode"] == case.id:
                for stamp, digest in zip(
                    call["request"]["image_times_ms"], call["image_sha256"], strict=True
                ):
                    expected[stamp] = digest
        selected = set(expected) if requested is None else requested.intersection(expected)
        if not selected:
            continue
        episode = result["episodes"][case.id] = {}
        for lens in CAMERAS:
            with closing(
                make_trial(
                    "servo",
                    case.layout,
                    task=MARBLE,
                    robot=meta["robot"],
                    arm=meta["arm"],
                    camera=lens,
                    camera_only=True,
                    wrist_sensors=meta.get("wrist_sensors", False),
                    union_deck=meta.get("union_deck", False),
                    support=meta.get("support"),
                    ball=row.get("ball"),
                )
            ) as t:
                if t.scene_hash != row["scene_sha256"]:
                    raise ValueError(f"Scene changed for {case.id}")
                for action in chain((None,), row["actions"]):
                    if action is not None:
                        t.step(action)
                    stamp = round(t.data.time * 1000)
                    if stamp not in selected:
                        continue
                    saved = run / "frames" / f"{expected[stamp]}.png" if camera == lens else None
                    path = frames / f"{case.id}-{t.steps}-{lens}.png" if frames else None
                    contrast = bool(
                        case.id in {"me-0000-A", "me-0000-B"}
                        and t.steps == 268
                        and meta.get("union_deck")
                        and meta.get("start_at_gate")
                    )
                    digest, metrics = expose(t, saved, path, contrast=contrast)
                    record = episode.setdefault(t.steps, {"state_sha256": digest})
                    if record["state_sha256"] != digest:
                        raise ValueError(f"Different dynamics for {case.id} at step {t.steps}")
                    record[lens] = metrics
                    if stamp == max(selected):
                        break
        if len(episode) != len(selected) or any(set(CAMERAS) - r.keys() for r in episode.values()):
            raise ValueError(f"Missing exposures for {case.id}")
    if not result["episodes"]:
        raise ValueError("No matching image timestamps")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--steps", type=int, nargs="+")
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.run, args.steps, args.frames)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
