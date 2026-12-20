"""Measure perspective visibility on the SO-101 fixture using isolated exposures."""

import argparse
import json
from contextlib import closing
from copy import copy
from pathlib import Path

import mujoco as mj
import numpy as np
from marble_maze.layout import pair, xy
from marble_maze.servo import ServoTrial
from PIL import Image

from examples.servo_marble import pickup
from reasoning_bench.robots import select_robot


def capture(t, position=None):
    """Render a distinct data copy for each synthetic ball location."""
    original = t.data
    try:
        if position is not None:
            t.data = copy(original)
            pose = original.xmat[t.board].reshape(3, 3)
            t.data.qpos[7:10] = original.xpos[t.board] + pose @ [*position, 0.006]
            mj.mj_forward(t.model, t.data)
        image = t.image()
        renderer = t.cameras.top_scene(t.data)
        renderer.enable_segmentation_rendering()
        try:
            labels = renderer.render()[..., 0].copy()
        finally:
            renderer.disable_segmentation_rendering()
        return image, labels
    finally:
        t.data = original


def difference(a, b):
    delta = np.abs(a.astype(np.int16) - b)
    return {"pixels": int(np.count_nonzero(delta.max(axis=-1))), "max_channel": int(delta.max())}


def probe(arm, maze, seed):
    reference = {}
    rows = []
    for variant, layout in zip("AB", pair(seed, maze=maze), strict=True):
        with closing(ServoTrial(layout, arm=arm, camera="perspective", occlusion="hard")) as t:
            entry = max(
                (
                    b
                    for a, b in layout.edges
                    if sum(a) == 4 and b[1] == a[1] + 1 and b != layout.pit
                ),
                key=lambda p: p[1],
            )
            x, y = xy(entry)
            for pose in ("reset", "lift"):
                if pose == "lift":
                    lift(t)
                frame, labels = capture(t)
                row = {
                    "maze": maze,
                    "seed": seed,
                    "variant": variant,
                    "pose": pose,
                    "goal_pixels": int((labels == t.model.geom("goal").id).sum()),
                }
                if variant == "A":
                    reference[pose] = frame
                    row["entry"] = entry
                    middle, _ = capture(t, (x, y))
                    row["ball"] = {}
                    for mm in (3, 6, 9, 18):
                        image, mask = capture(t, (x, y - 0.018 + mm / 1000))
                        row["ball"][str(mm)] = {
                            "visible": int((mask == t.model.geom("marble").id).sum()),
                            **difference(image, middle),
                        }
                else:
                    row["twin"] = difference(frame, reference[pose])
                rows.append(row)
    return rows


def lift(trial):
    for k in range(29):
        trial.step([1, 1, *(pickup(k) - trial.data.ctrl)])
    if not trial.lifted or trial.done:
        raise ValueError("Camera probe could not lift the tray")


def audit(out):
    _, arm = select_robot("so101", task="marble-maze")
    out.mkdir(parents=True, exist_ok=False)
    for camera in (None, "perspective"):
        with closing(
            ServoTrial(pair(0, maze="runoff")[0], arm=arm, camera=camera, lighting="panel")
        ) as t:
            for pose in ("reset", "lift"):
                if pose == "lift":
                    lift(t)
                t.capture()
                Image.fromarray(t.exposures[-1][1]).save(out / f"{camera or 'overhead'}-{pose}.png")
    rows = []
    for maze, seed in (("classic", 0), ("classic", 5279), ("precision", 0), ("precision", 1532)):
        rows.extend(probe(arm, maze, seed))
    study = {
        "scope": "Fixed hard-cover perspective exposures under direct lighting. A records ball position in mm beyond the entry and RGB differences from the centre of that cell. B compares reset or lifted RGB with A. Excludes later tilts.",
        "rows": rows,
    }
    (out / "visibility.json").write_text(json.dumps(study, indent=2) + "\n")
    for row in rows:
        if (
            not row["goal_pixels"]
            or row.get("twin", {}).get("max_channel", 0) > 1
            or any(x["visible"] or x["max_channel"] > 1 for x in row.get("ball", {}).values())
        ):
            raise ValueError(f"Unexpected exposure in {row}")
    print(f"Verified {len(rows)} perspective poses")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    audit(cli.parse_args().out)
