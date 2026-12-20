"""Render three measured lab states as a supplemental Cycles inspection sheet.

Run from the checkout with Blender on PATH, for example

    python tools/lab_studio_review.py docs/baselines/lab/development/five-beams-joints \
        --out runs/five-beams-studio.png
"""

import argparse
import json
import subprocess
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from export_studio import geometry
from lab.experiment import run
from PIL import Image, ImageDraw


def collect(row):
    """Sample every physics step so a brief impact can occur between video frames."""
    history = deque()
    samples = {}
    objects = []

    def observe(t):
        # The same fine-grained observation hook as lab.audit.sheet. Read contact
        # forces and their matching pre-integration poses without applying forces.
        original = t._step
        objects.extend(geometry(t.model))
        t.on_frame = None

        def step():
            original()
            d = t.data
            now = d.time - t.dt
            history.append((now, t.force, d.geom_xpos.copy(), d.geom_xmat.copy()))
            while now - history[0][0] > 0.25:
                history.popleft()
            if t.force > 0.1:
                if "contact" not in samples or now - samples["contact"][0] > 0.08:
                    samples["approach"] = next((s for s in history if s[1] <= 0.1), history[0])
                samples["contact"] = history[-1]

        t._step = step

    measured = run(
        row["task"],
        row["seed"],
        row["level"],
        model=row["model"],
        dt=row["step_ms"] / 1000,
        interface=row["interface"],
        replay_integration_ms=row.get("integration_ms", row["step_ms"]),
        replay_completion=row.get("completion", "release"),
        blueprint=row.get("blueprint"),
        actions=[x["action"] for x in row["trajectory"]],
        on_frame=observe,
        rgb=False,
    )
    fields = ["scene", "initial", "trajectory", "final", "physics", "success"]
    if "support_loads" in row:
        fields.append("support_loads")
    for field in fields:
        if measured[field] != row[field]:
            raise ValueError(f"Recorded episode differs from replay ({field})")
    if "contact" not in samples or history[-1][0] <= samples["contact"][0]:
        raise ValueError("This episode lacks a completed hand contact")
    selected = [samples["approach"], samples["contact"], history[-1]]
    frames = []
    for _, _, positions, rotations in selected:
        frame = np.empty((len(objects), 7))
        frame[:, :3] = positions
        for quat, mat in zip(frame[:, 3:], rotations, strict=True):
            mj.mju_mat2Quat(quat, mat)
        frames.append(frame.tolist())
    return {"task": "lab", "fps": 25, "objects": objects, "frames": frames}, [
        (time, force) for time, force, *_ in selected
    ]


def render(folder, out, *, width=448, samples=12, blender="blender"):
    if out.exists():
        raise FileExistsError(out)
    if width < 320 or samples < 1:
        raise ValueError("Use a width of at least 320 and a positive sample count")
    source = folder if folder.is_file() else folder / "episode.json"
    row = json.loads(source.read_text())
    replay, moments = collect(row)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        states = path / "states.json"
        states.write_text(json.dumps(replay, allow_nan=False))
        script = Path(__file__).with_name("render_studio.py").resolve()
        subprocess.run(
            [
                blender,
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "-P",
                script,
                "--",
                states,
                "--frame",
                "all",
                "--view",
                "detail",
                "--width",
                str(width),
                "--samples",
                str(samples),
                "--out",
                path,
            ],
            check=True,
        )
        height = width * 3 // 4
        sheet = Image.new("RGB", (width * 3, height + 60), (17, 28, 40))
        draw = ImageDraw.Draw(sheet)
        draw.text(
            (10, 7),
            f"Cycles replay    /    {row['task']}    /    {row['interface']}    /    offline shading",
            font_size=16,
        )
        for i, ((time, force), title) in enumerate(
            zip(moments, ("Approach", "Last load", "Later"), strict=True)
        ):
            with Image.open(path / f"{i:04d}.png") as image:
                sheet.paste(image, (width * i, 30))
            draw.text(
                (width * i + 10, height + 37),
                f"{title}     {time:.4f} s     Hand {force:.2f} N",
                font_size=15,
            )
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as file:
            sheet.save(file, format="PNG")
    print(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--width", type=int, default=448)
    cli.add_argument("--samples", type=int, default=12)
    cli.add_argument("--blender", default="blender")
    render(**vars(cli.parse_args()))
