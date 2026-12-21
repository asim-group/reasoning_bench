"""One fixed oblique Cycles camera for covered Spring Latch episodes."""

import io
import json
import shutil
import subprocess
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from . import cameras

EYE = (0.0, -0.290, 0.490)
TARGET = (0.0, 0.0, 0.065)
FOVY = 27.5
WIDTH = 640
SAMPLES = 12


def snapshot(t):
    """Export the existing visible bodies only, with the independent lens calibration."""
    if t.design.concealed_bodies != ("internal_keepers",):
        raise ValueError("Workshop requires covered Spring Latch")
    scene = cameras.snapshot(t)
    if any(item["body"] == "internal_keepers" for item in scene["objects"]):
        raise ValueError("Internal keepers must be excluded before light transport")
    back = np.subtract(EYE, TARGET)
    back /= np.linalg.norm(back)
    right = (1.0, 0.0, 0.0)
    mat = np.column_stack((right, np.cross(back, right), back))
    scene["cameras"] = {"top": {"pos": list(EYE), "mat": mat.ravel().tolist(), "fovy": FOVY}}
    return scene


def render(t, views):
    """Return one metadata-free RGB PNG on the fixture's existing top channel."""
    if list(views) != ["top"]:
        raise ValueError("Workshop exposes one top camera")
    scene = snapshot(t)
    blender = shutil.which("blender")
    root = Path(__file__).resolve().parents[1]
    studio = (
        root.parent / "tools/render_studio.py"
        if root.name == "tasks"
        else Path(sysconfig.get_path("data")) / "share/reasoning-bench/render_studio.py"
    )
    worker = Path(__file__).with_name("keeper_worker.py")
    if not blender or not studio.is_file() or not worker.is_file():
        raise ValueError("Workshop needs Blender on PATH and the packaged studio renderer")
    with TemporaryDirectory(prefix="lab-workshop-") as tmp:
        folder = Path(tmp)
        (folder / "scene.json").write_text(json.dumps(scene, allow_nan=False))
        target = folder / "frame.png"
        try:
            result = subprocess.run(
                [
                    blender,
                    "-b",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "-t",
                    "5",
                    "-P",
                    str(worker),
                    "--",
                    str(studio),
                    str(WIDTH),
                    str(SAMPLES),
                ],
                cwd=folder,
                capture_output=True,
                timeout=120,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("Workshop camera timed out") from None
        if result.returncode or not target.is_file():
            raise RuntimeError("Workshop camera failed to render")
        with Image.open(target) as im:
            if im.size != (WIDTH, WIDTH):
                raise ValueError("Unexpected workshop camera dimensions")
            clean = io.BytesIO()
            Image.frombytes("RGB", im.size, im.convert("RGB").tobytes()).save(clean, format="PNG")
            return [clean.getvalue()]
