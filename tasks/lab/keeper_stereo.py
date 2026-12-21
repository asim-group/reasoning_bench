"""Simultaneous workshop and front-elevation photographs of covered Spring Latch."""

import io
import json
import shutil
import subprocess
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from . import keeper_camera

SIDE_EYE = (0.0, -1.100, 0.190)
SIDE_TARGET = (0.0, 0.0, 0.085)
SIDE_FOVY = 11.0
VIEWS = ("top", "side")


def snapshot(trial):
    """Freeze surface geometry once. Both cameras share the original visibility rules."""
    scene = keeper_camera.snapshot(trial)
    # A long working distance keeps the internal lips behind the front panels.
    # The images share world +X to the right, with +Z nearly up in the elevation.
    back = np.subtract(SIDE_EYE, SIDE_TARGET)
    back /= np.linalg.norm(back)
    right = (1.0, 0.0, 0.0)
    axes = np.column_stack((right, np.cross(back, right), back))
    scene["cameras"]["side"] = {
        "pos": list(SIDE_EYE),
        "mat": axes.ravel().tolist(),
        "fovy": SIDE_FOVY,
    }
    return scene


def render(trial, views):
    """Emit the two 640-pixel RGB views in order without rendering metadata."""
    if tuple(views) != VIEWS:
        raise ValueError("Stereo requires the top and side views, in that order")
    scene = snapshot(trial)
    blender = shutil.which("blender")
    root = Path(__file__).resolve().parents[1]
    studio = (
        root.parent / "tools/render_studio.py"
        if root.name == "tasks"
        else Path(sysconfig.get_path("data")) / "share/reasoning-bench/render_studio.py"
    )
    worker = Path(__file__).with_name("keeper_stereo_worker.py")
    if not blender or not studio.is_file() or not worker.is_file():
        raise ValueError("Stereo needs Blender on PATH and the packaged studio renderer")
    width = keeper_camera.WIDTH
    with TemporaryDirectory(prefix="lab-stereo-") as tmp:
        folder = Path(tmp)
        (folder / "scene.json").write_text(json.dumps(scene, allow_nan=False))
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
                    str(width),
                    str(keeper_camera.SAMPLES),
                ],
                cwd=folder,
                capture_output=True,
                timeout=240,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("Stereo camera timed out") from None
        images = []
        for name in VIEWS:
            source = folder / f"{name}.png"
            if result.returncode or not source.is_file():
                raise RuntimeError("Stereo camera failed to render")
            with Image.open(source) as im:
                if im.size != (width, width):
                    raise ValueError("Unexpected stereo camera dimensions")
                data = io.BytesIO()
                Image.frombytes("RGB", im.size, im.convert("RGB").tobytes()).save(
                    data, format="PNG"
                )
                images.append(data.getvalue())
        return images
