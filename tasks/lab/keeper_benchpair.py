"""Matched workshop lenses with fixed focus and a curved paper background."""

import io
import json
import math
import shutil
import subprocess
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from . import keeper_camera, keeper_stereo

VIEWS = keeper_stereo.VIEWS


def snapshot(trial):
    """Keep the original visible geometry and calibration for both photographs."""
    scene = keeper_stereo.snapshot(trial)
    # A roll of matte paper on the table between the workpiece and Panda mount.
    # This fixed rendering prop is separate from all moving MuJoCo geometry.
    scene["sweep"] = {
        "width": 0.48,
        "height": 0.210,
        "rear_y": 0.341,
        "bend_radius": 0.045,
        "thickness": 0.0005,
    }
    # The focus stays at a fixed point in the working volume throughout the trial.
    scene["lenses"] = {
        view: {
            "sensor_mm": 24.0,
            "fstop": fstop,
            "focus_m": math.dist(scene["cameras"][view]["pos"], (0, 0.016, 0.077)),
        }
        for view, fstop in zip(VIEWS, (11, 16), strict=True)
    }
    return scene


def render(trial, views):
    """Emit the two 640-pixel RGB views in order without rendering metadata."""
    if tuple(views) != VIEWS:
        raise ValueError("Benchpair requires the top and side views, in that order")
    scene = snapshot(trial)
    blender = shutil.which("blender")
    root = Path(__file__).resolve().parents[1]
    studio = (
        root.parent / "tools/render_studio.py"
        if root.name == "tasks"
        else Path(sysconfig.get_path("data")) / "share/reasoning-bench/render_studio.py"
    )
    worker = Path(__file__).with_name("keeper_benchpair_worker.py")
    if not blender or not studio.is_file() or not worker.is_file():
        raise ValueError("Benchpair needs Blender on PATH and the packaged studio renderer")
    width = keeper_camera.WIDTH
    with TemporaryDirectory(prefix="lab-benchpair-") as tmp:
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
            raise RuntimeError("Benchpair camera timed out") from None
        images = []
        for name in VIEWS:
            source = folder / f"{name}.png"
            if result.returncode or not source.is_file():
                raise RuntimeError("Benchpair camera failed to render")
            with Image.open(source) as im:
                if im.size != (width, width):
                    raise ValueError("Unexpected benchpair camera dimensions")
                data = io.BytesIO()
                Image.frombytes("RGB", im.size, im.convert("RGB").tobytes()).save(
                    data, format="PNG"
                )
                images.append(data.getvalue())
        return images
