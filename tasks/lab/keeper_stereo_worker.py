"""Render both calibrated views in one Blender process without advancing time."""

import importlib.util
import json
import runpy
import sys
from pathlib import Path

import bpy


def main():
    # Build exactly the same scene and first exposure as the workshop camera.
    workshop = Path(__file__).with_name("keeper_worker.py")
    runpy.run_path(str(workshop))["main"]()
    Path("frame.png").replace("top.png")

    script = sys.argv[sys.argv.index("--") + 1]
    spec = importlib.util.spec_from_file_location("studio", script)
    studio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(studio)
    scene = bpy.context.scene
    cameras = json.loads(Path("scene.json").read_text())["cameras"]
    studio.lab_camera(scene, "side", cameras)
    scene.render.filepath = str(Path("side.png").resolve())
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
