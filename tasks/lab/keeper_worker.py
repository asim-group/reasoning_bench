"""Blender-only workshop optics for the enclosed spring latch."""

import importlib.util
import json
import sys
from pathlib import Path

import bpy


def finish(item):
    """The steel covers and guide rails are brushed along their long axes."""
    mat = item["material"]
    kind = item["kind"]
    if mat == "oak":
        return {**item, "material": "trim_bench"}
    if item["body"] == "fixture":
        if kind == "cylinder" and mat == "brass":
            return {**item, "socket": True}
        if kind == "box" and mat == "steel" and item["size"][1] > 0.05:
            return {**item, "material": "catch_rail"}
    if item["body"] == "spring_A":
        if mat == "amber":
            return {**item, "material": "catch_latch"}
        if mat == "rubber":
            return {**item, "material": "catch_stop"}
    return item


def main():
    script, width, samples = sys.argv[sys.argv.index("--") + 1 :]
    spec = importlib.util.spec_from_file_location("studio", script)
    studio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(studio)
    replay = json.loads(Path("scene.json").read_text())
    scene = studio.studio(int(samples), int(width), 25, "lab", "top", load_rig=True)
    studio.lab_camera(scene, "top", replay["cameras"])
    scene.cycles.seed = 19
    scene.cycles.use_animated_seed = False
    scene.view_settings.look = "None"
    scene.view_settings.view_transform = "Khronos PBR Neutral"
    scene.view_settings.exposure = -0.77
    # Fixed lateral strip reflections locate the sliding edges under the fingers.
    focus = (0, 0, 0.052)
    studio.softbox("Front strip", (-0.11, -0.39, 0.17), (0.40, 0.044), 0.8, (1, 0.91, 0.83), focus)
    studio.softbox("Cool edge", (0.37, -0.10, 0.23), (0.042, 0.34), 0.75, (0.78, 0.91, 1), focus)
    studio.softbox(
        "Bearing bounce", (0.036, -0.32, 0.081), (0.046, 0.145), 0.26, (1, 0.9, 0.76), focus
    )
    studio.softbox(
        "Rail reflection", (-0.128, 0.37, 0.571), (0.189, 0.32), 1.25, (0.94, 0.97, 1), focus
    )
    studio.FINISHES.update(
        catch_rail=((0.48, 0.53, 0.60), 0.89, 0.34, 0.018),
        catch_latch=((0.94, 0.294, 0.012), 0, 0.41, 0.09),
        catch_stop=((0.027, 0.031, 0.034), 0, 0.58, 0.012),
        case=((0.021, 0.064, 0.11), 0.48, 0.32, 0.05),
        teal=((0.004, 0.51, 0.41), 0, 0.26, 0.23),
    )
    prototypes = {}
    for item, pose in zip(replay["objects"], replay["frames"][0], strict=True):
        if not item["rgba"][3]:
            continue
        obj = studio.geometry(finish(item), prototypes=prototypes, lab=True)
        obj.location = pose[:3]
        obj.rotation_quaternion = pose[3:]
    scene.render.filepath = str(Path("frame.png").resolve())
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
