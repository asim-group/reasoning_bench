"""Persistent Cycles policy camera for the workshop balance."""

import importlib.util
import json
import sys
from pathlib import Path


def main():
    import bpy

    path = sys.argv[sys.argv.index("--") + 1]
    spec = importlib.util.spec_from_file_location("studio", path)
    studio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(studio)
    data = json.loads(Path("scene.json").read_bytes())
    scene = studio.studio(data["samples"], data["width"], 25, "balance", view="detail")
    studio.lab_camera(scene, "top", data)
    camera = scene.camera.data
    if data["ortho_m"] is not None:
        camera.type = "ORTHO"
        camera.ortho_scale = data["ortho_m"]
    else:
        camera.dof.use_dof = True
        camera.dof.focus_distance = data["focus_m"]
        camera.dof.aperture_fstop = 11
        camera.dof.aperture_blades = 9
    scene.render.use_persistent_data = True
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = data["seed"]
    scene.cycles.filter_width = 1.0
    scene.view_settings.exposure = -0.46
    scene.world.color = (0.065, 0.073, 0.087)
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)
    center = (0, 0.06, 0.10)
    studio.softbox("Window", (-0.66, -0.41, 0.84), (0.38, 0.65), 29, (1, 0.94, 0.87), center)
    studio.softbox("Card", (0.50, -0.22, 0.42), (0.55, 0.78), 5, (0.74, 0.86, 1), center)
    studio.softbox("Reflection", (0.25, 0.79, 0.32), (0.68, 0.12), 5, (0.85, 0.93, 1), center)
    studio.softbox("Strip", (-0.91, 0.29, 0.74), (0.16, 0.65), 4, (0.89, 0.94, 1), center)
    studio.FINISHES.update(
        balance_walnut=studio.FINISHES["walnut"],
        teal=((0.001, 0.41, 0.327), 0.05, 0.56, 0.0),
        cube=((0.49, 0.535, 0.57), 0.78, 0.34, 0.025),
        warning=((0.85, 0.022, 0.004), 0.06, 0.33, 0.12),
    )
    studio.printed_scales(data["prints"])
    if data.get("satin_weights"):
        # A long, narrow source produces a moving highlight on the brushed sides.
        studio.softbox(
            "Bench strip",
            (-0.46, -0.54, 0.30),
            (0.075, 0.52),
            3.2,
            (1, 0.95, 0.90),
            (0.10, 0.06, 0.17),
        )
    if data.get("end_view"):
        studio.bench_surround()
        studio.softbox(
            "End reflector",
            (0.74, 0.36, 0.44),
            (0.11, 0.38),
            3.5,
            (1, 0.95, 0.88),
            (0.27, 0.10, 0.18),
        )
    prototypes = {}
    objects = []
    for item in data["objects"]:
        if item["name"].startswith("end_screw_"):
            item["socket"] = True
        if data.get("satin_weights") and item["material"] == "cube":
            item["material"] = "weight_alloy"
        elif item["name"] == "mat":
            item["material"] = "rubber"
        elif item["material"] == "oak":
            item["material"] = "trim_bench"
        elif item["material"] == "walnut":
            item["material"] = "balance_walnut"
        grain = item["material"] in (
            "trim_bench",
            "balance_walnut",
            "steel",
            "brass",
            "rubber",
            "teal",
            "panda_alloy",
            "weight_alloy",
        )
        objects.append(studio.geometry(item, prototypes=prototypes, lab=grain))
    target = Path("frame.png").resolve()
    scene.render.filepath = str(target)
    for _ in sys.stdin:
        pose = json.loads(Path("pose.json").read_bytes())
        for obj, transform in zip(objects, pose, strict=True):
            obj.location = transform[:3]
            obj.rotation_quaternion = transform[3:]
        bpy.ops.render.render(write_still=True)
        target.replace("ready.png")


if __name__ == "__main__":
    main()
