"""Render MuJoCo replay frames in Blender Cycles without resimulating the motion.

blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
    runs/studio.json --frame 50 --out runs/studio.png

Use --frame all --out runs/frames to write a zero-based sequence of PNG files.
Use --view arms or --view detail for the two task directory views.
The default still selects frame 50 for Linked Mazes and frame 0 for other tasks.
"""

import argparse
import base64
import json
import sys
import tempfile
from functools import cache
from math import radians
from pathlib import Path

import bmesh
import bpy
from mathutils import Quaternion, Vector

# Linear reflectance, metallic fraction, roughness and clear coat weight.
FINISHES = {
    "blue": ((0.014, 0.13, 0.55), 0.32, 0.30, 0.34),
    "red": ((0.63, 0.034, 0.012), 0.16, 0.30, 0.24),
    "amber": ((0.98, 0.37, 0.025), 0.18, 0.32, 0.22),
    "ivory": ((0.82, 0.76, 0.64), 0.03, 0.38, 0.12),
    "walnut": ((0.29, 0.106, 0.035), 0.00, 0.45, 0.10),
    "gunmetal": ((0.134, 0.18, 0.218), 0.6, 0.32, 0.10),
    "copper": ((0.91, 0.39, 0.16), 0.86, 0.23, 0.08),
    "cube": ((0.58, 0.63, 0.68), 0.86, 0.285, 0.04),
    "panda_shell": ((0.78, 0.80, 0.83), 0.14, 0.30, 0.18),
    "panda_graphite": ((0.025, 0.030, 0.038), 0.22, 0.34, 0.10),
    "panda_slate": ((0.065, 0.071, 0.080), 0.24, 0.30, 0.09),
    "panda_flange": ((0.38, 0.42, 0.47), 0.85, 0.29, 0.05),
    "panda_alloy": ((0.56, 0.59, 0.64), 0.77, 0.28, 0.06),
    "panda_blue": ((0.03, 0.24, 0.86), 0.13, 0.21, 0.24),
    "panda_green": ((0.03, 0.64, 0.18), 0.13, 0.21, 0.24),
    "panda_red": ((0.85, 0.07, 0.02), 0.13, 0.21, 0.24),
    "interbotix_black": ((0.024, 0.026, 0.029), 0.28, 0.31, 0.11),
    "so101_polymer": ((1.0, 0.638, 0.013), 0.0, 0.39, 0.08),
    "so101_servo": ((0.010, 0.010, 0.010), 0.08, 0.34, 0.12),
    "shell": ((0.52, 0.58, 0.63), 0.45, 0.27, 0.18),
    "graphite": ((0.020, 0.024, 0.031), 0.28, 0.35, 0.09),
    "steel": ((0.59, 0.65, 0.71), 0.92, 0.24, 0.06),
    "brass": ((0.92, 0.56, 0.17), 0.93, 0.25, 0.06),
    "rubber": ((0.018, 0.021, 0.025), 0.00, 0.62, 0.00),
    "teal": ((0.006, 0.36, 0.33), 0.24, 0.30, 0.20),
    "ink": ((0.012, 0.026, 0.047), 0.19, 0.34, 0.08),
    "slate": ((0.026, 0.061, 0.112), 0.48, 0.29, 0.12),
    "deck": ((0.82, 0.73, 0.57), 0.00, 0.44, 0.06),
    "dot": ((0.35, 0.29, 0.23), 0.00, 0.51, 0.00),
    "goal": ((0.004, 0.46, 0.095), 0.03, 0.32, 0.24),
    "warning": ((0.97, 0.037, 0.006), 0.03, 0.32, 0.24),
    "enamel": ((1.00, 0.095, 0.003), 0.23, 0.16, 0.68),
    "backdrop": ((0.51, 0.55, 0.57), 0.02, 0.72, 0.00),
    "seam": ((0.21, 0.25, 0.27), 0.20, 0.48, 0.00),
    "oak": ((0.41, 0.25, 0.14), 0.00, 0.39, 0.06),
    "cobalt": ((0.003, 0.158, 0.93), 0.19, 0.19, 0.51),
    "ceramic": ((0.79, 0.72, 0.59), 0.01, 0.34, 0.14),
    "case": ((0.023, 0.055, 0.088), 0.57, 0.35, 0.10),
    "scale_strip": ((0.023, 0.055, 0.088), 0.38, 0.35, 0.08),
    "anodized": ((0.025, 0.041, 0.061), 0.49, 0.31, 0.05),
    "acrylic": ((0.64, 0.75, 0.85), 0.00, 0.15, 0.23),
    "clear_acrylic": ((0.99, 0.995, 1.0), 0.00, 0.02, 0.0),
    "worktop": ((0.32, 0.16, 0.07), 0.00, 0.46, 0.05),
}


def fixture_finish(item):
    """Named fixture surfaces and the unlabelled colours used by earlier replays."""
    if item["material"] == "case" and item["body"] == "beam":
        return "scale_strip"
    if item["material"] == "shell" and item["body"] in ("cube0", "cube1", "cube2", "reference"):
        return "cube"
    if item["kind"] == "plane" or item["material"] == "oak":
        return "worktop"
    if item["material"]:
        name = item["material"]
        return {
            "deck": "ceramic",
            "slate": "case",
            "ink": "anodized",
            "guard": "clear_acrylic",
        }.get(name, name)
    if item["body"] not in ("world", "carriage"):
        return finish(item)
    r, g, b, alpha = item["rgba"]
    if alpha < 0.9:
        return "acrylic"
    if r > 0.95:
        return "enamel"
    if r > 0.80:
        return "ceramic" if g > 0.8 else "brass"
    if b > 0.9:
        return "cobalt"
    if g > 0.7:
        return "goal" if b < 0.5 else "steel"
    if r > 0.5:
        return "dot" if g < r else "steel"
    if g > 0.5:
        return "teal"
    return "case" if item["kind"] == "box" and r < 0.15 else "anodized"


def finish(item):
    if item["material"]:
        return item["material"]
    mesh = item["mesh"] or ""
    if mesh.startswith("sts3215"):
        return "so101_servo"
    if "so101" in mesh:
        return "so101_polymer"
    r, g, _, _ = item["rgba"]
    if g > 0.5:
        return "shell" if r > 0.5 else "teal"
    return "rubber" if r > 0.15 else "graphite"


@cache
def material(name):
    color, metallic, roughness, coat = FINISHES[name]
    mat = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    tree = mat.node_tree
    bsdf = tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = 0.16
    if name in ("acrylic", "clear_acrylic"):
        # A frosted sheet would hide the receiver under Impact Relay's clear guard.
        bsdf.inputs["Transmission Weight"].default_value = 1.0 if name == "clear_acrylic" else 0.70
        bsdf.inputs["IOR"].default_value = 1.49
    if name == "cube":
        # Fine directional brushing under the reflected strip lights.
        source = tree.nodes.new("ShaderNodeTexCoord").outputs["Object"]
        stretch = tree.nodes.new("ShaderNodeVectorMath")
        stretch.operation = "MULTIPLY"
        stretch.inputs[1].default_value = (1, 1, 38)
        tree.links.new(source, stretch.inputs[0])
        noise = tree.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 110
        noise.inputs["Detail"].default_value = 2
        tree.links.new(stretch.outputs[0], noise.inputs["Vector"])
        relief = tree.nodes.new("ShaderNodeBump")
        relief.inputs["Strength"].default_value = 0.24
        relief.inputs["Distance"].default_value = 0.000018
        tree.links.new(noise.outputs["Fac"], relief.inputs["Height"])
        tree.links.new(relief.outputs["Normal"], bsdf.inputs["Normal"])
    elif name in ("worktop", "ceramic", "case", "anodized"):
        surface_texture(tree, bsdf, name)
    elif name in (
        "oak",
        "shell",
        "graphite",
        "rubber",
        "backdrop",
        "so101_polymer",
        "interbotix_black",
    ):
        coords = tree.nodes.new("ShaderNodeTexCoord")
        noise = tree.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 1500
        noise.inputs["Detail"].default_value = 3
        source = coords.outputs["Object"]
        if name == "oak":
            # Stretch fibers across the worktop. Coordinates stay in metres.
            scale = tree.nodes.new("ShaderNodeVectorMath")
            scale.operation = "MULTIPLY"
            scale.inputs[1].default_value = (1, 32, 8)
            tree.links.new(source, scale.inputs[0])
            source = scale.outputs[0]
            noise.inputs["Scale"].default_value = 10
            noise.inputs["Distortion"].default_value = 0.25
            ramp = tree.nodes.new("ShaderNodeValToRGB")
            for stop, position, rgb in zip(
                ramp.color_ramp.elements, (0.23, 0.75), ((0.22, 0.11, 0.05), (0.46, 0.26, 0.13))
            ):
                stop.position = position
                stop.color = (*rgb, 1)
            tree.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
            tree.links.new(ramp.outputs[0], bsdf.inputs["Base Color"])
        tree.links.new(source, noise.inputs["Vector"])
        bump = tree.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.25
        bump.inputs["Distance"].default_value = 0.00015 if name == "oak" else 0.00004
        tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def surface_texture(tree, bsdf, name):
    """Keep texture scales in physical units even on small machined parts."""
    source = tree.nodes.new("ShaderNodeTexCoord").outputs["Object"]
    if name == "worktop":
        grain = tree.nodes.new("ShaderNodeVectorMath")
        grain.operation = "MULTIPLY"
        grain.inputs[1].default_value = (1, 21, 8)
        tree.links.new(source, grain.inputs[0])
        source = grain.outputs[0]
        noise = tree.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 10
        noise.inputs["Detail"].default_value = 5
        noise.inputs["Distortion"].default_value = 0.70
        tree.links.new(source, noise.inputs["Vector"])
        ramp = tree.nodes.new("ShaderNodeValToRGB")
        stops = ramp.color_ramp.elements
        stops[0].position, stops[0].color = 0.19, (0.185, 0.090, 0.041, 1)
        stops[1].position, stops[1].color = 0.80, (0.44, 0.256, 0.13, 1)
        stops.new(0.50).color = (0.32, 0.175, 0.088, 1)
        tree.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        tree.links.new(ramp.outputs[0], bsdf.inputs["Base Color"])
    grain = tree.nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 140 if name == "worktop" else 3600
    grain.inputs["Detail"].default_value = 2
    tree.links.new(source, grain.inputs["Vector"])
    relief = tree.nodes.new("ShaderNodeBump")
    relief.inputs["Strength"].default_value = 0.34
    relief.inputs["Distance"].default_value = 0.00009 if name == "worktop" else 0.000019
    tree.links.new(grain.outputs["Fac"], relief.inputs["Height"])
    tree.links.new(relief.outputs["Normal"], bsdf.inputs["Normal"])


def printed_scales(prints):
    """Project the enamel dial and distance markings onto the original XY faces."""
    with tempfile.TemporaryDirectory() as directory:
        for name in ("ceramic", "case"):
            if name not in prints:
                continue
            path = Path(directory) / (name + ".png")
            path.write_bytes(base64.b64decode(prints[name]))
            tree = material("scale_strip" if name == "case" else name).node_tree
            image = tree.nodes.new("ShaderNodeTexImage")
            image.image = bpy.data.images.load(str(path))
            image.image.pack()
            coords = tree.nodes.new("ShaderNodeTexCoord")
            tree.links.new(coords.outputs["Generated"], image.inputs["Vector"])
            tree.links.new(
                image.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"]
            )


def geometry(item, *, prototypes=None):
    """MuJoCo includes the mesh compiler's local transform in each world pose."""
    kind = item["kind"]
    a, b, c = item["size"]
    if prototypes is not None:
        # The exporter preserves MuJoCo mesh asset names across instances.
        key = (kind, item["mesh"] or (a, b, c), item["material"] == "deck")
        if key in prototypes:
            obj = prototypes[key].copy()
            obj.name = item["name"]
            bpy.context.collection.objects.link(obj)
            obj.material_slots[0].link = "OBJECT"
            obj.material_slots[0].material = material(fixture_finish(item))
            return obj
    data = bpy.data.meshes.new(item["name"])
    if kind == "plane":
        # A zero half-extent means an unbounded plane in MuJoCo.
        a, b = a or 8, b or 8
        data.from_pydata([(-a, -b, 0), (a, -b, 0), (a, b, 0), (-a, b, 0)], [], [(0, 1, 2, 3)])
    elif kind == "mesh":
        data.from_pydata(item["vertices"], [], item["faces"])
    else:
        bm = bmesh.new()
        if kind == "box":
            bmesh.ops.create_cube(bm, size=2)
            bmesh.ops.scale(bm, vec=(a, b, c), verts=bm.verts[:])
        elif kind == "cylinder":
            bmesh.ops.create_cone(bm, cap_ends=True, segments=64, radius1=a, radius2=a, depth=2 * b)
        elif kind in ("sphere", "capsule"):
            bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=32, radius=a)
            if kind == "capsule":
                for v in bm.verts:
                    v.co.z += b if v.co.z > 0 else -b
        else:
            raise ValueError(f"Unknown geometry {kind}")
        bm.to_mesh(data)
        bm.free()
    obj = bpy.data.objects.new(item["name"], data)
    bpy.context.collection.objects.link(obj)
    obj.rotation_mode = "QUATERNION"
    if prototypes is None:
        data.materials.append(material(finish(item)))
    else:
        data.materials.append(material(fixture_finish(item)))
        prototypes[key] = obj
    if kind not in ("box", "plane"):
        data.polygons.foreach_set("use_smooth", [True] * len(data.polygons))
        data.set_sharp_from_angle(angle=radians(36))
    # Submillimetre highlights on machined edges. Keep adjacent deck pieces flush.
    if kind in ("box", "cylinder") and item["material"] != "deck":
        bevel = obj.modifiers.new("Edge finish", "BEVEL")
        bevel.width = min(0.00055, 0.18 * min(a, b, c or b))
        bevel.segments = 3
        bevel.harden_normals = True
    return obj


def aim(obj, eye, center):
    obj.location = eye
    obj.rotation_euler = (Vector(center) - obj.location).to_track_quat("-Z", "Y").to_euler()


def softbox(name, eye, size, power, color, center=(0, 0.13, 0.23)):
    light = bpy.data.lights.new(name, "AREA")
    light.energy = power
    light.color = color
    light.shape = "RECTANGLE"
    light.size, light.size_y = size
    obj = bpy.data.objects.new(name, light)
    bpy.context.collection.objects.link(obj)
    aim(obj, eye, center)


def tabletop(scene):
    """Focus on the work surface while keeping the tool's approach visible."""
    center = (0, 0, 0)
    softbox("Key", (-0.38, -0.43, 0.68), (0.4, 0.66), 12, (1, 0.88, 0.75), center)
    softbox("Fill", (0.52, -0.14, 0.4), (0.26, 0.50), 3.5, (0.78, 0.9, 1), center)
    softbox("Rim", (0.33, 0.53, 0.59), (0.56, 0.13), 7, (0.85, 0.94, 1), center)
    camera = bpy.data.cameras.new("Macro")
    scene.camera = bpy.data.objects.new("Camera", camera)
    bpy.context.collection.objects.link(scene.camera)
    aim(scene.camera, (0.236, -0.50, 0.709), (0, 0.001, 0.028))
    camera.lens = 73
    camera.dof.aperture_fstop = 11
    camera.dof.use_dof = True
    camera.dof.focus_distance = scene.camera.location.length


def mounts(replay):
    """Support the fixed arm bases at their recorded heights above the worktop."""
    parts = {}
    surface = None
    for item, pose in zip(replay["objects"], replay["frames"][0], strict=True):
        if item["material"] == "oak":
            surface = pose[2] + (item["size"][2] if item["kind"] == "box" else 0)
        if item["body"] in {"mount", "left_mount", "right_mount"} and item["mesh"]:
            origin, rotation = Vector(pose[:3]), Quaternion(pose[3:])
            parts.setdefault(item["body"], []).extend(
                origin + rotation @ Vector(v) for v in item["vertices"]
            )
    if surface is None:
        return
    for name, points in parts.items():
        top = min(p.z for p in points)
        if top <= surface:
            continue
        x, y = ((min(p[i] for p in points) + max(p[i] for p in points)) / 2 for i in (0, 1))
        # A broad shoe on the table and a machined riser under elevated mounts.
        for label, radius, low, high, finish_name in (
            ("foot", 0.074, surface, min(top, surface + 0.009), "graphite"),
            ("post", 0.045, surface + 0.009, top - 0.009, "shell"),
            ("flange", 0.068, max(surface + 0.009, top - 0.009), top, "graphite"),
        ):
            if high > low:
                obj = geometry(
                    {
                        "kind": "cylinder",
                        "size": (radius, (high - low) / 2, 0),
                        "material": finish_name,
                        "name": f"{name}_{label}",
                    }
                )
                obj.location = (x, y, (high + low) / 2)


def arm_view(scene, task, detail=False):
    """A wider three-quarter view of each tabletop arm and its task."""
    # Both tray tasks share the same rig and the same two SO-101 arms.
    if task == "four-marbles":
        task = "marble-maze"
    eye, target, lens = {
        "lab": ((0.65, -1.26, 0.94), (0, 0.11, 0.302), 48),
        "linked-mazes": ((0.36, -0.9, 0.85), (-0.127, 0, 0.116), 57),
        "marble-maze": ((0.195, -0.84, 0.84), (0, 0.058, 0.115), 51),
        "balance": ((0.72, -1.54, 0.98), (0.035, 0.12, 0.335), 49),
    }[task]
    if task == "marble-maze":
        scene.view_settings.exposure = -0.45
    if detail and task == "lab":
        eye, target, lens = (0.25, -0.61, 0.555), (0, 0, 0.04), 52
    elif detail and task == "balance":
        eye, target, lens = (0.165, -1.02, 0.63), (0, 0.04, 0.167), 53
    elif detail:
        eye, target, lens = (0.136, -0.341, 0.696), (0, 0, 0.067), 57
    softbox("Window", (-0.62, -0.46, 1.07), (0.54, 0.82), 34, (1, 0.9, 0.8), target)
    softbox("Fill", (0.74, -0.31, 0.73), (0.4, 0.7), 12, (0.77, 0.88, 1), target)
    softbox("Strip", (-0.1, 0.54, 0.82), (0.8, 0.14), 13, (0.89, 0.94, 1), target)
    camera = bpy.data.cameras.new("Workstation")
    scene.camera = bpy.data.objects.new("Camera", camera)
    bpy.context.collection.objects.link(scene.camera)
    aim(scene.camera, eye, target)
    camera.lens = lens
    camera.dof.use_dof = True
    camera.dof.aperture_fstop = 16
    camera.dof.focus_distance = (scene.camera.location - Vector((0, 0, 0.07))).length


def studio(samples, width, fps, task, view="studio"):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.render.resolution_x = width
    scene.render.resolution_y = width * 3 // 4
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Ambient")
    scene.world.color = (0.11, 0.13, 0.15)
    if (
        task in ("balance", "four-marbles", "lab")
        or view == "arms"
        or (task == "marble-maze" and view == "detail")
    ):
        arm_view(scene, task, detail=view == "detail")
        return scene
    if task == "linked-mazes":
        tabletop(scene)
        return scene
    softbox("Window", (-0.84, -0.44, 1.14), (0.60, 0.94), 41, (1, 0.88, 0.74))
    softbox("Fill", (0.98, -0.28, 0.68), (0.33, 0.86), 8, (0.76, 0.87, 1))
    softbox("Rim", (0.30, 0.62, 0.88), (0.73, 0.18), 13, (0.83, 0.94, 1))
    camera = bpy.data.cameras.new("Studio")
    scene.camera = bpy.data.objects.new("Camera", camera)
    bpy.context.collection.objects.link(scene.camera)
    aim(scene.camera, (0.355, -0.84, 0.93), (0, 0.14, 0.208))
    camera.lens = 39
    camera.dof.use_dof = True
    camera.dof.focus_distance = 1.255
    camera.dof.aperture_fstop = 4
    return scene


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frame")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument(
        "--view",
        choices=("studio", "arms", "detail"),
        default="studio",
        help="Default replay camera, tabletop arms, or close-up of the task",
    )
    parser.add_argument(
        "--device", default="CPU", choices=("CPU", "METAL", "CUDA", "OPTIX", "HIP", "ONEAPI")
    )
    args = parser.parse_args(argv)
    with args.source.open(encoding="utf-8") as file:
        replay = json.load(file)
    frames = replay["frames"]
    task = replay.get("task", "marble-maze")
    if task not in ("linked-mazes", "marble-maze", "balance", "four-marbles", "lab"):
        parser.error(f"Unsupported task {task!r}")
    if args.frame is None:
        preferred = 50 if task == "linked-mazes" else 0
        args.frame = str(min(preferred, len(frames) - 1))
    sequence = args.frame == "all"
    indices = range(len(frames)) if sequence else [int(args.frame)]
    if not indices or not 0 <= indices[0] < len(frames):
        parser.error(f"Choose a frame from 0 to {len(frames) - 1} or all")
    if args.samples < 1 or args.width < 16:
        parser.error("Use a positive sample count and a width of at least 16 pixels")
    path = args.out.resolve()
    (path if sequence else path.parent).mkdir(parents=True, exist_ok=True)
    scene = studio(args.samples, args.width, replay["fps"], task, args.view)
    if task == "balance":
        printed_scales(replay.get("prints", {}))
    if args.view != "studio" or task == "four-marbles":
        mounts(replay)
    if args.device != "CPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = args.device
        prefs.refresh_devices()
        for device in prefs.devices:
            device.use = device.type == args.device
        if not any(device.use for device in prefs.devices):
            parser.error(f"No device available for {args.device}")
        scene.cycles.device = "GPU"
    scene.render.use_persistent_data = sequence
    objects = []
    prototypes = {} if task in ("linked-mazes", "balance", "lab") else None
    for item in replay["objects"]:
        if item["rgba"][3] == 0:
            objects.append(None)
            continue
        objects.append(geometry(item, prototypes=prototypes))
    for i in indices:
        for obj, pose in zip(objects, frames[i], strict=True):
            if obj is None:
                continue
            obj.location = pose[:3]
            obj.rotation_quaternion = pose[3:]
        scene.render.filepath = str(path / f"{i:04d}.png" if sequence else path)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    if not bpy.app.background:
        raise RuntimeError("Run in background mode with blender -b")
    main(sys.argv[sys.argv.index("--") + 1 :])
