"""Render MuJoCo replay frames in Blender Cycles without resimulating the motion.

blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
    runs/studio.json --frame 50 --out runs/studio.png

Use --frame all --out runs/frames to write a zero-based sequence of PNG files.
The G1 has an illustrative LiDAR housing. Use --no-housing to omit this detail.
"""

import argparse
import json
import sys
from functools import cache
from math import radians
from pathlib import Path

import bmesh
import bpy
from mathutils import Quaternion, Vector

# Linear reflectance, metallic fraction, roughness and clear coat weight.
FINISHES = {
    "shell": ((0.52, 0.58, 0.63), 0.45, 0.27, 0.18),
    "visor": ((0.007, 0.010, 0.015), 0.34, 0.15, 0.52),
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
}


def finish(item):
    if item["material"]:
        return item["material"]
    if item["mesh"] == "head_link":
        return "visor"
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
    if name in ("oak", "shell", "graphite", "rubber", "backdrop"):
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


def geometry(item):
    """MuJoCo includes the mesh compiler's local transform in each world pose."""
    data = bpy.data.meshes.new(item["name"])
    kind = item["kind"]
    a, b, c = item["size"]
    if kind == "mesh":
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
    data.materials.append(material(finish(item)))
    if kind != "box":
        data.polygons.foreach_set("use_smooth", [True] * len(data.polygons))
        data.set_sharp_from_angle(angle=radians(36))
    # Submillimetre highlights on machined edges. Keep adjacent deck pieces flush.
    if kind in ("box", "cylinder") and item["material"] != "deck":
        bevel = obj.modifiers.new("Edge finish", "BEVEL")
        bevel.width = min(0.00055, 0.18 * min(a, b, c or b))
        bevel.segments = 3
        bevel.harden_normals = True
    return obj


def sensor_housing(items, objects):
    """Illustrative G1 trim only. No sensing, collision or effect on the policy."""
    if not any(item["mesh"] == "head_link" for item in items):
        return
    # The G1 pedestal in bimanual.py points downward, centred 52.5 mm below
    # the torso frame. The URDF mid360_joint supplies the offset and tilt.
    pedestal = next(
        obj
        for item, obj in zip(items, objects, strict=True)
        if item["kind"] == "cylinder" and item["name"].startswith("torso_")
    )
    center = Vector((0.0002835, -0.00003, -0.0525 - 0.41618))
    tilt = Quaternion((0, 1, 0), -0.04014257279586953)
    # The upstream sensor link has no mesh. Approximate its housing below the mount.
    for finish_name, radius, depth, offset in (
        ("graphite", 0.041, 0.076, 0.032),
        ("visor", 0.042, 0.034, 0.033),
        ("steel", 0.0421, 0.0016, 0.051),
    ):
        part = geometry(
            {
                "name": f"Illustrative LiDAR housing · {finish_name}",
                "kind": "cylinder",
                "size": (radius, depth / 2, 0),
                "material": finish_name,
            }
        )
        part.parent = pedestal
        part.location = center + tilt @ Vector((0, 0, offset))
        part.rotation_quaternion = tilt


def aim(obj, eye, center):
    obj.location = eye
    obj.rotation_euler = (Vector(center) - obj.location).to_track_quat("-Z", "Y").to_euler()


def softbox(name, eye, size, power, color):
    light = bpy.data.lights.new(name, "AREA")
    light.energy = power
    light.color = color
    light.shape = "RECTANGLE"
    light.size, light.size_y = size
    obj = bpy.data.objects.new(name, light)
    bpy.context.collection.objects.link(obj)
    aim(obj, eye, (0, 0.13, 0.23))


def studio(samples, width, fps):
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
    parser.add_argument("--frame", default="0")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--no-housing", action="store_true")
    parser.add_argument(
        "--device", default="CPU", choices=("CPU", "METAL", "CUDA", "OPTIX", "HIP", "ONEAPI")
    )
    args = parser.parse_args(argv)
    with args.source.open(encoding="utf-8") as file:
        replay = json.load(file)
    frames = replay["frames"]
    sequence = args.frame == "all"
    indices = range(len(frames)) if sequence else [int(args.frame)]
    if not indices or not 0 <= indices[0] < len(frames):
        parser.error(f"Choose a frame from 0 to {len(frames) - 1} or all")
    if args.samples < 1 or args.width < 16:
        parser.error("Use a positive sample count and a width of at least 16 pixels")
    path = args.out.resolve()
    (path if sequence else path.parent).mkdir(parents=True, exist_ok=True)
    scene = studio(args.samples, args.width, replay["fps"])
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
    objects = [geometry(item) for item in replay["objects"]]
    if not args.no_housing:
        sensor_housing(replay["objects"], objects)
    for i in indices:
        for obj, pose in zip(objects, frames[i], strict=True):
            obj.location = pose[:3]
            obj.rotation_quaternion = pose[3:]
        scene.render.filepath = str(path / f"{i:04d}.png" if sequence else path)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    if not bpy.app.background:
        raise RuntimeError("Run in background mode with blender -b")
    main(sys.argv[sys.argv.index("--") + 1 :])
