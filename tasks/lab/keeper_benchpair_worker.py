"""One fixed physical lighting rig, with two simultaneous thin-lens exposures."""

import importlib.util
import json
import runpy
import sys
from math import cos, pi, sin
from pathlib import Path

import bpy


def sweep(width, height, rear_y, bend_radius, thickness):
    """Build the tabletop return, a quarter-circle bend and an upright sheet."""
    edge = rear_y - bend_radius
    profile = [(edge - 0.015, thickness)]
    for i in range(49):
        angle = pi * i / 96
        profile.append(
            (edge + bend_radius * sin(angle), thickness + bend_radius * (1 - cos(angle)))
        )
    profile.append((rear_y, height))
    vertices = [(x, y, z) for y, z in profile for x in (-width / 2, width / 2)]
    faces = [(a, a + 1, a + 3, a + 2) for a in range(0, len(vertices) - 2, 2)]
    mesh = bpy.data.meshes.new("Paper")
    mesh.from_pydata(vertices, [], faces)
    mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
    obj = bpy.data.objects.new("Fixed sweep", mesh)
    bpy.context.collection.objects.link(obj)
    shell = obj.modifiers.new("Backing", "SOLIDIFY")
    shell.thickness = thickness
    shell.offset = -1
    paper = bpy.data.materials.new("Matte grey")
    if bpy.app.version < (5, 0, 0):
        paper.use_nodes = True
    shader = paper.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (0.193, 0.227, 0.255, 1)
    shader.inputs["Roughness"].default_value = 0.9
    mesh.materials.append(paper)


def surface(obj, item):
    """Directional grinding on metal and a compressed, fine mould texture on rubber."""
    rail = item["body"] == "fixture" and item["material"] == "steel" and item["kind"] == "box"
    grip = item["body"] == "spring_A" and item["material"] in ("amber", "rubber")
    pad = item["material"] == "panda_graphite" and item["body"].startswith("jaw_")
    if not (rail or grip or pad):
        return

    tree = obj.material_slots[0].material.node_tree
    shader = tree.nodes["Principled BSDF"]
    # A continuous texture on fixed steel avoids cloned wear on the two covers.
    origin = (
        tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
        if rail
        else tree.nodes.new("ShaderNodeTexCoord").outputs["Object"]
    )
    scale = tree.nodes.new("ShaderNodeVectorMath")
    scale.operation = "MULTIPLY"
    tree.links.new(origin, scale.inputs[0])
    if rail:
        # Grind along each plate's long dimension, leaving the short returns satin.
        tangent = (0, 1, 0) if item["size"][1] > item["size"][0] else (1, 0, 0)
        scale.inputs[1].default_value = tuple(110 if x else 2350 for x in tangent)
        axis = tree.nodes.new("ShaderNodeVectorTransform")
        axis.convert_from, axis.convert_to, axis.vector_type = "OBJECT", "WORLD", "VECTOR"
        axis.inputs["Vector"].default_value = tangent
        tree.links.new(axis.outputs[0], shader.inputs["Tangent"])
        anisotropy = shader.inputs.get("Anisotropic") or shader.inputs["Anisotropic IOR Level"]
        anisotropy.default_value = 0.29
        shader.inputs["Base Color"].default_value = (0.46, 0.49, 0.52, 1)
        low, high, height = 0.235, 0.453, 0.000004
    else:
        scale.inputs[1].default_value = (1850, 1850, 1850)
        low, high, height = 0.38, 0.73, 0.000045
        if item["material"] != "amber":
            shader.inputs["Base Color"].default_value = (0.028, 0.031, 0.033, 1)
            shader.inputs["Metallic"].default_value = 0
            shader.inputs["Coat Weight"].default_value = 0

    # Larger patches vary the gloss only. Both textures move with the object.
    grain = tree.nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 1
    grain.inputs["Detail"].default_value = 2
    tree.links.new(scale.outputs[0], grain.inputs["Vector"])
    polish = tree.nodes.new("ShaderNodeTexNoise")
    polish.inputs["Scale"].default_value = 79
    polish.inputs["Detail"].default_value = 3
    tree.links.new(origin, polish.inputs["Vector"])
    mix = tree.nodes.new("ShaderNodeMixRGB")
    mix.inputs[0].default_value = 0.55
    tree.links.new(grain.outputs["Fac"], mix.inputs[1])
    tree.links.new(polish.outputs["Fac"], mix.inputs[2])
    gloss = tree.nodes.new("ShaderNodeMapRange")
    gloss.inputs["To Min"].default_value = low
    gloss.inputs["To Max"].default_value = high
    tree.links.new(mix.outputs[0], gloss.inputs["Value"])
    tree.links.new(gloss.outputs[0], shader.inputs["Roughness"])
    relief = tree.nodes.new("ShaderNodeBump")
    relief.inputs["Strength"].default_value = 0.35
    relief.inputs["Distance"].default_value = height
    tree.links.new(grain.outputs["Fac"], relief.inputs["Height"])
    tree.links.new(relief.outputs["Normal"], shader.inputs["Normal"])


def main():
    script, width, samples = sys.argv[sys.argv.index("--") + 1 :]
    spec = importlib.util.spec_from_file_location("studio", script)
    studio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(studio)
    finish = runpy.run_path(str(Path(__file__).with_name("keeper_worker.py")))["finish"]
    replay = json.loads(Path("scene.json").read_text())
    scene = studio.studio(int(samples), int(width), 25, "lab", "top", load_rig=True)
    scene.cycles.seed = 19
    scene.cycles.use_animated_seed = False
    scene.view_settings.look = "None"
    scene.view_settings.view_transform = "Khronos PBR Neutral"
    scene.view_settings.exposure = -0.75
    focus = (0, 0, 0.06)
    studio.softbox("Front strip", (-0.282, -0.39, 0.20), (0.30, 0.09), 1.18, (1, 0.91, 0.83), focus)
    studio.softbox("Edge", (0.32, -0.12, 0.23), (0.09, 0.36), 0.82, (0.78, 0.91, 1), focus)
    studio.softbox("Bounce", (0.175, -0.31, 0.08), (0.12, 0.10), 0.32, (1, 0.9, 0.76), focus)
    studio.softbox("Rail", (-0.41, 0.22, 0.54), (0.20, 0.33), 1.48, (0.94, 0.97, 1), focus)
    # The low strip is behind and below the elevation camera. Its reflection
    # separates the bright steel jaws from the matte neutral sweep.
    studio.softbox("Return", (-0.12, -1.161, 0.06), (0.50, 0.095), 1.40, (1, 0.98, 0.96), focus)
    sweep(**replay["sweep"])
    studio.FINISHES.update(
        catch_latch=((0.82, 0.225, 0.016), 0, 0.46, 0.045),
        case=((0.021, 0.064, 0.11), 0.48, 0.32, 0.05),
        teal=((0.004, 0.51, 0.41), 0, 0.26, 0.23),
    )
    prototypes = {}
    for item, pose in zip(replay["objects"], replay["frames"][0], strict=True):
        if not item["rgba"][3]:
            continue
        obj = studio.geometry(finish(item), prototypes=prototypes, lab=True)
        surface(obj, item)
        obj.location = pose[:3]
        obj.rotation_quaternion = pose[3:]

    # The studio adds distant walls on the first side view. Both exposures
    # then see the very same room, visible surfaces and physical pose.
    for view in ("side", "top"):
        lens = replay["lenses"][view]
        camera = scene.camera.data
        camera.sensor_height = lens["sensor_mm"]
        studio.lab_camera(scene, view, replay["cameras"])
        camera.dof.use_dof = True
        camera.dof.focus_distance = lens["focus_m"]
        camera.dof.aperture_fstop = lens["fstop"]
        scene.render.filepath = str(Path(f"{view}.png").resolve())
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
