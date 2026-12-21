"""Blender-side process for the SO-101 cameras. Loaded with --factory-startup."""

import importlib.util
import json
import sys
from pathlib import Path


def tray_studio(studio, scene):
    """Photograph the exposed four-ball tray with light down the open handle gap."""
    scene.camera.data.dof.use_dof = True
    scene.camera.data.dof.focus_distance = 0.767
    scene.camera.data.dof.aperture_fstop = 13
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -0.51
    # The reflected window reveals the shallow facets through incidence
    # alone. The light, colour and finish are the same for every pocket.
    focus = (0, 0, 0.035)
    studio.softbox("High window", (-0.025, 0.55, 0.76), (0.26, 0.52), 7.1, (1, 0.945, 0.89), focus)
    studio.softbox(
        "Ceiling bounce", (-0.345, -0.32, 0.49), (0.31, 0.36), 10.1, (0.87, 0.94, 1), focus
    )
    studio.softbox("Edge strip", (0.39, 0.03, 0.45), (0.52, 0.12), 1.1, (0.96, 0.97, 1), focus)
    studio.FINISHES.update(
        so101_polymer=((0.795, 0.401, 0.011), 0, 0.49, 0.025),
        so101_servo=((0.021, 0.024, 0.029), 0.08, 0.43, 0.04),
        enamel=((0.72, 0.064, 0.007), 0.0, 0.206, 0.43),
        deck=((0.733, 0.717, 0.682), 0, 0.60, 0.012),
        brass=((0.88, 0.503, 0.119), 0.70, 0.31, 0.02),
        ink=((0.023, 0.043, 0.068), 0.42, 0.44, 0.017),
        pocket=((0.005, 0.211, 0.205), 0.51, 0.282, 0.032),
    )
    for name, finish in (("ink", "bridge_alloy"), ("brass", "brass"), ("deck", "ivory")):
        tree = studio.material(name).node_tree
        studio.lab_surface(tree, tree.nodes["Principled BSDF"], finish, studio.FINISHES[name][2])

    # Small variations in the ground ceramic deck are tied to the tray,
    # independent of pocket or ball placement.
    tree = studio.material("deck").node_tree
    grain = tree.nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 427
    grain.inputs["Detail"].default_value = 2
    tree.links.new(tree.nodes.new("ShaderNodeTexCoord").outputs["Object"], grain.inputs["Vector"])
    tone = tree.nodes.new("ShaderNodeMixRGB")
    tone.inputs[1].default_value = (0.636, 0.624, 0.595, 1)
    tone.inputs[2].default_value = (0.820, 0.802, 0.756, 1)
    tree.links.new(grain.outputs["Fac"], tone.inputs[0])
    tree.links.new(tone.outputs[0], tree.nodes["Principled BSDF"].inputs["Base Color"])


def workstation(studio, data):
    import bpy

    scene = studio.studio(data["samples"], data["width"], 20, "marble-maze", view="detail")
    studio.lab_camera(scene, "top", data)
    scene.render.use_persistent_data = True
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = data["seed"]
    scene.render.filter_size = 1.04
    scene.view_settings.look = "None"
    scene.view_settings.view_transform = "Khronos PBR Neutral"
    scene.view_settings.exposure = -0.87
    scene.world.color = (0.056, 0.065, 0.080)
    # Keep bright rectangular reflections off the far apertures.
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)
    if not data.get("four_marbles"):
        focus = (0, 0, 0.05)
        studio.softbox(
            "Left window", (-0.57, -0.27, 0.79), (0.41, 0.57), 20, (1, 0.955, 0.92), focus
        )
        studio.softbox("Cross fill", (0.57, 0.03, 0.69), (0.46, 0.69), 7, (0.78, 0.87, 1), focus)
        studio.softbox("Edge", (0.44, 0.55, 0.49), (0.55, 0.14), 4.5, (0.85, 0.94, 1), focus)
        studio.softbox(
            "Low bounce", (-0.12, -0.56, 0.18), (0.37, 0.13), 1.0, (0.91, 0.97, 1), focus
        )
    studio.FINISHES.update(
        so101_polymer=((0.85, 0.49, 0.010), 0, 0.46, 0.017),
        so101_servo=((0.018, 0.021, 0.027), 0.05, 0.44, 0.015),
        slate=((0.012, 0.035, 0.080), 0.48, 0.45, 0.012),
        ink=((0.008, 0.020, 0.053), 0.21, 0.50, 0.006),
        deck=((0.770, 0.749, 0.704), 0.0, 0.61, 0.011),
        brass=((0.88, 0.49, 0.064), 0.32, 0.42, 0.02),
        warning=((0.66, 0.003, 0.024), 0, 0.57, 0),
        enamel=((0.814, 0.105, 0.004), 0.053, 0.18, 0.35),
    )
    if data.get("four_marbles"):
        tray_studio(studio, scene)
    wood = studio.material("trim_bench", lab=True)
    for node in wood.node_tree.nodes:
        if node.type == "TEX_NOISE":
            node.inputs["Scale"].default_value *= 1.6
        if node.type == "VALTORGB":
            colors = ((0.12, 0.074, 0.042), (0.21, 0.135, 0.077), (0.33, 0.225, 0.131))
            for stop, color in zip(node.color_ramp.elements, colors, strict=True):
                stop.color = (*color, 1)
    slate = studio.material("slate").node_tree
    studio.lab_surface(slate, slate.nodes["Principled BSDF"], "bridge_alloy", 0.43)
    # Fine print striations in object coordinates follow each arm link.
    tree = studio.material("so101_polymer").node_tree
    tex = tree.nodes.new("ShaderNodeTexWave")
    tex.wave_type = "BANDS"
    tex.bands_direction = "Z"
    tex.inputs["Scale"].default_value = 1380
    tex.inputs["Distortion"].default_value = 0.06
    tex.inputs["Detail Scale"].default_value = 0.18
    tree.links.new(tree.nodes.new("ShaderNodeTexCoord").outputs["Object"], tex.inputs["Vector"])
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.17
    bump.inputs["Distance"].default_value = 0.000027
    tree.links.new(tex.outputs["Fac"], bump.inputs["Height"])
    tree.links.new(tree.nodes["Bump"].outputs["Normal"], bump.inputs["Normal"])
    tree.links.new(bump.outputs["Normal"], tree.nodes["Principled BSDF"].inputs["Normal"])
    return scene


def union(items):
    """Emit the exterior of the box union in tray coordinates, with no internal seams."""
    boxes, levels = [], set()
    for item in items:
        x, y, z = item["local"]
        a, b, c = item["size"]
        # The fixture dimensions lie on a half-millimetre grid.
        levels.add((round(z - c, 6), round(z + c, 6)))
        boxes.append(tuple(round(v, 6) for v in (x - a, y - b, x + a, y + b)))
    (depth,) = levels
    xs = sorted({x for x1, y1, x2, y2 in boxes for x in (x1, x2)})
    ys = sorted({y for x1, y1, x2, y2 in boxes for y in (y1, y2)})
    cells = set()
    for x1, y1, x2, y2 in boxes:
        cells.update(
            (i, j)
            for i in range(xs.index(x1), xs.index(x2))
            for j in range(ys.index(y1), ys.index(y2))
        )
    verts = {}
    faces = []

    def point(i, j, z):
        p = (xs[i], ys[j], depth[z])
        return verts.setdefault(p, len(verts))

    for i, j in sorted(cells):
        bottom, top = [
            [point(i, j, z), point(i + 1, j, z), point(i + 1, j + 1, z), point(i, j + 1, z)]
            for z in range(2)
        ]
        faces.extend((top, bottom[::-1]))
        for side, neighbor in enumerate(((i, j - 1), (i + 1, j), (i, j + 1), (i - 1, j))):
            if neighbor in cells:
                continue
            nxt = (side + 1) % 4
            faces.append([bottom[side], bottom[nxt], top[nxt], top[side]])
    return list(verts), faces


def surface(studio, items, material, width):
    import bpy

    coords, faces = union(items)
    mesh = bpy.data.meshes.new(material + "-joined")
    mesh.from_pydata(coords, [], faces)
    obj = bpy.data.objects.new(material + "-joined", mesh)
    bpy.context.collection.objects.link(obj)
    obj.rotation_mode = "QUATERNION"
    mesh.materials.append(studio.material(material))
    mod = obj.modifiers.new("Machined edges", "BEVEL")
    mod.segments = 3
    mod.limit_method = "ANGLE"
    mod.width = width
    mod.harden_normals = True
    return obj


def main():
    import bpy
    from mathutils import Matrix

    path = sys.argv[sys.argv.index("--") + 1]
    spec = importlib.util.spec_from_file_location("studio", path)
    studio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(studio)
    data = json.loads(Path("scene.json").read_text())
    scene = workstation(studio, data)
    objects = []
    rails, deck = [], []
    for item in data["objects"]:
        obj = None
        if item["name"].startswith(("wall_", "slot_")):
            rails.append(item)
        elif item["name"].startswith("deck_"):
            deck.append(item)
        elif data.get("four_marbles") and item["name"].startswith("socket_"):
            # Keep all 16 actual inclined faces and their original transforms.
            # The generic box chamfer would cut grooves along their intersections.
            obj = studio.geometry(dict(item, material="pocket"))
            obj.modifiers.clear()
        elif item["rgba"][3]:
            obj = studio.geometry(item)
            if item["material"] == "oak":
                obj.data.materials[0] = studio.material("trim_bench", lab=True)
        objects.append(obj)
    joined = (surface(studio, rails, "ink", 0.00029), surface(studio, deck, "deck", 0.00016))
    target = Path("frame.png").resolve()
    scene.render.filepath = str(target)
    for _ in sys.stdin:
        pose = json.loads(Path("pose.json").read_bytes())
        for obj, transform in zip(objects, pose["transforms"], strict=True):
            if obj is not None:
                obj.location = transform[:3]
                obj.rotation_quaternion = transform[3:]
        for obj in joined:
            obj.location = pose["tray_position"]
            obj.rotation_quaternion = Matrix(pose["tray_rotation"]).to_quaternion()
        bpy.ops.render.render(write_still=True)
        target.replace("ready.png")


if __name__ == "__main__":
    main()
