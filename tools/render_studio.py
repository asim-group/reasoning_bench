"""Render MuJoCo replay frames in Blender Cycles without resimulating the motion.

blender -b --factory-startup --python-exit-code 1 -P tools/render_studio.py -- \
    runs/studio.json --frame 50 --out runs/studio.png

Use --frame all --out runs/frames to write a zero-based sequence of PNG files.
Use --view arms or --view detail for the two task directory views.
Use --view top, side or inspection for square Lab camera RGB.
The default still selects frame 50 for Linked Mazes and frame 0 for other tasks.
"""

import argparse
import base64
import json
import sys
import tempfile
from functools import cache
from math import atan2, cos, radians, sin, tan, tau
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

BAYONET_HARDWARE = ("bayonet-machined-v1", "bayonet-molded-v1")
LAB_CAMERAS = {"top": "top", "side": "side", "inspection": "detail"}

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
    "weight_alloy": ((0.53, 0.57, 0.60), 0.89, 0.32, 0.025),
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
    "bridge_alloy": ((0.056, 0.083, 0.112), 0.76, 0.39, 0.08),
    "bridge_cut": ((0.52, 0.56, 0.60), 0.92, 0.29, 0.00),
    "bridge_grip": ((0.90, 0.295, 0.012), 0.00, 0.59, 0.01),
    "bridge_pier": ((0.009, 0.268, 0.246), 0.13, 0.38, 0.19),
    "load_scale": ((0.79, 0.75, 0.65), 0.0, 0.52, 0.04),
    "load_bench": ((0.31, 0.18, 0.086), 0.0, 0.49, 0.035),
    "socket_plate": ((0.013, 0.126, 0.405), 0.57, 0.37, 0.11),
    "socket_pin": ((0.89, 0.50, 0.105), 0.91, 0.28, 0.04),
    "socket_land": ((0.61, 0.64, 0.66), 0.73, 0.41, 0.04),
    "trim_case": ((0.009, 0.124, 0.071), 0.61, 0.37, 0.12),
    "trim_grip": ((0.85, 0.28, 0.022), 0.0, 0.61, 0.01),
    "trim_foot": ((0.127, 0.143, 0.155), 0.82, 0.32, 0.05),
    "trim_index": ((0.82, 0.756, 0.595), 0.0, 0.5, 0.05),
    "trim_bench": ((0.31, 0.20, 0.12), 0.0, 0.54, 0.025),
    "key_roof": ((0.009, 0.104, 0.166), 0.64, 0.37, 0.095),
    "key_gate": ((0.52, 0.56, 0.59), 0.79, 0.41, 0.035),
    "key_shoe": ((0.90, 0.56, 0.155), 0.96, 0.215, 0.04),
    "key_handle": ((0.63, 0.101, 0.032), 0.0, 0.54, 0.035),
    "key_base": ((0.035, 0.044, 0.054), 0.26, 0.50, 0.01),
    "key_index": ((0.865, 0.82, 0.68), 0.0, 0.51, 0.045),
    "catch_rail": ((0.47, 0.515, 0.55), 0.91, 0.295, 0.015),
    "catch_cup": ((0.008, 0.11, 0.38), 0.60, 0.36, 0.11),
    "catch_latch": ((0.84, 0.157, 0.022), 0.0, 0.53, 0.045),
    "catch_shoe": ((0.884, 0.502, 0.137), 0.92, 0.24, 0.04),
    "catch_index": ((0.884, 0.823, 0.679), 0.0, 0.51, 0.03),
    "catch_stop": ((0.018, 0.023, 0.027), 0.0, 0.70, 0.00),
    "catch_finish": ((0.71, 0.017, 0.01), 0.0, 0.46, 0.08),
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
    if item["material"] in ("load_bench", "trim_bench"):
        return item["material"]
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


def lab_surface(tree, bsdf, name, roughness):
    """Keep texture mapping in local metres so highlights follow the moving parts."""
    origin = tree.nodes.new("ShaderNodeTexCoord").outputs["Object"]

    def grain(scale, stretch=(1, 1, 1), distortion=0.0):
        axes = tree.nodes.new("ShaderNodeVectorMath")
        axes.operation = "MULTIPLY"
        axes.inputs[1].default_value = stretch
        tree.links.new(origin, axes.inputs[0])
        noise = tree.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = scale
        noise.inputs["Detail"].default_value = 3
        noise.inputs["Distortion"].default_value = distortion
        tree.links.new(axes.outputs[0], noise.inputs["Vector"])
        return noise.outputs["Fac"]

    if name == "balance_walnut":
        # The long axis of the workshop yoke mesh is local Z.
        rings = grain(21, (13, 12, 1), 0.6)
        tones = tree.nodes.new("ShaderNodeValToRGB")
        shades = tones.color_ramp.elements
        shades[0].position, shades[0].color = 0.26, (0.086, 0.026, 0.008, 1)
        shades[1].position, shades[1].color = 0.72, (0.346, 0.112, 0.032, 1)
        tree.links.new(rings, tones.inputs["Fac"])
        tree.links.new(tones.outputs[0], bsdf.inputs["Base Color"])
        texture, distance, variation = rings, 0.000027, 0.10
    elif name in ("load_bench", "trim_bench"):
        # Edge-glued hardwood. Give each strip a different grain origin and
        # tone using its local Y coordinate, independent of the episode.
        axis = tree.nodes.new("ShaderNodeSeparateXYZ")
        tree.links.new(origin, axis.inputs[0])
        strip = tree.nodes.new("ShaderNodeTexVoronoi")
        strip.voronoi_dimensions = "1D"
        strip.inputs["Scale"].default_value = 15.6
        strip.inputs["Randomness"].default_value = 0.34
        tree.links.new(axis.outputs["Y"], strip.inputs["W"])
        offset = tree.nodes.new("ShaderNodeVectorMath")
        offset.operation = "ADD"
        tree.links.new(origin, offset.inputs[0])
        tree.links.new(strip.outputs["Color"], offset.inputs[1])
        origin = offset.outputs[0]
        growth = grain(5.3, (1, 23, 8), 0.72)
        pores = grain(114, (1, 11, 6), 0.22)
        tint = tree.nodes.new("ShaderNodeMixRGB")
        tint.inputs[0].default_value = 0.28
        tree.links.new(growth, tint.inputs[1])
        tree.links.new(strip.outputs["Color"], tint.inputs[2])
        ramp = tree.nodes.new("ShaderNodeValToRGB")
        stops = ramp.color_ramp.elements
        stops[0].position, stops[0].color = 0.22, (0.117, 0.063, 0.031, 1)
        stops[1].position, stops[1].color = 0.78, (0.400, 0.278, 0.166, 1)
        stops.new(0.47).color = (0.252, 0.148, 0.071, 1)
        shade = tint.outputs[0]
        if name == "trim_bench":
            # Subtle latewood follows curved growth lines inside each strip.
            # Leave the top plane and its contact height unchanged.
            rings = tree.nodes.new("ShaderNodeMath")
            rings.operation = "MULTIPLY"
            rings.inputs[1].default_value = 109.0
            tree.links.new(grain(2.3, (1, 5.2, 1), 0.4), rings.inputs[0])
            bands = tree.nodes.new("ShaderNodeMath")
            bands.operation = "SINE"
            tree.links.new(rings.outputs[0], bands.inputs[0])
            tone = tree.nodes.new("ShaderNodeMath")
            tone.operation = "MULTIPLY_ADD"
            tone.inputs[1].default_value = 0.059
            tree.links.new(bands.outputs[0], tone.inputs[0])
            tree.links.new(shade, tone.inputs[2])
            shade = tone.outputs[0]
            stops[0].color = (0.138, 0.081, 0.043, 1)
            stops[1].color = (0.237, 0.148, 0.081, 1)
            stops[2].color = (0.38, 0.265, 0.163, 1)
        tree.links.new(shade, ramp.inputs["Fac"])
        tree.links.new(ramp.outputs[0], bsdf.inputs["Base Color"])
        texture, distance, variation = pores, 0.000115, 0.24
    elif name == "worktop":
        # Broad growth bands and narrow, open pores have distinct spatial scales.
        bands = grain(4.5, (1, 11, 7), 1.45)
        pores = grain(165, (1, 10, 4), 0.3)
        tint = tree.nodes.new("ShaderNodeMixRGB")
        tint.blend_type = "MULTIPLY"
        tint.inputs[0].default_value = 0.38
        tree.links.new(bands, tint.inputs[1])
        tree.links.new(pores, tint.inputs[2])
        ramp = tree.nodes.new("ShaderNodeValToRGB")
        stops = ramp.color_ramp.elements
        stops[0].position, stops[0].color = 0.18, (0.134, 0.069, 0.035, 1)
        stops[1].position, stops[1].color = 0.63, (0.355, 0.219, 0.125, 1)
        stops.new(0.40).color = (0.243, 0.132, 0.066, 1)
        tree.links.new(tint.outputs[0], ramp.inputs["Fac"])
        tree.links.new(ramp.outputs[0], bsdf.inputs["Base Color"])
        texture, distance, variation = pores, 0.000115, 0.27
        roughness = 0.52
    elif name == "weight_alloy":
        # The weight shell's mesh X axis is upright. Blend circumferential
        # machining lines with broader changes in polish in the same frame.
        tangent = tree.nodes.new("ShaderNodeVectorTransform")
        tangent.vector_type = "VECTOR"
        tangent.convert_from = "OBJECT"
        tangent.convert_to = "WORLD"
        tangent.inputs["Vector"].default_value = (0, 0.7071, 0.7071)
        tree.links.new(tangent.outputs["Vector"], bsdf.inputs["Tangent"])
        anisotropy = bsdf.inputs.get("Anisotropic") or bsdf.inputs["Anisotropic IOR Level"]
        anisotropy.default_value = 0.41
        lines = tree.nodes.new("ShaderNodeMixRGB")
        lines.inputs[0].default_value = 0.31
        tree.links.new(grain(62, (39, 1, 1)), lines.inputs[1])
        tree.links.new(grain(48, (5, 1, 1.3), 0.2), lines.inputs[2])
        texture, distance, variation = lines.outputs[0], 0.000012, 0.22
    elif name in ("bridge_alloy", "trim_case", "key_roof", "catch_cup", "catch_rail"):
        # Satin anodizing over longitudinal brushing. The optical axis rotates
        # with the extrusion, independently of the payload sealed inside.
        tangent = tree.nodes.new("ShaderNodeVectorTransform")
        tangent.vector_type = "VECTOR"
        tangent.convert_from = "OBJECT"
        tangent.convert_to = "WORLD"
        tangent.inputs["Vector"].default_value = (1, 0.01, 0)
        tree.links.new(tangent.outputs["Vector"], bsdf.inputs["Tangent"])
        anisotropy = bsdf.inputs.get("Anisotropic") or bsdf.inputs["Anisotropic IOR Level"]
        anisotropy.default_value = 0.48
        if name == "key_roof":
            # Keep the brushing continuous across the fixed roof sections.
            origin = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
        if name == "catch_rail":
            # Longitudinal grind marks sit under a finer, less directional polish.
            polish = tree.nodes.new("ShaderNodeMixRGB")
            polish.inputs[0].default_value = 0.23
            tree.links.new(grain(38, (1, 58, 58)), polish.inputs[1])
            tree.links.new(grain(750, (1, 3, 3)), polish.inputs[2])
            texture, distance, variation = polish.outputs[0], 0.000009, 0.17
        else:
            texture, distance, variation = grain(46, (1, 42, 42)), 0.000014, 0.21
        if name in ("trim_case", "key_roof", "catch_cup"):
            # Fine longitudinal abrasion breaks the anodized surface in places.
            abrasion = tree.nodes.new("ShaderNodeMapRange")
            abrasion.inputs["From Min"].default_value = 0.64
            abrasion.inputs["From Max"].default_value = 0.8
            abrasion.inputs["To Max"].default_value = 0.24
            tree.links.new(grain(65, (1, 62, 49)), abrasion.inputs["Value"])
            metal = tree.nodes.new("ShaderNodeMixRGB")
            metal.inputs[1].default_value = (*FINISHES[name][0], 1)
            metal.inputs[2].default_value = (0.39, 0.47, 0.42, 1)
            tree.links.new(abrasion.outputs["Result"], metal.inputs[0])
            tree.links.new(metal.outputs[0], bsdf.inputs["Base Color"])
    elif name in ("key_shoe", "catch_shoe"):
        # A light oxide film breaks up the reflected strip on the moving brass.
        # Local coordinates keep its pattern attached through all key poses.
        patina = tree.nodes.new("ShaderNodeValToRGB")
        stops = patina.color_ramp.elements
        stops[0].position, stops[0].color = 0.30, (0.79, 0.443, 0.105, 1)
        stops[1].position, stops[1].color = 0.64, (*FINISHES[name][0], 1)
        tree.links.new(grain(104, (1.3, 1.6, 1), 0.8), patina.inputs["Fac"])
        tree.links.new(patina.outputs[0], bsdf.inputs["Base Color"])
        texture, distance, variation = grain(142, (17, 18, 1)), 0.000004, 0.08
    elif name in ("bridge_grip", "trim_grip", "key_handle", "catch_latch"):
        # Matte, moulded stipple under the gripper jaws.
        texture, distance, variation = grain(1250), 0.000095, 0.22
    elif name in ("socket_plate", "socket_pin", "socket_land", "trim_foot", "key_gate"):
        # The extrusion runs along Y, the brass key is polished vertically
        # and the bearing lands are face-milled along X. All scales are local.
        direction = {
            "socket_plate": (29, 1, 21),
            "socket_pin": (35, 35, 1),
            "socket_land": (1, 28, 17),
            "trim_foot": (28, 1, 17),
            "key_gate": (1, 21, 33),
        }[name]
        texture, distance, variation = grain(83, direction), 0.000012, 0.24
    elif name in ("steel", "brass", "case", "panda_alloy", "panda_flange", "bridge_cut"):
        # Brushed aluminium and brass, with tooling marks parallel to the long axis.
        texture, distance, variation = grain(185, (1, 22, 16)), 0.000010, 0.20
        roughness = 0.31 if name != "case" else 0.38
    elif name in ("rubber", "panda_graphite", "panda_slate", "catch_stop"):
        texture, distance, variation = grain(1750), 0.000060, 0.15
    else:
        # Fine orange peel in the coating on shells and coloured workpieces.
        texture, distance, variation = grain(780), 0.000040, 0.17
        if name in ("red", "blue", "teal", "amber", "ivory", "panda_shell"):
            bsdf.inputs["Metallic"].default_value = 0.0
    gloss = tree.nodes.new("ShaderNodeMapRange")
    gloss.inputs["To Min"].default_value = roughness - variation
    gloss.inputs["To Max"].default_value = roughness + variation
    if name in (
        "socket_plate",
        "socket_pin",
        "socket_land",
        "trim_foot",
        "key_gate",
        "key_shoe",
        "catch_shoe",
        "catch_cup",
    ):
        # Irregular hand polishing modulates only the gloss. No painted marks,
        # object IDs or camera-dependent coordinates are baked into the surface.
        wear = tree.nodes.new("ShaderNodeMixRGB")
        wear.inputs[0].default_value = 0.43
        tree.links.new(texture, wear.inputs[1])
        tree.links.new(grain(57, (1.3, 0.72, 1.1), 0.7), wear.inputs[2])
        tree.links.new(wear.outputs[0], gloss.inputs["Value"])
    else:
        tree.links.new(texture, gloss.inputs["Value"])
    tree.links.new(gloss.outputs["Result"], bsdf.inputs["Roughness"])
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.42
    bump.inputs["Distance"].default_value = distance
    tree.links.new(texture, bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


@cache
def material(name, lab=False):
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
    if lab and name not in ("acrylic", "clear_acrylic"):
        lab_surface(tree, bsdf, name, roughness)
    elif name == "cube":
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
            tree = material("scale_strip" if name == "case" else name, lab=False).node_tree
            image = tree.nodes.new("ShaderNodeTexImage")
            image.image = bpy.data.images.load(str(path))
            image.image.pack()
            coords = tree.nodes.new("ShaderNodeTexCoord")
            tree.links.new(coords.outputs["Generated"], image.inputs["Vector"])
            tree.links.new(
                image.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"]
            )


def bridge_finish(item):
    """Keep the same visible housing and fasteners for either ballast position."""
    if item["body"] not in ("beam", "pier"):
        return item
    if item["kind"] == "cylinder" and item["material"] == "steel":
        return {**item, "socket": True}
    coatings = {"amber": "bridge_grip", "teal": "bridge_pier"}
    return {**item, "material": coatings.get(item["material"], item["material"])}


def socket_head(data, radius, half_height):
    """Recess a hex drive inside the existing flush fastener's cylindrical envelope."""
    count = 48
    vertices = []
    faces = [tuple(reversed(range(count)))]
    for level, z in enumerate((-half_height, half_height, half_height, -0.5 * half_height)):
        for i in range(count):
            angle = tau * i / count
            r = radius if level < 2 else 0.41 * radius / cos(angle % (tau / 6) - tau / 12)
            vertices.append((r * cos(angle), r * sin(angle), z))
            if level:
                a = (level - 1) * count + i
                b = (level - 1) * count + (i + 1) % count
                faces.append((a, b, b + count, a + count))
    faces.append(tuple(range(3 * count, 4 * count)))
    data.from_pydata(vertices, [], faces)


def geometry(item, *, prototypes=None, lab=False):
    """MuJoCo includes the mesh compiler's local transform in each world pose."""
    kind = item["kind"]
    a, b, c = item["size"]
    if prototypes is not None:
        # The exporter preserves MuJoCo mesh asset names across instances.
        # The beam carries a distinct material slot on its exposed cut edge.
        edge = (
            item["material"]
            if item["material"]
            in ("deck", "bridge_alloy", "trim_case", "trim_grip", "key_handle", "catch_latch")
            else None
        )
        key = (kind, item["mesh"] or (a, b, c), edge, item.get("socket", False))
        if key in prototypes:
            obj = prototypes[key].copy()
            obj.name = item["name"]
            bpy.context.collection.objects.link(obj)
            obj.material_slots[0].link = "OBJECT"
            obj.material_slots[0].material = material(fixture_finish(item), lab=lab)
            return obj
    data = bpy.data.meshes.new(item["name"])
    if kind == "plane":
        # A zero half-extent means an unbounded plane in MuJoCo.
        a, b = a or 8, b or 8
        data.from_pydata([(-a, -b, 0), (a, -b, 0), (a, b, 0), (-a, b, 0)], [], [(0, 1, 2, 3)])
    elif kind == "mesh":
        data.from_pydata(item["vertices"], [], item["faces"])
    elif item.get("socket"):
        socket_head(data, a, b)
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
        data.materials.append(material(fixture_finish(item), lab=lab))
        prototypes[key] = obj
    if item.get("socket"):
        data.materials.append(material("anodized", lab=True))
        data.polygons[-1].material_index = 1
    if kind not in ("box", "plane"):
        data.polygons.foreach_set("use_smooth", [True] * len(data.polygons))
        data.set_sharp_from_angle(angle=radians(36))
    # Submillimetre highlights on machined edges. Keep adjacent deck pieces flush.
    if kind in ("box", "cylinder") and item["material"] != "deck":
        bevel = obj.modifiers.new("Edge finish", "BEVEL")
        bevel.width = min(0.00055, 0.18 * min(a, b, c or b))
        bevel.segments = 3
        bevel.harden_normals = True
        if lab and item["material"] in ("trim_case", "trim_grip", "key_handle", "catch_latch"):
            # Round the exposed edges within the original bounding box.
            radius = 0.00085 if item["material"] == "trim_case" else 0.0014
            bevel.width = min(radius, 0.18 * min(a, b, c or b))
            bevel.segments = 5
        if lab and item["material"] == "bridge_alloy":
            # A single bright machined chamfer catches the light on dark edges.
            data.materials.append(material("bridge_cut", lab=True))
            bevel.material = 1
            bevel.width = min(0.0008, 0.18 * min(a, b, c or b))
            bevel.segments = 1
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


def arm_view(scene, task, detail=False, *, load_rig=False, dock_window=False):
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
    if dock_window:
        # Fixed across views and timesteps. The rear key casts the scale
        # shadow toward the lens and the front strip picks out both rails.
        center = (0, 0.138, 0.070)
        scene.world.color = (0.049, 0.057, 0.068)
        softbox("Window", (-0.78, 0.74, 0.87), (0.50, 0.65), 30, (1, 0.93, 0.84), center)
        softbox("Fill", (0.61, -0.58, 0.74), (0.70, 0.85), 8.6, (0.75, 0.87, 1), center)
        softbox("Strip", (-0.08, -0.56, 0.225), (0.53, 0.04), 0.69, (1, 0.95, 0.90), center)
        softbox("Upright", (0.50, 0.02, 0.28), (0.06, 0.36), 0.59, (0.89, 0.94, 1), center)
    elif load_rig:
        # A narrower window casts a legible penumbra under the thin bearings.
        # Keep the sources fixed across all observation and gallery cameras.
        center = (0, 0, 0.04)
        scene.world.color = (0.064, 0.072, 0.085)
        softbox("Window", (-0.73, -0.46, 0.9), (0.32, 0.59), 32, (1, 0.94, 0.85), center)
        softbox("Fill", (0.81, -0.26, 0.71), (0.86, 0.92), 8, (0.72, 0.85, 1), center)
        softbox("Strip", (0.12, 0.76, 0.64), (0.92, 0.14), 8, (0.86, 0.93, 1), center)
    elif task == "lab":
        scene.world.color = (0.047, 0.054, 0.065)
        softbox("Window", (-0.80, -0.20, 0.84), (0.53, 0.70), 25, (1, 0.93, 0.83), target)
        softbox("Fill", (0.76, -0.54, 0.60), (0.68, 0.81), 7, (0.77, 0.88, 1), target)
        softbox("Strip", (0.22, 0.65, 0.58), (0.85, 0.09), 11, (0.89, 0.94, 1), target)
        softbox("Rake", (0.61, 0.08, 0.24), (0.045, 0.55), 1.5, (1, 0.95, 0.89), target)
    else:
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


def join_fixture_faces(replay, objects):
    """Keep the exact union of overlapping box rails without coincident shadow faces."""
    groups = {}
    for spec, pose, obj in zip(replay["objects"], replay["frames"][0], objects, strict=True):
        if obj is None or spec["kind"] != "box":
            continue
        if spec["body"] != "world" and spec["material"] != "key_roof":
            continue
        if abs(pose[3]) != 1 or spec["rgba"][3] != 1:
            continue
        x, y, z = spec["size"]
        key = (fixture_finish(spec), pose[2], z)
        groups.setdefault(key, []).append((obj, pose[0], pose[1], x, y))
    for (finish_name, _, _), boxes in groups.items():
        # The keyway is machined into a single plate. Its MuJoCo boxes
        # share faces exactly, so union touching tiles as well as overlaps.
        threshold = -1e-8 if finish_name == "key_roof" else 1e-8
        while boxes:
            root = boxes.pop()
            connected = [root]
            for _, x, y, a, b in connected:
                for part in boxes.copy():
                    other, u, v, c, d = part
                    if abs(x - u) >= a + c - threshold or abs(y - v) >= b + d - threshold:
                        continue
                    boxes.remove(part)
                    connected.append(part)
                    # Combine unrounded solids first, then bevel the exposed edges.
                    other.modifiers.clear()
                    other.hide_render = True
                    mods = root[0].modifiers
                    union = mods.new("Coplanar rails", "BOOLEAN")
                    union.operation = "UNION"
                    union.solver = "EXACT"
                    union.object = other
                    mods.move(len(mods) - 1, 0)


def bayonet_pedestal(replay):
    """Match only the fixed 24-sector bearing from the Bayonet workbench."""
    names = {f"pedestal{i}": i for i in range(24)}
    parts = {}
    for idx, spec in enumerate(replay["objects"]):
        slot = names.get(spec.get("name"))
        if slot is None:
            continue
        if (
            slot in parts
            or spec["kind"] != "box"
            or spec["body"] != "world"
            or spec["material"] != "steel"
            or tuple(spec["size"]) != (0.0195, 0.00665, 0.022)
            or spec["rgba"][3] != 1
        ):
            return ()
        parts[slot] = idx
    if len(parts) != 24:
        return ()
    for slot, idx in parts.items():
        a = tau * slot / 24
        x, y = 0.0305 * cos(a), 0.15 + 0.0305 * sin(a)
        # Exports round translations and quaternion components to six decimals.
        for frame in replay["frames"]:
            u, v, z, w, qx, qy, qz = frame[idx]
            if (
                max(
                    abs(x - u),
                    abs(y - v),
                    abs(z - 0.03),
                    abs(qx),
                    abs(qy),
                    abs(qz * cos(a / 2) - w * sin(a / 2)),
                )
                > 1e-6
            ):
                return ()
    return tuple(parts[i] for i in range(24))


def pedestal_mesh():
    """Single steel annulus in pedestal0's local frame, leaving the shaft bore open."""
    count = 192
    vertices, faces = [], []
    for z, radius in ((-0.022, 0.05), (0.022, 0.05), (0.022, 0.011), (-0.022, 0.011)):
        # Preserve the nominal 11 and 50 mm tangent radii on the faceted mesh.
        r = radius / cos(tau / (2 * count))
        for i in range(count):
            angle = tau * i / count
            vertices.append((r * cos(angle) - 0.0305, r * sin(angle), z))
    for j in range(4):
        p, q = j * count, (j + 1) % 4 * count
        for i in range(count):
            k = (i + 1) % count
            faces.append((p + i, p + k, q + k, q + i))
    return vertices, faces


def bayonet_wall_mesh(sections):
    """Continuous guide wall, retaining both tangent ends of the open arc."""
    vertices, faces = [], []
    step = radians(8)
    stations = [(0, -0.003525)]
    stations.extend((i * step / 4, 0) for i in range(4 * (sections - 1) + 1))
    stations.append(((sections - 1) * step, 0.003525))
    for j, (angle, offset) in enumerate(stations):
        inner = 0.042 if offset else 0.042 / cos(step / 2)
        for radius, z in ((0.05, -0.024), (0.05, 0.024), (inner, 0.024), (inner, -0.024)):
            vertices.append(
                (
                    radius * cos(angle) - offset * sin(angle) - 0.046,
                    radius * sin(angle) + offset * cos(angle),
                    z,
                )
            )
        if j:
            for i in range(4):
                a, b = 4 * (j - 1) + i, 4 * (j - 1) + (i + 1) % 4
                faces.append((a, a + 4, b + 4, b))
    faces.extend([(0, 1, 2, 3), tuple(reversed(range(len(vertices) - 4, len(vertices))))])
    return vertices, faces


def bayonet_optical_scene(replay):
    """Exclude concealed gates from indirect light and BVH construction, optics only."""
    if replay.get("task") != "lab" or not bayonet_pedestal(replay):
        raise ValueError("Machined hardware requires the Bayonet Ledge fixture")
    ledge_parts(replay)
    # Keyed fixtures isolate all internal contacts in a collision-only body.
    marks = {
        f"{color}{side}_{i}" for color in ("teal", "silver") for side in range(2) for i in range(4)
    }
    if marks.issubset({o["name"] for o in replay["objects"]}):
        if any(o["name"].startswith(("gate", "pocket", "deep")) for o in replay["objects"]):
            raise ValueError("Cartridge contact geometry in the camera scene")
        return replay
    gates = {f"gate{side}_{j}" for side in range(2) for j in range(2)}
    visible = []
    for i, spec in enumerate(replay["objects"]):
        if spec["name"] not in gates:
            visible.append(i)
            continue
        if (
            spec["body"] != "world"
            or spec["kind"] != "box"
            or tuple(spec["size"]) not in ((0.006, 0.0012, 0.0039), (0.006, 0.0012, 0.01685))
        ):
            raise ValueError("Unexpected Bayonet Ledge gate")
        gates.remove(spec["name"])
    if gates:
        raise ValueError("Missing Bayonet Ledge gate")
    return {
        **replay,
        "objects": [replay["objects"][i] for i in visible],
        "frames": [[frame[i] for i in visible] for frame in replay["frames"]],
    }


def ledge_mesh(roof):
    """Sweep a stepped cover or a lower bearing between the two exposed pin slots."""
    x0, z0 = (35.5, 101.35) if roof else (23.6, 65)
    # Radius, height and tangential extension at each open end, in mm.
    # Compensate for chord sag so the nominal 18.05 mm bore stays clear.
    inner = 18.05 / cos(radians(0.75))
    profile = (
        [
            (50, 100, 2.75),
            (50, 102.7, 2.75),
            (inner, 102.7, 1.2),
            (inner, 99.7, 1.2),
            (22.05, 99.7, 1.2),
            (22.05, 100, 1.2),
        ]
        if roof
        else [(29.15, 52, 1.65), (29.15, 78, 1.65), (inner, 78, 1.65), (inner, 52, 1.65)]
    )
    stations = [(0, -1), *((radians(j * 1.5), 0) for j in range(77)), (radians(114), 1)]
    vertices, faces = [], []
    n = len(profile)
    for j, (angle, sign) in enumerate(stations):
        for i, (r, z, d) in enumerate(profile):
            vertices.append(
                (
                    (r * cos(angle) - sign * d * sin(angle) - x0) * 0.001,
                    (r * sin(angle) + sign * d * cos(angle)) * 0.001,
                    (z - z0) * 0.001,
                )
            )
            if j:
                a, b = (j - 1) * n + i, (j - 1) * n + (i + 1) % n
                faces.append((a, a + n, b + n, b))
    faces.extend((tuple(range(n)), tuple(reversed(range(len(vertices) - n, len(vertices))))))
    return vertices, faces


def ledge_parts(replay):
    """Check all 20 stations of both opposed guards before joining any seams."""
    specs, poses = replay["objects"], replay["frames"][0]
    slots = {o["name"]: i for i, o in enumerate(specs)}
    parts = []
    for side in range(2):
        groups = []
        for name, r, z, size in (
            ("cap", 0.0355, 0.10135, (0.0145, 0.00275, 0.00135)),
            ("seal", 0.02005, 0.1012, (0.002, 0.0012, 0.0015)),
            ("base", 0.0236, 0.065, (0.00555, 0.00165, 0.013)),
        ):
            ids = [slots.get(f"{name}{side}_{i}") for i in range(20)]
            if None in ids:
                raise ValueError("Missing Bayonet Ledge sectors")
            # Normalize mirrored fixtures to increasing azimuth.
            if (poses[ids[0]][1] > poses[ids[-1]][1]) != bool(side):
                ids.reverse()
            for j, idx in enumerate(ids):
                spec = specs[idx]
                a = radians(side * 180 - 57 + j * 6)
                x, y, h, w, qx, qy, qz = poses[idx]
                if (
                    spec["body"] != "world"
                    or spec["kind"] != "box"
                    or spec["material"] != "slate"
                    or tuple(spec["size"]) != size
                    or max(
                        abs(x - r * cos(a)),
                        abs(y - 0.15 - r * sin(a)),
                        abs(h - z),
                        abs(qx),
                        abs(qy),
                        abs(qz * cos(a / 2) - w * sin(a / 2)),
                    )
                    > 2e-6
                    or any(frame[idx] != poses[idx] for frame in replay["frames"])
                ):
                    raise ValueError("Unexpected Bayonet Ledge geometry")
            groups.append(ids)
        cap, seal, base = groups
        parts.extend(((True, cap + seal), (False, base)))
    return parts


def machine_ledge(replay, objects):
    for roof, ids in ledge_parts(replay):
        root = objects[ids[0]]
        mesh = bpy.data.meshes.new("Stepped cover" if roof else "Lower bearing")
        vertices, faces = ledge_mesh(roof)
        mesh.from_pydata(vertices, [], faces)
        mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
        mesh.set_sharp_from_angle(angle=radians(36))
        mesh.materials.append(root.active_material)
        root.data = mesh
        for idx in ids[1:]:
            objects[idx].hide_render = True


def bayonet_finish(replay, objects):
    """Apply only after the fixed pedestal has been recognized."""
    specs, poses = replay["objects"], replay["frames"][0]
    ledge = replay.get("hardware") in BAYONET_HARDWARE
    if ledge:
        machine_ledge(replay, objects)
    for side in range(2):
        prefix = f"support{side}_"
        slots = {s["name"]: i for i, s in enumerate(specs) if s["name"].startswith(prefix)}
        ids = [slots.get(f"{prefix}{i}") for i in range(len(slots))]
        if ledge:
            slots = {s["name"]: i for i, s in enumerate(specs)}
            ids = [slots.get(f"skirt{side}_{i}") for i in range(6)] + ids
        if len(ids) < 2 or None in ids:
            continue
        a, b = (poses[i] for i in ids[:2])
        if a[0] * (b[1] - 0.15) < b[0] * (a[1] - 0.15):
            ids.reverse()
        if not bayonet_arc_matches(replay, ids):
            continue
        root = objects[ids[0]]
        mesh = bpy.data.meshes.new("Milled guide")
        vertices, faces = bayonet_wall_mesh(len(ids))
        mesh.from_pydata(vertices, [], faces)
        mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
        mesh.set_sharp_from_angle(angle=radians(36))
        mesh.materials.append(root.active_material)
        root.data = mesh
        for i in ids[1:]:
            objects[i].hide_render = True

    bolts = {}
    for i, (spec, pose, obj) in enumerate(zip(specs, poses, objects, strict=True)):
        if obj is None:
            continue
        size = tuple(spec["size"])
        if spec["body"] == "plug" and spec["name"] == "handle" and size == (0.014, 0.018, 0.019):
            obj.material_slots[0].link = "OBJECT"
            obj.material_slots[0].material = material("trim_grip", lab=True)
        if spec["body"] != "world" or spec["kind"] != "cylinder":
            continue
        x, y, z = pose[:3]
        if abs(x) != 0.052 or y not in (0.098, 0.202):
            continue
        if spec["material"] == "steel" and size == (0.0055, 0.001, 0) and z == 0.009:
            bolts[x, y] = obj
        elif (
            (x, y) in bolts
            and size == (0.002, 0.0001, 0)
            and z == 0.01005
            and spec["material"] == "slate"
        ):
            head = bolts[x, y]
            mesh = bpy.data.meshes.new("Socket retaining screw")
            socket_head(mesh, 0.0055, 0.001)
            mesh.materials.append(head.active_material)
            mesh.materials.append(material("anodized", lab=True))
            mesh.polygons[-1].material_index = 1
            head.data = mesh
            obj.hide_render = True


def bayonet_arc_matches(replay, ids):
    """Avoid filling a break in the guide or replacing a moving section."""
    poses = replay["frames"][0]
    anchor = poses[ids[0]]
    start = 2 * atan2(anchor[6], anchor[3])
    for i, idx in enumerate(ids):
        spec = replay["objects"][idx]
        a = start + radians(i * 8)
        x, y, z, w, qx, qy, qz = poses[idx]
        if (
            spec["body"] != "world"
            or spec["kind"] != "box"
            or spec["material"] != "slate"
            or tuple(spec["size"]) != (0.004, 0.003525, 0.024)
            or max(
                abs(x - 0.046 * cos(a)),
                abs(y - 0.15 - 0.046 * sin(a)),
                abs(z - 0.076),
                abs(qx),
                abs(qy),
                abs(qz * cos(a / 2) - w * sin(a / 2)),
            )
            > 2e-6
            or any(frame[idx] != poses[idx] for frame in replay["frames"])
        ):
            return False
    return True


def join_bayonet_pedestal(replay, objects):
    # The 24 coplanar collision blocks cause black radial self-shadowing in Cycles.
    # Keep every replay pose and the original steel material and edge bevel.
    sectors = bayonet_pedestal(replay)
    if not sectors:
        return
    bayonet_finish(replay, objects)
    root = objects[sectors[0]]
    mesh = bpy.data.meshes.new("Turned pedestal")
    vertices, faces = pedestal_mesh()
    mesh.from_pydata(vertices, [], faces)
    mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
    mesh.set_sharp_from_angle(angle=radians(36))
    mesh.materials.append(root.active_material)
    root.data = mesh
    for i in sectors[1:]:
        objects[i].hide_render = True


def uses_machined_rail(replay):
    """Existing replays retain the original hardware, regardless of light or lens."""
    if "hardware" not in replay:
        return False
    if replay.get("hardware") in (*BAYONET_HARDWARE, "flywheel-v1"):
        return False
    if replay.get("hardware") != "rail-machined-v1":
        raise ValueError(f"Unknown replay hardware {replay['hardware']!r}")
    # The counterbores are dimensioned for these specific slider and post envelopes.
    boxes = {
        (item["body"], tuple(item["size"])) for item in replay["objects"] if item["kind"] == "box"
    }
    posts = {
        item["name"]
        for item in replay["objects"]
        if item["kind"] == "box" and tuple(item["size"]) == (0.011, 0.064, 0.062)
    }
    if (
        replay.get("task") != "lab"
        or not {"post_-204", "post_204"} <= posts
        or not all((body, (0.025, 0.023, 0.012)) in boxes for body in ("cart", "driver"))
    ):
        raise ValueError("Machined hardware requires the Reversing Rail housing and sliders")
    return True


def rail_bush_mesh(y, z, half, seat=False):
    """Turn a sleeve about X. Arguments are local millimetres, vertices are metres."""
    # The OD is recessed on both sides. No lip projects into slider travel.
    h = half - 0.12
    r = 3.025 if seat else 3.06
    profile = [
        (h - 0.25, 5.48),
        (h, 5.23),
        (h, 3.55),
        (h - 0.34, r),
        (0.34 - h, r),
        (-h, 3.55),
        (-h, 5.23),
        (0.25 - h, 5.48),
    ]
    vertices, faces = [], []
    count = 48
    for j, (x, radius) in enumerate(profile):
        for i in range(count):
            a = tau * i / count
            vertices.append(
                (x * 0.001, (y + radius * cos(a)) * 0.001, (z + radius * sin(a)) * 0.001)
            )
            p, q = j * count, ((j + 1) % len(profile)) * count
            k = (i + 1) % count
            faces.append((p + i, p + k, q + k, q + i))
    return vertices, faces


def machine_rail(replay, objects):
    """Recess visual bushings and hardware inside the original MuJoCo envelopes.

    Each component follows its parent's measured pose throughout a replay.
    Dimensions and local offsets are in millimetres.
    """

    def part(parent, name, data, finish):
        obj = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(obj)
        obj.parent = parent
        data.materials.append(material(finish, lab=True))
        return obj

    def stock(host, height, center, finish, replace=False):
        data = bpy.data.meshes.new("Post")
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=2)
        bmesh.ops.scale(bm, vec=(0.011, 0.064, height * 0.0005), verts=bm.verts[:])
        bmesh.ops.translate(bm, vec=(0, 0, center * 0.001), verts=bm.verts[:])
        bm.to_mesh(data)
        bm.free()
        if replace:
            host.data = data
            host.modifiers.clear()
            data.materials.append(material(finish, lab=True))
            return host
        return part(host, "Bearing housing", data, finish)

    def cut(obj, half=0, tunnels=(), top=(), front=(), trim=False):
        # A single subtraction cuts the through-bushes and all blind counterbores.
        data = bpy.data.meshes.new("Counterbores")
        bm = bmesh.new()

        def cylinder(r, depth, xyz, axis):
            matrix = Matrix.Translation(tuple(v * 0.001 for v in xyz))
            if axis:
                matrix = matrix @ Matrix.Rotation(tau / 4, 4, axis)
            bmesh.ops.create_cone(
                bm,
                cap_ends=True,
                segments=48,
                radius1=r * 0.001,
                radius2=r * 0.001,
                depth=depth * 0.001,
                matrix=matrix,
            )

        for y, z in tunnels:
            cylinder(5.5, 2 * half + 4, (0, y, z), "Y")
        for x, y, z, r in top:
            cylinder(r, 5, (x, y, z - 1.5), None)
        for x, y, z, r in front:
            cylinder(r, 5, (x, y + 1.5, z), "X")
        bm.to_mesh(data)
        bm.free()
        tool = bpy.data.objects.new("Drill", data)
        bpy.context.collection.objects.link(tool)
        tool.parent = obj
        tool.hide_render = True
        tool.display_type = "WIRE"
        obj.modifiers.clear()
        sub = obj.modifiers.new("Drill", "BOOLEAN")
        sub.operation = "DIFFERENCE"
        sub.solver = "EXACT"
        sub.object = tool
        bevel = obj.modifiers.new("Mill edge", "BEVEL")
        bevel.width = 0.00020 if trim else 0.00043
        bevel.segments = 2
        bevel.harden_normals = True
        if trim:
            return
        for side, holes in ((False, top), (True, front)):
            for x, y, z, r in holes:
                screw = bpy.data.meshes.new("Socket")
                socket_head(screw, (r - 0.55) * 0.001, 0.00178)
                bolt = part(obj, "Socket head", screw, "key_gate" if r == 4.4 else "steel")
                bolt.location = (
                    x * 0.001,
                    (y + (2.22 if side else 0)) * 0.001,
                    (z - (0 if side else 2.22)) * 0.001,
                )
                if side:
                    bolt.rotation_euler[0] = tau / 4
                screw.materials.append(material("anodized", lab=True))
                screw.polygons[-1].material_index = 1
                chamfer = bolt.modifiers.new("Seat", "BEVEL")
                chamfer.width = 0.00020
                chamfer.segments = 2

    def bushing(obj, y, z, half, seat=False):
        vertices, faces = rail_bush_mesh(y, z, half, seat)
        mesh = bpy.data.meshes.new("Guide bush")
        mesh.from_pydata(vertices, [], faces)
        part(obj, "Turned sleeve", mesh, "catch_shoe")
        if seat:
            # The stock shaft finishes at the post plane. Continue its seating
            # through the new bore, stopping inside the existing outer end plug.
            mesh = bpy.data.meshes.new("Inner shaft")
            bm = bmesh.new()
            matrix = Matrix.Translation((0, y * 0.001, z * 0.001)) @ Matrix.Rotation(
                tau / 4, 4, "Y"
            )
            bmesh.ops.create_cone(
                bm,
                cap_ends=True,
                segments=64,
                radius1=0.003,
                radius2=0.003,
                depth=2 * half * 0.001,
                matrix=matrix,
            )
            bm.to_mesh(mesh)
            bm.free()
            part(obj, "Shaft seat", mesh, "catch_rail")

    for item, obj in zip(replay["objects"], objects, strict=True):
        if obj is None:
            continue
        name, body, size = item["name"], item["body"], tuple(item["size"])
        if name in ("post_-204", "post_204"):
            tunnels = [(y - 110, 48) for y in (66, 80, 146, 160)]
            stock(obj, 100, -12, "gunmetal", True)
            cap = stock(obj, 24, 50, "trim_foot")
            cut(obj, front=[(0, -65.4, -36, 4.35)])
            wells = [(0, y - 110, 62, 4.4) for y in (54, 92, 133, 168)]
            cut(cap, 11, tunnels, wells, [(0, -65.4, 49, 4.35)])
            for y, z in tunnels:
                bushing(obj, y, z, 11, True)
        elif body == "front_guide" and size == (0.0095, 0.0007, 0.0505):
            cut(obj, front=[(0, -0.7, z, 4.35) for z in (-44, 41)], trim=True)
        elif body in ("cart", "driver") and size == (0.025, 0.023, 0.012):
            tunnels = [(-4, 0), (10, 0)]
            wells = [(x, y, 12, 3.6) for x in (-19, 19) for y in (-14, 14)]
            front = [(x, -23, 0, 4.2) for x in (-18, 18)] if body == "cart" else []
            cut(obj, 25, tunnels, wells, front)
            for y, z in tunnels:
                bushing(obj, y, z, 25)
        elif name == "rail_collar":
            tunnels = [(-4, 0), (10, 0)]
            cut(obj, 5, tunnels)
            for y, z in tunnels:
                bushing(obj, y, z, 5)
        elif item["kind"] == "cylinder" and (
            (body == "cart" and round(size[0] * 1e6) in (3000, 1290))
            or (body == "front_guide" and round(size[0] * 1e6) in (3300, 1419))
        ):
            # Recessed drives replace only the corresponding painted screw discs.
            obj.hide_render = True


def bench_surround():
    """Match the render-only panels in lab.core.frame_workbench for the low camera."""
    for axis in (0, 1):
        for side in (-1, 1):
            for distance, span, z, thickness, height, finish_name, offsets in (
                (1.235, 2.48, 0.42, 0.016, 0.86, "backdrop", (0.0,)),
                (1.214, 2.44, 0.023, 0.026, 0.046, "anodized", (0.0,)),
                (1.213, 2.44, 0.047, 0.029, 0.004, "steel", (0.0,)),
                (1.226, 0.003, 0.45, 0.003, 0.8, "seam", (-0.9, -0.3, 0.3, 0.9)),
            ):
                size = [span / 2, span / 2, height / 2]
                size[axis] = thickness / 2
                for offset in offsets:
                    pos = [offset, offset, z]
                    pos[axis] = side * distance
                    obj = geometry(
                        {"name": "Panel", "kind": "box", "size": size, "material": finish_name}
                    )
                    obj.location = pos


def lab_camera(scene, view, cameras):
    """Reproduce MuJoCo's right-handed camera pose and vertical field of view."""
    name = LAB_CAMERAS[view]
    if cameras is not None:
        spec = cameras[name]
        pos, fovy = spec["pos"], spec["fovy"]
        mat = spec["mat"]
        orientation = Matrix((mat[:3], mat[3:6], mat[6:9]))
    else:
        # Older export_lab.py files predate camera metadata. Match their MJCF xyaxes.
        pos, x, y, fovy = {
            "top": ((0, -0.29, 0.82), (1, 0, 0), (0, 0.943, 0.333), 32),
            "side": ((0.69, -0.23, 0.265), (0.316, 0.949, 0), (-0.28, 0.094, 0.955), 38),
            "detail": ((0.36, -0.66, 0.52), (0.878, 0.479, 0), (-0.27, 0.49, 0.83), 35),
        }[name]
        right = Vector(x).normalized()
        back = right.cross(Vector(y)).normalized()
        orientation = Matrix((right, back.cross(right), back)).transposed()
    scene.camera.location = pos
    scene.camera.rotation_euler = orientation.to_euler()
    camera = scene.camera.data
    camera.dof.use_dof = False
    camera.sensor_fit = "VERTICAL"
    camera.lens = camera.sensor_height / (2 * tan(radians(fovy) / 2))
    camera.clip_start = 0.002
    scene.render.resolution_y = scene.render.resolution_x
    scene.render.image_settings.color_mode = "RGB"
    if name == "side":
        bench_surround()


def studio(samples, width, fps, task, view="studio", *, load_rig=False, dock_window=False):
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
        arm_view(scene, task, detail=view == "detail", load_rig=load_rig, dock_window=dock_window)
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


def ledge_grip(objects, specs):
    """Handle and jaw finishes in object-local metres. Leave supplier meshes intact."""
    for obj, spec in zip(objects, specs, strict=True):
        if obj is None:
            continue
        plug = spec["name"] == "handle" and spec["body"] in ("plug", "rotor")
        pad = spec.get("mesh") == "finger_graphite"
        alloy = spec.get("mesh") == "finger_alloy"
        if not (plug or pad or alloy):
            continue
        if plug:
            edge = obj.modifiers[0]
            edge.width = 0.00225
            edge.segments = 8
            obj.modifiers.new("Flat lands", "WEIGHTED_NORMAL").keep_sharp = True
            mat = material("trim_grip", lab=True).copy()
        else:
            mat = obj.active_material.copy()
        obj.material_slots[0].link = "OBJECT"
        obj.material_slots[0].material = mat
        molded_finish(mat.node_tree, plug, pad)


def molded_finish(tree, plug, pad):
    """Fixed molded finish using only the supplied mesh frame."""
    bsdf = tree.nodes["Principled BSDF"]

    def node(kind):
        return tree.nodes.new("ShaderNode" + kind)

    def connect(output, input_):
        if isinstance(output, (int, tuple, float)):
            input_.default_value = output
        else:
            tree.links.new(output, input_)

    def math(op, x, y=0):
        n = node("Math")
        n.operation = op
        connect(x, n.inputs[0])
        connect(y, n.inputs[1])
        return n.outputs[0]

    def mix(a, b, mask):
        n = node("MixRGB")
        connect(mask, n.inputs[0])
        connect(a, n.inputs[1])
        connect(b, n.inputs[2])
        return n.outputs[0]

    def noise(freq):
        n = node("TexNoise")
        n.inputs["Scale"].default_value = freq
        n.inputs["Detail"].default_value = 2.3
        connect(pos, n.inputs["Vector"])
        return n.outputs["Fac"]

    def bump(signal, distance, previous=None):
        n = node("Bump")
        n.inputs["Strength"].default_value = 0.60
        n.inputs["Distance"].default_value = distance
        connect(signal, n.inputs["Height"])
        if previous is not None:
            connect(previous, n.inputs["Normal"])
        return n.outputs["Normal"]

    pos = node("TexCoord").outputs["Object"]
    sep = node("SeparateXYZ")
    connect(pos, sep.inputs[0])
    x, y, z = sep.outputs
    if plug:
        # Fine-grained flame-orange polymer with a shallow split line below the cap.
        split = math("ABSOLUTE", math("SUBTRACT", z, 0.0138))
        groove = math("MAXIMUM", 0, math("SUBTRACT", 1, math("MULTIPLY", split, 2400)))
        fleck = noise(710)
        colour = mix((0.74, 0.124, 0.006, 1), (0.90, 0.195, 0.015, 1), noise(604))
        connect(mix(colour, (0.29, 0.048, 0.005, 1), groove), bsdf.inputs["Base Color"])

        # Tooling line around the inset molded top, represented in normals only.
        dx = math("MAXIMUM", 0, math("SUBTRACT", math("ABSOLUTE", x), 0.007))
        dy = math("MAXIMUM", 0, math("SUBTRACT", math("ABSOLUTE", y), 0.011))
        radius = math("SQRT", math("ADD", math("MULTIPLY", dx, dx), math("MULTIPLY", dy, dy)))
        border = math("SUBTRACT", radius, 0.0033)
        # A shallow radius between the polished top rim and pebbled center.
        t = math("MULTIPLY", math("ADD", border, 0.00040), 1250)
        relief = math("MINIMUM", 1, math("MAXIMUM", t, 0))
        # A deeper matte grain on the inset and a burnished rim where the finish frequently rubs.
        rough = math("ADD", 0.35, math("MULTIPLY", noise(158), 0.18))
        gloss = math("MULTIPLY", 0.15, math("SUBTRACT", 1, relief))
        connect(math("ADD", rough, gloss), bsdf.inputs["Roughness"])
        normal = bump(fleck, 0.00015)
        normal = bump(relief, 0.00053, normal)
        normal = bump(math("SUBTRACT", 1, groove), 0.00020, normal)
        connect(normal, bsdf.inputs["Normal"])
        connect(math("MULTIPLY", 0.070, relief), bsdf.inputs["Coat Weight"])
        bsdf.inputs["Coat Roughness"].default_value = 0.37
        bsdf.inputs["IOR"].default_value = 1.475
    elif pad:
        # Align micro-ribs to the pad height in the original compiled mesh frame.
        h = math("ADD", math("MULTIPLY", y, 0.967), math("MULTIPLY", z, 0.254))
        rib = math("SINE", math("MULTIPLY", h, tau / 0.00245))
        groove = math("MAXIMUM", 0, math("MULTIPLY", math("SUBTRACT", rib, 0.4), 1.667))
        colour = mix((0.022, 0.028, 0.030, 1), (0.072, 0.081, 0.090, 1), noise(600))
        connect(mix(colour, (0.007, 0.008, 0.009, 1), groove), bsdf.inputs["Base Color"])
        connect(math("ADD", 0.43, math("MULTIPLY", noise(265), 0.19)), bsdf.inputs["Roughness"])
        normal = bump(noise(1290), 0.00010)
        normal = bump(math("SUBTRACT", 1, groove), 0.00029, normal)
        connect(normal, bsdf.inputs["Normal"])
        bsdf.inputs["Coat Weight"].default_value = 0
        bsdf.inputs["Metallic"].default_value = 0
    else:
        connect(math("ADD", 0.23, math("MULTIPLY", noise(162), 0.20)), bsdf.inputs["Roughness"])
        line = node("VectorMath")
        line.operation = "MULTIPLY"
        connect(pos, line.inputs[0])
        line.inputs[1].default_value = (75, 85, 1800)
        scratch = node("TexNoise")
        scratch.inputs["Scale"].default_value = 1
        connect(line.outputs[0], scratch.inputs["Vector"])
        bsdf.inputs["Metallic"].default_value = 0.84
        normal = bump(scratch.outputs["Fac"], 0.000015)
        edge = node("Bevel")
        edge.inputs["Radius"].default_value = 0.00027
        edge.samples = 4
        connect(normal, edge.inputs["Normal"])
        connect(edge.outputs["Normal"], bsdf.inputs["Normal"])


def turned(obj, profile, finishes):
    """Sweep local (radius mm, z mm, finish id) over 360° within the collision envelope."""
    segments = 256
    coords, faces, slots = [], [], []
    for row, (radius, z, slot) in enumerate(profile):
        for i in range(segments):
            theta = tau * i / segments
            coords.append((radius * 0.001 * cos(theta), radius * 0.001 * sin(theta), z * 0.001))
            if row:
                b = (row - 1) * segments
                a = b + i
                c = b + (i + 1) % segments
                faces.append((a, c, c + segments, a + segments))
                slots.append(slot)
    faces.append(tuple(reversed(range(segments))))
    slots.append(profile[0][2])
    faces.append(tuple(range(len(coords) - segments, len(coords))))
    slots.append(profile[-1][2])
    mesh = bpy.data.meshes.new("Turned " + obj.name)
    mesh.from_pydata(coords, [], faces)
    mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
    mesh.set_sharp_from_angle(angle=radians(27))
    for finish in finishes:
        mesh.materials.append(finish)
    mesh.polygons.foreach_set("material_index", slots)
    obj.modifiers.clear()
    obj.data = mesh


def marked_oxide():
    """Concentric turning grain on a satin anodized rotor."""
    mat = material("case", lab=True).copy()
    tree = mat.node_tree

    def node(kind):
        return tree.nodes.new("ShaderNode" + kind)

    bsdf = tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.014, 0.029, 0.048, 1)
    bsdf.inputs["Metallic"].default_value = 0.71
    bsdf.inputs["Coat Weight"].default_value = 0.055
    space = node("TexCoord").outputs["Object"]
    xy = node("VectorMath")
    xy.operation = "MULTIPLY"
    xy.inputs[1].default_value = (1, 1, 0)
    tree.links.new(space, xy.inputs[0])
    radius = node("VectorMath")
    radius.operation = "LENGTH"
    tree.links.new(xy.outputs[0], radius.inputs[0])
    noise = node("TexNoise")
    noise.noise_dimensions = "1D"
    noise.inputs["Scale"].default_value = 1450
    noise.inputs["Detail"].default_value = 2.2
    tree.links.new(radius.outputs["Value"], noise.inputs["W"])
    bump = node("Bump")
    bump.inputs["Strength"].default_value = 0.32
    bump.inputs["Distance"].default_value = 0.000018
    tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    rough = node("MapRange")
    rough.inputs["To Min"].default_value = 0.32
    rough.inputs["To Max"].default_value = 0.44
    tree.links.new(noise.outputs["Fac"], rough.inputs["Value"])
    tree.links.new(rough.outputs[0], bsdf.inputs["Roughness"])
    tangent = node("VectorTransform")
    tangent.vector_type = "VECTOR"
    tangent.convert_from = "OBJECT"
    tangent.convert_to = "WORLD"
    tree.links.new(xy.outputs[0], tangent.inputs["Vector"])
    tree.links.new(tangent.outputs[0], bsdf.inputs["Tangent"])
    anisotropy = bsdf.inputs.get("Anisotropic") or bsdf.inputs["Anisotropic IOR Level"]
    anisotropy.default_value = 0.44
    return mat


def flywheel_optics(scene, replay, objects, view):
    """Apply the flywheel finish to the recorded camera and component poses."""
    if view not in ("top", "side"):
        raise ValueError("Flywheel requires the top or side camera")
    # Move the key light clear of the pointer's reflected sight line.
    key = scene.objects["Window"]
    aim(key, (-0.55, -0.60, 0.84), (0, 0.11, 0.302))
    key.data.size, key.data.size_y, key.data.energy = 0.39, 0.60, 26
    if view == "top":
        bench_surround()
    pos = Vector(replay["cameras"][view]["pos"])
    axes = Matrix([replay["cameras"][view]["mat"][i : i + 3] for i in [0, 3, 6]])
    dof = scene.camera.data.dof
    dof.focus_distance = (pos - Vector((0, 0.15, 0.105))).dot(axes.col[2])
    dof.aperture_fstop = 8
    dof.aperture_blades = 9
    dof.use_dof = True
    ledge_grip(objects, replay["objects"])
    nickel = material("catch_rail", lab=True)
    enamel = material("case", lab=True)
    dark = material("graphite", lab=True)
    rubber = material("rubber", lab=True)
    oxide = marked_oxide()
    # Low-sheen ground on the stationary printed scale prevents a reflected
    # softbox from washing out the 1 mm marks at oblique angles.
    ground = material("rubber", lab=True).copy()
    g = ground.node_tree.nodes["Principled BSDF"]
    g.inputs["Base Color"].default_value = (0.013, 0.018, 0.024, 1)
    g.inputs["Specular IOR Level"].default_value = 0.18
    g.inputs["Coat Weight"].default_value = 0
    # A thin keyline down the exact center of the teal registration stripe.
    index = material("ivory", lab=True).copy()
    nodes = index.node_tree.nodes
    link = index.node_tree.links.new
    g = nodes["Principled BSDF"]
    g.inputs["Specular IOR Level"].default_value = 0.18
    g.inputs["Coat Weight"].default_value = 0
    y = nodes.new("ShaderNodeSeparateXYZ")
    link(nodes.new("ShaderNodeTexCoord").outputs["Object"], y.inputs[0])
    dist = nodes.new("ShaderNodeMath")
    dist.operation = "ABSOLUTE"
    link(y.outputs["Y"], dist.inputs[0])
    line = nodes.new("ShaderNodeMapRange")
    line.inputs["From Min"].default_value = 0.00050
    line.inputs["From Max"].default_value = 0.00065
    link(dist.outputs[0], line.inputs["Value"])
    mix = nodes.new("ShaderNodeMixRGB")
    mix.inputs[1].default_value = (0.003, 0.045, 0.052, 1)
    mix.inputs[2].default_value = (0.001, 0.51, 0.445, 1)
    link(line.outputs[0], mix.inputs[0])
    link(mix.outputs[0], g.inputs["Base Color"])

    for obj, spec in zip(objects, replay["objects"], strict=True):
        if obj is None:
            continue
        name = spec["name"]
        if name == "table":
            obj.material_slots[0].link = "OBJECT"
            obj.material_slots[0].material = material("trim_bench", lab=True)
        if spec["body"] == "stand":
            if name == "foot":
                turned(
                    obj, [(108.5, -4, 0), (110, -2.5, 0), (110, 2.4, 0), (108.4, 4, 0)], [rubber]
                )
            if name == "drum":
                turned(
                    obj,
                    [
                        (103, -37, 0),
                        (104, -36, 0),
                        (104, -28, 0),
                        (103.5, -27.5, 1),
                        (103.5, -26.5, 1),
                        (104, -26, 1),
                        (104, 29, 0),
                        (103.5, 29.5, 1),
                        (103.5, 31, 1),
                        (104, 31.5, 1),
                        (104, 36, 0),
                        (103, 37, 0),
                    ],
                    [enamel, dark],
                )
            if name == "flange":
                turned(
                    obj, [(108.4, -2, 0), (109, -1.4, 0), (109, 1.4, 0), (108.4, 2, 0)], [nickel]
                )
            if name == "scale":
                turned(
                    obj,
                    [
                        (108.5, -3, 0),
                        (109, -2.5, 0),
                        (109, 2, 0),
                        (108, 3, 1),
                        (107.5, 3, 1),
                        (107.3, 3, 0),
                    ],
                    [ground, nickel],
                )
            if name == "index":
                obj.material_slots[0].link = "OBJECT"
                obj.material_slots[0].material = index
            if name.startswith("tick"):
                obj.material_slots[0].link = "OBJECT"
                obj.material_slots[0].material = material("socket_land", lab=True)
        if spec["body"] == "rotor":
            if name == "rim":
                turned(
                    obj,
                    [
                        (89.4, -5, 0),
                        (90, -4.4, 0),
                        (90, -2, 0),
                        (89.6, -1.65, 1),
                        (89.6, -0.65, 1),
                        (90, -0.3, 0),
                        (90, 4.35, 0),
                        (89.35, 5, 0),
                    ],
                    [nickel, dark],
                )
            if name == "disk":
                turned(
                    obj,
                    [
                        (89, -1, 0),
                        (89, 0.6, 0),
                        (88.6, 1, 1),
                        (87.9, 1, 1),
                        (85, 1, 0),
                        (84.6, 0.79, 2),
                        (84.3, 0.79, 2),
                        (83.9, 1, 2),
                        (45, 1, 0),
                        (44.55, 0.7, 2),
                        (44, 0.70, 2),
                        (43.55, 1, 1),
                        (39.5, 1, 0),
                        (39.2, 0.82, 2),
                        (38.9, 1, 2),
                        (25.7, 1, 0),
                        (25.35, 0.8, 2),
                        (25.05, 1, 1),
                        (24.4, 1, 1),
                    ],
                    [oxide, nickel, dark],
                )
            if name == "hub":
                turned(
                    obj,
                    [
                        (22.5, -8.5, 0),
                        (23, -8, 0),
                        (23, -6, 0),
                        (22.55, -5.55, 1),
                        (22.55, -4.3, 1),
                        (23, -3.85, 0),
                        (23, 7.8, 0),
                        (22.3, 8.5, 0),
                    ],
                    [nickel, dark],
                )


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frame")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument(
        "--view",
        choices=("studio", "arms", "detail", *LAB_CAMERAS),
        default="studio",
        help="Studio, arms, detail or square Lab RGB (inspection matches MuJoCo detail)",
    )
    parser.add_argument(
        "--device", default="CPU", choices=("CPU", "METAL", "CUDA", "OPTIX", "HIP", "ONEAPI")
    )
    args = parser.parse_args(argv)
    with args.source.open(encoding="utf-8") as file:
        replay = json.load(file)
    if replay.get("hardware") in BAYONET_HARDWARE:
        replay = bayonet_optical_scene(replay)
    machined = uses_machined_rail(replay)
    frames = replay["frames"]
    task = replay.get("task", "marble-maze")
    if task not in ("linked-mazes", "marble-maze", "balance", "four-marbles", "lab"):
        parser.error(f"Unsupported task {task!r}")
    if args.view in LAB_CAMERAS and task != "lab":
        parser.error(f"{args.view} is only available for Lab tasks")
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
    trim = task == "lab" and any(o["material"] == "trim_case" for o in replay["objects"])
    keyhole = task == "lab" and any(o["material"] == "key_roof" for o in replay["objects"])
    catch = task == "lab" and any(o["material"] == "catch_cup" for o in replay["objects"])
    load_rig = (
        catch
        or keyhole
        or trim
        or (task == "lab" and any(o["material"] == "load_scale" for o in replay["objects"]))
    )
    window = catch and replay.get("lighting") == "dock-window-v1"
    scene = studio(
        args.samples,
        args.width,
        replay["fps"],
        task,
        args.view,
        load_rig=load_rig,
        dock_window=window,
    )
    if catch and not window:
        # A long source gives the rail a continuous highlight. Keep both
        # reflections fixed in the world as the carriage travels past them.
        center = (0, -0.065, 0.025)
        softbox("Rail strip", (-0.08, -0.48, 0.16), (0.65, 0.043), 0.72, (1, 0.93, 0.82), center)
        softbox("Edge fill", (0.42, 0.18, 0.19), (0.11, 0.36), 0.8, (0.85, 0.95, 1), center)
    if catch and args.view != "side":
        bench_surround()
    if keyhole:
        # Low, fixed light sources reach underneath the roof in every view.
        center = (0, 0.066, 0.04)
        softbox("Front strip", (-0.24, -0.56, 0.105), (0.47, 0.048), 0.55, (1, 0.91, 0.8), center)
        softbox("Side strip", (0.48, 0.03, 0.095), (0.28, 0.065), 0.32, (0.84, 0.93, 1), center)
        softbox("Upright", (0.009, -0.56, 0.08), (0.026, 0.2), 0.075, (0.96, 0.98, 1), center)
        if args.view != "side":
            bench_surround()
    if trim:
        # A low strip catches the two nickel supports at the point of contact.
        softbox("Reflector", (0.31, -0.61, 0.17), (0.65, 0.06), 1.65, (1, 0.89, 0.76), (0, 0, 0.04))
        if args.view in ("top", "inspection"):
            bench_surround()
    if task == "lab" and any(o["material"] == "socket_plate" for o in replay["objects"]):
        # Low, warm bounce across the underside without shining into the bore.
        softbox(
            "Bench bounce", (0.71, 0.23, 0.11), (0.54, 0.12), 1.6, (1, 0.85, 0.66), (0, 0, 0.06)
        )
        # Both inspection cameras are horizontal on this rig. Use the same
        # panel reflections in all three views. lab_camera handles the side.
        if args.view in ("top", "inspection"):
            bench_surround()
    if task == "balance":
        printed_scales(replay.get("prints", {}))
    if args.view in LAB_CAMERAS:
        lab_camera(scene, args.view, replay.get("cameras"))
        if replay.get("lens") == "bayonet-lens-v1":
            if replay.get("hardware") != "bayonet-molded-v1" or args.view not in ("top", "side"):
                raise ValueError("The Bayonet lens requires a molded top or side view")
            if args.view == "top":
                bench_surround()
            # Project the fixed work point (0, 150, 117) mm on each optical axis.
            dof = scene.camera.data.dof
            dof.focus_distance = 0.5083 if args.view == "top" else 0.5618
            dof.aperture_fstop = 7.1
            dof.aperture_blades = 9
            dof.use_dof = True
        elif replay.get("lens") == "rail-lens-v1":
            if not window or args.view not in ("top", "side"):
                raise ValueError("The fixed rail lens requires a top or side window view")
            # Keep focus fixed in world space, including during the earlier exposure.
            dof = scene.camera.data.dof
            dof.focus_distance = 0.827 if args.view == "side" else 0.832
            dof.aperture_fstop = 3.2
            dof.aperture_blades = 9
            dof.use_dof = True
    elif args.view != "studio" or task == "four-marbles":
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
    bridge = task == "lab" and any(o["material"] == "bridge_alloy" for o in replay["objects"])
    for item in replay["objects"]:
        if item["rgba"][3] == 0:
            objects.append(None)
            continue
        if bridge:
            item = bridge_finish(item)
        if (
            catch
            and item["body"] in ("carriage", "guides", "damper", "second_damper")
            and item["material"] == "steel"
            and item["kind"] == "cylinder"
        ):
            item = {**item, "socket": True}
        if (
            trim
            and item["body"] == "carrier"
            and item["kind"] == "cylinder"
            and item["material"] == "steel"
        ):
            # Recess the drive inside the four measured flush cap envelopes.
            item = {**item, "socket": True}
        if load_rig and item["kind"] == "plane" and item["material"] == "oak":
            item = {**item, "material": "trim_bench" if trim or keyhole or catch else "load_bench"}
        objects.append(geometry(item, prototypes=prototypes, lab=task == "lab"))
    if task == "lab":
        join_fixture_faces(replay, objects)
        join_bayonet_pedestal(replay, objects)
        if replay.get("hardware") == "bayonet-molded-v1":
            ledge_grip(objects, replay["objects"])
        if replay.get("hardware") == "flywheel-v1":
            flywheel_optics(scene, replay, objects, args.view)
        if machined:
            machine_rail(replay, objects)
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
