"""Reconstruct the ZSL workshop beam balance from its dimensioned fabrication drawings.

Only the asset author needs Shapely 2.1. The result is a standalone, editable MJCF
model with closed meshes in SI units. See tasks/balance/assets/README.md for sources.
"""

from math import cos, pi, sin, sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

from shapely import Point, Polygon, box, constrained_delaunay_triangles
from shapely.geometry.polygon import orient

OUTPUT = Path(__file__).resolve().parents[1] / "tasks/balance/assets/workshop.xml"


def numbers(values):
    return " ".join(f"{n:.9g}" for n in values)


def mesh(parent, name, vertices, faces):
    ET.SubElement(
        parent,
        "mesh",
        name=name,
        inertia="exact",
        scale=".001 .001 .001",
        vertex=numbers(n for v in vertices for n in v),
        face=numbers(n for f in faces for n in f),
    )


def extrude(parent, name, profile, thickness):
    """Extrude a drilled, counterclockwise XZ profile along Y. All inputs in mm."""
    shape = orient(profile, sign=1)
    vertices, faces, ids = [], [], {}

    def idx(p, side):
        xyz = (*p[:1], side * thickness / 2, p[1])
        if xyz not in ids:
            ids[xyz] = len(vertices)
            vertices.append(xyz)
        return ids[xyz]

    for triangle in constrained_delaunay_triangles(shape).geoms:
        a, b, c, _ = orient(triangle, sign=1).exterior.coords
        faces.extend(((idx(a, -1), idx(b, -1), idx(c, -1)), (idx(a, 1), idx(c, 1), idx(b, 1))))
    for loop in [shape.exterior, *shape.interiors]:
        for u, v in zip(loop.coords[:-1], loop.coords[1:], strict=True):
            a, b, c, d = idx(u, -1), idx(u, 1), idx(v, 1), idx(v, -1)
            faces.extend(((a, b, c), (a, c, d)))
    mesh(parent, name, vertices, faces)


def bowl(parent):
    # Section B-B. Outside spherical radius 39, opening radius 35, flange radius 41.
    # Sheet thickness is estimated at 1 mm. The small wire holes are omitted.
    edge = sqrt(39**2 - 35**2)
    outer = [(r, edge - sqrt(39**2 - r**2)) for r in range(36)]
    profile = [*outer, (41, 0), (41, 1), *((r, z + 1) for r, z in reversed(outer))]
    vertices, faces = [], []
    slices = 48
    for radius, z in profile:
        if radius == 0:
            vertices.append((0, 0, z))
        else:
            for i in range(slices):
                angle = 2 * pi * i / slices
                vertices.append((radius * cos(angle), radius * sin(angle), z))
    for i in range(slices):
        j = (i + 1) % slices
        faces.append((0, 1 + j, 1 + i))
        for ring in range(len(profile) - 3):
            a = 1 + slices * ring
            b = a + slices
            faces.extend(((a + i, a + j, b + j), (a + i, b + j, b + i)))
        faces.append((b + i, b + j, len(vertices) - 1))
    mesh(parent, "pan_shell", vertices, faces)


def build():
    root = ET.fromstring("""
    <mujoco model="Workshop beam balance">
      <compiler angle="radian" autolimits="true"/>
      <option timestep=".001" gravity="0 0 -9.81" integrator="implicitfast"/>
      <visual>
        <global offwidth="1280" offheight="720"/>
        <quality offsamples="4" shadowsize="4096"/>
        <map shadowclip="1.25"/>
        <headlight diffuse=".17 .17 .175" ambient=".36 .36 .38" specular=".18 .18 .18"/>
      </visual>
      <default><geom contype="0" conaffinity="0"/></default>
      <asset>
        <material name="walnut" rgba=".55 .285 .12 1" specular=".18"/>
        <material name="gunmetal" rgba=".18 .24 .29 1" specular=".35"/>
        <material name="copper" rgba=".82 .405 .185 1" specular=".5"/>
      </asset>
      <worldbody>
        <light type="directional" pos="-.3 -.6 .8" dir=".3 .6 -.8" diffuse=".52 .49 .42"/>
        <light type="directional" pos=".4 -.2 .6" dir="-.4 .2 -.6" diffuse=".25 .28 .33"
               castshadow="false"/>
        <camera name="bench" pos=".17 -.63 .35" xyaxes=".965 .26 0 -.095 .35 .93" fovy="27"/>
        <geom type="plane" size="0 0 .01" rgba=".72 .70 .67 1"/>
        <body name="standard">
          <geom name="foot" type="box" size=".04 .04 .005" pos="0 0 .005" material="gunmetal"/>
          <geom name="column" type="mesh" mesh="upright" pos="0 0 .01" material="gunmetal"/>
        </body>
        <body name="yoke" pos="0 0 .155">
          <joint name="fulcrum" type="hinge" axis="0 1 0" damping=".004" range="-.314159 .314159"/>
          <geom name="knife" type="box" size=".0015 .014 .0025" pos="0 0 .0025"
                material="gunmetal" density="7800"/>
        </body>
      </worldbody>
    </mujoco>""")
    asset = root.find("asset")
    # Parts 1, 4 and 5. The end holes are 13 mm from the tips of the beam.
    arc = (
        Point(0, -12.5)
        .buffer(70, quad_segs=24)
        .difference(Point(0, -12.5).buffer(45, quad_segs=24))
    )
    profile = box(-150, -12.5, 150, 12.5).union(arc.intersection(box(-71, -83, 71, -12.5)))
    for x in (-137, 137):
        profile = profile.difference(Point(x, -0.5).buffer(3, quad_segs=8))
    extrude(asset, "cheek", profile, 5)
    column = Polygon(
        [
            (-40, 0),
            (40, 0),
            (40, 30),
            (15, 150),
            (5, 150),
            (0, 145),
            (-5, 150),
            (-15, 150),
            (-40, 30),
        ]
    )
    extrude(asset, "upright", column.difference(Point(0, 39).buffer(15, quad_segs=16)), 10)
    bowl(asset)
    beam = root.find(".//body[@name='yoke']")
    for label, sign in (("left", -1), ("right", 1)):
        ET.SubElement(
            beam,
            "geom",
            name=f"plate_{label}",
            type="mesh",
            mesh="cheek",
            material="walnut",
            density="650",
            pos=numbers([0, sign * 0.0085, 0]),
        )
        ET.SubElement(
            beam,
            "geom",
            name=f"spacer_{label}",
            type="box",
            size=".0125 .006 .0125",
            pos=numbers([sign * 0.137, 0, 0]),
            density="650",
            material="walnut",
        )
        ET.SubElement(
            beam,
            "geom",
            name=f"pin_{label}",
            type="cylinder",
            size=".003 .013",
            euler="1.570796327 0 0",
            pos=numbers([sign * 0.137, 0, -0.0005]),
            density="7800",
            material="gunmetal",
        )
        pan = ET.SubElement(
            beam, "body", name=f"pan_{label}", pos=numbers([sign * 0.137, 0, -0.0005])
        )
        ET.SubElement(
            pan, "joint", name=f"swing_{label}", type="hinge", axis="0 1 0", damping=".0005"
        )
        ET.SubElement(
            pan,
            "geom",
            type="mesh",
            mesh="pan_shell",
            material="copper",
            pos="0 0 -.075",
            density="8960",
        )
        for i in range(3):
            a = i * 2 * pi / 3
            ET.SubElement(
                pan,
                "geom",
                type="capsule",
                size=".00045",
                material="gunmetal",
                fromto=numbers([0, 0, 0, 0.038 * cos(a), 0.038 * sin(a), -0.075]),
                density="1800",
            )
        ET.SubElement(
            pan,
            "geom",
            name=f"load_{label}",
            type="cylinder",
            size=".011 .007",
            pos="0 0 -.086",
            mass=".05",
            material="gunmetal",
        )
    ET.indent(root, space="  ")
    OUTPUT.write_text(ET.tostring(root, encoding="unicode") + "\n")


if __name__ == "__main__":
    build()
