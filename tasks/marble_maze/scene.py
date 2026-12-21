"""MuJoCo tray with a through-hole, a free marble and two side handles."""

import xml.etree.ElementTree as ET
from math import cos, sin, tau

from .layout import GOAL, PITCH, START, N, xy

RADIUS = 0.006
PIT_HALF = 0.012
WALL_HEIGHT = 0.015
WALL = 0.003
SLOT_WIDTH = 0.018
HALF_SPAN = 0.145
_HALF = N * PITCH / 2
_COVER_CELLS = {"simple": (2, 1), "partial": (2, 2), "medium": (3, 3)}
_MATERIALS = {
    "deck": (".86 .816 .70", 0.04),
    "dot": (".62 .576 .47", 0.03),
    "ink": (".075 .13 .196", 0.24),
    "slate": (".135 .22 .305", 0.2),
    "teal": (".024 .67 .65", 0.36),
    "brass": (".92 .66 .28", 0.7),
    "steel": (".63 .726 .765", 0.64),
    "rubber": (".043 .067 .085", 0.1),
    "goal": (".02 .70 .34", 0.15),
    "warning": (".96 .18 .085", 0.14),
    "enamel": ("1 .255 .018", 0.86),
}


def _vec(values):
    return " ".join(f"{n:.9g}" for n in values)


def _geom(body, kind, pos, size, material, *, solid=False, **attrs):
    # The moving tray has a specified inertia. Decorative geometry carries no mass.
    ET.SubElement(
        body,
        "geom",
        type=kind,
        pos=_vec(pos),
        size=_vec(size),
        material=material,
        mass="0",
        contype="1" if solid else "0",
        conaffinity="2" if solid else "0",
        **attrs,
    )


def _stand(world):
    # Matte studio wall and a satin wood worktop, both outside the collision mesh.
    for pos, size, material in (
        ("0 .78 .35", "1.5 .02 1.1", "backdrop"),
        ("0 0 -.082", "1.5 .7 .022", "oak"),
    ):
        ET.SubElement(
            world,
            "geom",
            type="box",
            size=size,
            pos=pos,
            material=material,
            contype="0",
            conaffinity="0",
        )
    for x in (-0.68, -0.32, 0.32, 0.68):
        ET.SubElement(
            world,
            "geom",
            type="box",
            size=".002 .003 1",
            pos=f"{x} .754 .4",
            material="seam",
            contype="0",
            conaffinity="0",
        )
    for sign in (-1, 1):
        x = sign * 0.1115
        _geom(world, "box", (x, 0, -0.013), (0.005, 0.112, 0.005), "slate")
        for y in (-0.097, 0.097):
            _geom(world, "cylinder", (x, y, -0.036), (0.006, 0.018), "steel")
            _geom(world, "cylinder", (x, y, -0.021), (0.008, 0.003), "ink")
            _geom(world, "cylinder", (x, y, -0.055), (0.009, 0.004), "rubber")
            _geom(world, "cylinder", (x, y, -0.051), (0.009, 0.001), "teal")


def _perforated_deck(tray, pit):
    # Four rectangles share edges at z=0. The central square is open all the way through.
    x, y = xy(pit)
    h, p = _HALF + WALL / 2, PIT_HALF
    slabs = (
        (-h, x - p, -h, h),
        (x + p, h, -h, h),
        (x - p, x + p, -h, y - p),
        (x - p, x + p, y + p, h),
    )
    for i, (x0, x1, y0, y1) in enumerate(slabs):
        _geom(
            tray,
            "box",
            ((x0 + x1) / 2, (y0 + y1) / 2, -0.004),
            ((x1 - x0) / 2, (y1 - y0) / 2, 0.004),
            "deck",
            solid=True,
            name=f"deck_{i}",
        )
    for sign in (-1, 1):
        for border, material, width in ((0.0015, "warning", 0.0008), (0, "ink", 0.00065)):
            offset = sign * (p + width + border)
            _geom(tray, "box", (x + offset, y, 0.000075), (width, p + border, 0.000075), material)
            _geom(
                tray,
                "box",
                (x, y + offset, 0.000075),
                (p + border + 2 * width, width, 0.000075),
                material,
            )


def _runoff_deck(tray, turns):
    from .runoff import apertures, slabs

    holes = list(apertures(turns))
    for i, (a, b, c, d) in enumerate(slabs(holes, _HALF + WALL / 2)):
        _geom(
            tray,
            "box",
            ((a + c) / 2, (b + d) / 2, -0.004),
            ((c - a) / 2, (d - b) / 2, 0.004),
            "deck",
            solid=True,
            name=f"deck_{i}",
        )
    for a, b, c, d in holes:
        x, y = (a + c) / 2, (b + d) / 2
        w, h = (c - a) / 2, (d - b) / 2
        for sign in (-1, 1):
            _geom(
                tray,
                "box",
                (x + sign * (w + 0.0009), y, 0.00008),
                (0.0007, h + 0.0016, 0.00008),
                "warning",
            )
            _geom(
                tray, "box", (x, y + sign * (h + 0.0009), 0.00008), (w, 0.0007, 0.00008), "warning"
            )


def _deck(tray, pit, runoff=()):
    if runoff:
        _runoff_deck(tray, runoff)
    elif pit is None:
        h = _HALF + WALL / 2
        _geom(tray, "box", (0, 0, -0.004), (h, h, 0.004), "deck", solid=True, name="deck_0")
    else:
        _perforated_deck(tray, pit)
    unmarked = {START, GOAL, pit} | {past for _, past in runoff}
    for i in range(N):
        for j in range(N):
            if (i, j) not in unmarked:
                _geom(tray, "cylinder", (*xy((i, j)), 0.00006), (0.00085, 0.00006), "dot")
    for i, (size, material) in enumerate(((0.0109, "ink"), (0.009, "goal"), (0.0022, "deck"))):
        _geom(
            tray,
            "cylinder",
            (*xy(GOAL), 0.000065 + i * 0.00012),
            (size, 0.000065),
            material,
            name=("target_rim", "goal", "target_center")[i],
        )
    x, y = xy(START)
    for i in range(12):
        a = i * tau / 12
        _geom(
            tray,
            "cylinder",
            (x + 0.009 * cos(a), y + 0.009 * sin(a), 0.00006),
            (0.00078, 0.00006),
            "brass",
        )


def perimeter():
    """Yield the four outer wall boxes of the shared tray."""
    w, h = WALL / 2, WALL_HEIGHT / 2
    for sign in (-1, 1):
        yield (sign * _HALF, 0, h), (w, _HALF + w, h)
        yield (0, sign * _HALF, h), (_HALF + w, w, h)


def walls(edges):
    """Yield the centers and half extents of the colliding wall segments."""
    yield from perimeter()
    w, h = WALL / 2, WALL_HEIGHT / 2
    for col in range(N):
        for row in range(N):
            a = col, row
            x, y = xy(a)
            if col < N - 1 and (a, (col + 1, row)) not in edges:
                yield (x + PITCH / 2, y, h), (w, PITCH / 2 + w, h)
            if row < N - 1 and (a, (col, row + 1)) not in edges:
                yield (x, y + PITCH / 2, h), (PITCH / 2 + w, w, h)


def slot_walls(slots):
    """Extend the two wall tips into each side exit, leaving a centred gap."""
    h, w = WALL_HEIGHT / 2, WALL / 2
    length = (PITCH + WALL - SLOT_WIDTH) / 2
    offset = (SLOT_WIDTH + length) / 2
    for a, b in sorted(slots):
        x, y = xy(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
        for sign in (-1, 1):
            if a[0] == b[0]:
                yield (x + sign * offset, y, h), (length / 2, w, h)
            else:
                yield (x, y + sign * offset, h), (w, length / 2, h)


def _frame(tray):
    # Dark perimeter with a fine metal reveal and four recessed screw heads.
    for sign in (-1, 1):
        for z, half_height, material in (
            (-0.0055, 0.0025, "ink"),
            (-0.0022, 0.0008, "brass"),
            (0.0058, 0.0072, "slate"),
        ):
            _geom(tray, "box", (sign * 0.1135, 0, z), (0.004, 0.1175, half_height), material)
            _geom(tray, "box", (0, sign * 0.1135, z), (0.1095, 0.004, half_height), material)
        for t in range(N):
            offset = xy((t, t))[0]
            _geom(tray, "box", (offset, sign * 0.1135, 0.0131), (0.00045, 0.0015, 0.0001), "steel")
            _geom(tray, "box", (sign * 0.1135, offset, 0.0131), (0.0015, 0.00045, 0.0001), "steel")
        for side in (-1, 1):
            x, y = sign * 0.1135, side * 0.1135
            _geom(tray, "cylinder", (x, y, 0.0132), (0.003, 0.0002), "ink")
            _geom(tray, "cylinder", (x, y, 0.0135), (0.0023, 0.0002), "brass")
            _geom(tray, "box", (x, y, 0.0138), (0.0015, 0.0003, 0.00012), "ink", euler="0 0 .7854")


def _handles(tray):
    for side, sign in (("left", 1), ("right", -1)):
        x = sign * HALF_SPAN
        for direction in (-1, 1):
            y = direction * 0.033
            _geom(tray, "box", (sign * 0.130, y, 0.002), (0.016, 0.005, 0.006), "ink")
            _geom(tray, "cylinder", (x, y, 0.015), (0.005, 0.015), "steel")
            _geom(tray, "sphere", (x, y, 0.030), (0.0055,), "steel")
            _geom(
                tray,
                "cylinder",
                (x, direction * 0.026, 0.030),
                (0.0055, 0.006),
                "teal",
                euler="1.57079633 0 0",
            )
        _geom(
            tray,
            "cylinder",
            (x, 0, 0.030),
            (0.005, 0.0235),
            "rubber",
            name=side + "_handle",
            euler="1.57079633 0 0",
        )


def _covers(tray, mode):
    """Opaque plates follow the tray without adding mass or collision surfaces."""
    if mode == "none":
        return
    pad = 0.004
    if mode in _COVER_CELLS:
        # Nested rectangles start at cell (2, 2). The margin hides boundary walls.
        width, height = _COVER_CELLS[mode]
        low = -PITCH - pad
        panels = [(low, low, (width - 1) * PITCH + pad, (height - 1) * PITCH + pad)]
    elif mode == "hard":
        # All switchable gates join cells with x + y >= 5. Mask this fixed
        # staircase on every layout, leaving a viewing window over the goal.
        edge = _HALF + pad
        panels = []
        for row in range(N - 1):
            bottom = -edge + row * PITCH
            left = -edge + (N - 1 - row) * PITCH
            panels.append((left, bottom, edge, bottom + PITCH))
        window = xy(GOAL)[0] - 0.013
        panels.extend(
            [(-edge, -edge + (N - 1) * PITCH, edge, window), (-edge, window, window, edge)]
        )
    else:
        raise ValueError(f"Unknown occlusion mode {mode!r}")

    for i, (x0, y0, x1, y1) in enumerate(panels):
        _geom(
            tray,
            "box",
            ((x0 + x1) / 2, (y0 + y1) / 2, WALL_HEIGHT + 0.0015),
            ((x1 - x0) / 2, (y1 - y0) / 2, 0.001),
            "slate",
            name=f"cover_{i}",
        )


def tray_scene():
    """Common studio, stand and free tray before the playing surface is fitted."""
    # Hard deck and rails. For a 3 g marble, R=6 mm and assumed effective
    # modulus 3 GPa, the Hertz contact radius is ~35 µm. Integrating shear
    # over this patch gives a spin length of 3π/16 * 0.45 * 35 µm ≈ 9 µm.
    # MuJoCo floors both torque friction lengths at 10 µm. The softer
    # inserts in Four Marbles use their own contact parameters.
    root = ET.fromstring("""
    <mujoco model="Marble Maze">
      <compiler angle="radian" autolimits="true"/>
      <option gravity="0 0 -9.81" timestep=".001" integrator="implicitfast" cone="elliptic" tolerance="1e-10"/>
      <visual>
        <global offwidth="1440" offheight="1440"/>
        <quality offsamples="4" shadowsize="4096"/>
        <map znear=".0025" shadowclip=".2"/>
        <headlight diffuse=".11 .11 .11" ambient=".31 .33 .35" specular=".12 .12 .12"/>
      </visual>
      <default>
        <geom friction=".45 .00001 .00001" condim="6" solref=".004 1" solimp=".96 .995 .0003"/>
      </default>
      <asset>
        <material name="backdrop" rgba=".52 .59 .64 1" specular=".03" emission=".55"/>
        <material name="seam" rgba=".40 .47 .51 1" specular=".05" emission=".50"/>
        <texture name="wood" type="2d" builtin="flat" width="512" height="512" rgb1=".62 .46 .32"/>
        <texture name="satin" type="2d" builtin="flat" width="512" height="512"
                 rgb1="1 1 1" mark="random" random=".49" markrgb=".954 .953 .95"/>
        <texture name="brushed" type="2d" builtin="flat" width="64" height="512"
                 rgb1="1 1 1" mark="random" random=".5" markrgb=".86 .87 .88"/>
        <material name="oak" texture="wood" texuniform="true" texrepeat="1.6 1.6"
                  specular=".13" shininess=".28"/>
      </asset>
      <worldbody>
        <light type="directional" pos="-.19 -.29 .82" dir=".29 .5 -1" diffuse=".24 .22 .19"
               specular=".4 .39 .36" cutoff="54" attenuation="1 0 0"/>
        <light type="directional" pos="-.08 -.20 .82" dir=".22 .43 -1" diffuse=".16 .15 .14"
               specular=".11 .10 .09" attenuation="1 0 0"/>
        <light pos=".24 .18 .43" dir="-.5 -.4 -1" diffuse=".05 .07 .09"
               specular=".4 .47 .55" castshadow="false" attenuation="1 0 0"/>
        <light pos=".42 -.53 .85" dir="-.42 .83 -.39" diffuse=".35 .34 .32"
               specular=".72 .74 .76" castshadow="false" cutoff="62" attenuation="1 0 0"/>
        <light pos="-.36 .65 .82" dir=".3 -.58 -.55" diffuse=".32 .34 .37"
               specular=".67 .72 .82" castshadow="false" cutoff="65" attenuation="1 0 0"/>
        <camera name="top" pos="0 0 .66" projection="orthographic" fovy=".335"/>
        <camera name="detail" pos=".145 -.435 .45" xyaxes=".949 .316 0 -.213 .641 .737" fovy="35"/>
      </worldbody>
      <actuator/>
    </mujoco>""")
    for name, (color, shine) in _MATERIALS.items():
        mat = ET.SubElement(
            root.find("asset"),
            "material",
            name=name,
            rgba=color + " 1",
            specular=str(shine),
            shininess=".36",
        )
        if name in ("deck", "slate"):
            # Physical texture scale stays constant across the four slabs around a hole.
            mat.set("texture", "satin" if name == "deck" else "brushed")
            mat.set("texuniform", "true")
            mat.set("texrepeat", "7 7" if name == "deck" else "3 3")
    world = root.find("worldbody")
    _stand(world)
    tray = ET.fromstring("""
      <body name="carriage">
        <inertial pos="0 0 .002" mass=".18" diaginertia=".00085 .00105 .00185"/>
        <freejoint name="tray"/>
      </body>""")
    world.append(tray)
    return root, world, tray


def xml(layout, occlusion="none", *, ball="solid"):
    """The tray and the sphere both have six free degrees of freedom."""
    root, world, tray = tray_scene()
    _deck(tray, layout.pit, layout.runoff)
    for i, (pos, size) in enumerate(walls(layout.edges)):
        _geom(tray, "box", pos, size, "ink", solid=not layout.runoff, name=f"wall_{i}")
    for i, (pos, size) in enumerate(slot_walls(layout.slots)):
        _geom(tray, "box", pos, size, "ink", solid=not layout.runoff, name=f"slot_{i}")
    if layout.runoff:
        from .rails import disjoint

        # Keep visible wall pieces local to each cell. Splitting a long
        # collision box at a hidden gate must not change its visible shading.
        for i, (pos, size) in enumerate(disjoint(walls(layout.edges), slot_walls(layout.slots))):
            ET.SubElement(
                tray,
                "geom",
                name=f"rail_{i}",
                type="box",
                mass="0",
                pos=_vec(pos),
                size=_vec(size),
                group="5",
                rgba="0 0 0 0",
                contype="1",
                conaffinity="2",
            )
    _frame(tray)
    _handles(tray)
    _covers(tray, occlusion)
    if layout.gate is not None:
        from .layout import solve
        from .turnstile import add_gate

        add_gate(root, layout.gate, approach=solve(layout)[-2], grooves=layout.grooves)
    sphere = ET.SubElement(world, "body", name="ball", pos=_vec((*xy(START), RADIUS)))
    ET.SubElement(sphere, "freejoint", name="marble")
    if ball == "shell":
        # A uniform 1.2 mm shell with unchanged outside radius, mass and finish.
        ratio = 0.8
        inertia = 0.4 * 0.003 * RADIUS**2 * (1 - ratio**5) / (1 - ratio**3)
        ET.SubElement(sphere, "inertial", pos="0 0 0", mass=".003", diaginertia=_vec([inertia] * 3))
    ET.SubElement(
        sphere,
        "geom",
        name="marble",
        type="sphere",
        size=str(RADIUS),
        mass="0" if ball == "shell" else ".003",
        material="enamel",
        contype="2",
        conaffinity="1",
    )
    return ET.tostring(root, encoding="unicode")
