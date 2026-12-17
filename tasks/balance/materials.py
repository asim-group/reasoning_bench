"""Reproducible finishes for the real-time renderer, shared across all balance loads."""

from functools import cache
from math import cos, pi, sin
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _numbers(rows):
    return " ".join(f"{n:.8g}" for row in rows for n in row)


@cache
def _housing():
    """A 50 mm shell with rounded edges, turned bevels and a recessed filling port.

    Each layer traces four quarter circles joined by flat gripping faces.
    Dimensions are millimetres. Normals follow the machined edge profile.
    """
    vertices, normals, uv, faces = [], [], [], []
    directions = []
    for side in range(4):
        t = side * pi / 2
        for i in range(9):
            a = t + i * pi / 16
            directions.append((cos(t) - sin(t), sin(t) + cos(t), cos(a), sin(a)))
        directions.append((-sin(t), cos(t), -sin(t), cos(t)))
    n = len(directions)

    def layer(z, radius, angle, *, port=False):
        for i, (sx, sy, nx, ny) in enumerate(directions):
            if port:
                # The last vertex on an edge points to its midpoint.
                a = (i // 10 + (1 if i % 10 == 9 else 0.255 + 0.49 * (i % 10) / 8)) * pi / 2
                nx, ny = cos(a), sin(a)
                x, y = radius * nx, radius * ny
            else:
                x, y = 21 * sx + radius * nx, 21 * sy + radius * ny
            vertices.append((x, y, z))
            normals.append((nx * cos(angle), ny * cos(angle), sin(angle)))
            if z >= 24 and (port or radius <= 2.45):
                uv.append((0.5 + 0.019 * x, 0.16 + 0.0055 * y))
            else:
                uv.append((0.5 + 0.0098 * (x - y), 0.65 - 0.013 * z))
        base = len(vertices) - n
        if base:
            for i in range(n):
                p, q = base + i, base + (i + 1) % n
                faces.extend(((p - n, q - n, q), (p - n, q, p)))

    # Rolled rims highlight the top and bottom machine cuts. The outer flat
    # spans 42 mm across the centre of each side of the housing.
    profile = (
        (20.6, 4, 0),
        (21.0, 4, 0.48),
        (21.4, 3.55, 0.48),
        (21.65, 3.55, -0.48),
        (22.05, 4, -0.48),
        (22.35, 4, 0),
        (23.0, 4, 0),
        (23.4, 3.84, 0.77),
        (24.7, 2.54, 0.77),
        (25, 2.15, pi / 2),
    )
    for z, r, a in reversed(profile):
        layer(-z, r, -a)
    for z, r, a in profile:
        layer(z, r, a)
    layer(25, 11.8, pi / 2, port=True)
    layer(24.8, 11.4, 2.4, port=True)
    layer(24, 10.6, 2.4, port=True)
    layer(23.8, 10.4, pi, port=True)
    layer(22.5, 10.4, pi, port=True)
    layer(22.3, 10.2, pi / 2, port=True)
    k = len(vertices) - n
    for block, height, normal in ((0, -25, -1), (k, 22.3, 1)):
        center = len(vertices)
        vertices.append((0, 0, height))
        normals.append((0, 0, normal))
        uv.append((0.5, 0.16))
        for i in range(n):
            faces.append((center, block + i, block + (i + normal) % n))
    return {
        "name": "weight_shell",
        "scale": ".001 .001 .001",
        "vertex": _numbers(vertices),
        "normal": _numbers(normals),
        "face": _numbers(faces),
        "texcoord": _numbers(uv),
    }


def add_assets(root):
    asset = root.find("asset")
    ET.SubElement(asset, "mesh", **_housing())
    for name, width, height in (
        ("cube", 512, 512),
        ("ceramic", 1024, 512),
        ("walnut", 512, 128),
        ("brass", 256, 256),
        ("graphite", 1024, 128),
        ("case", 2048, 64),
        ("backdrop", 128, 256),
    ):
        ET.SubElement(
            asset,
            "texture",
            name=name,
            type="2d",
            builtin="flat",
            width=str(width),
            height=str(height),
            rgb1=".94 .94 .94",
        )
        material = asset.find(f"material[@name='{name}']")
        material.set("texture", name)
        if name == "walnut":
            material.set("texuniform", "true")
            material.set("texrepeat", "4 16")
    # OpenGL mirrors the scene on the first reflective plane. Keep this low
    # for the satin lacquer on the tabletop.
    asset.find("material[@name='oak']").set("reflectance", ".028")
    asset.find("material[@name='ceramic']").set("emission", ".065")
    asset.find("material[@name='warning']").set("emission", ".11")


def _brushed():
    """Fine directional tooling grain in the housing's UV space."""
    rng = np.random.default_rng(16)
    y, x = np.mgrid[:512, :512] / 512
    # Upper UV band is the lid. Lower band wraps around the gripping faces.
    t = np.where(y < 0.32, x + 0.42 * y, x - 0.035 * y)
    tone = np.interp(
        t,
        [0, 0.14, 0.21, 0.32, 0.4, 0.52, 0.65, 0.76, 0.88, 0.94, 1, 1.3],
        [115, 172, 204, 245, 197, 135, 205, 252, 159, 118, 200, 244],
    )
    tone *= np.where(y < 0.32, 0.76, 1.09)
    tone -= 85 * np.exp(-(((np.abs(y - 0.65) - 0.278) / 0.007) ** 2))
    tone += rng.normal(0, 7, (512, 1)) + rng.normal(0, 3, t.shape)
    return tone[:, :, None] * np.array([0.955, 0.984, 1.0])


def _dial():
    """A 116 × 58 mm enamel face. Tick marks and the pointer are separate solids."""
    face = Image.new("RGB", (1024, 512), (254, 250, 231))
    draw = ImageDraw.Draw(face)
    scale = 1024 / 116
    ink = (31, 38, 43)
    font = ImageFont.load_default(size=78)
    cx, cy = 512, 256 + 114 * scale
    for radius, start, end, color, width in (
        (130, -18, 18, ink, 6),
        (111, -18, 18, (150, 147, 135), 4),
        (119, -1.5, 1.5, (20, 141, 111), 16),
        (113, -18, -15, (190, 65, 41), 9),
        (113, 15, 18, (190, 65, 41), 9),
    ):
        r = radius * scale
        draw.arc((cx - r, cy - r, cx + r, cy + r), start - 90, end - 90, color, width)
    for degree in range(-18, 19, 6):
        a = degree * pi / 180
        draw.text(
            (cx + 136 * scale * sin(a), cy - 136 * scale * cos(a)),
            str(abs(degree)),
            font=font,
            fill=ink,
            stroke_width=2,
            anchor="mm",
        )
    return np.asarray(face)


def _walnut():
    y, x = np.mgrid[:128, :512] * np.pi / 64
    grain = y + 0.06 * np.cos(0.5 * x - y) + 0.045 * np.sin(x * 0.75 + 2 * y)
    shade = 214 + 15 * np.sin(grain * 12) + 9 * np.cos(grain * 35)
    return (shade + np.random.default_rng(31).normal(0, 7, (128, 1)))[:, :, None] * np.array(
        [1, 0.95, 0.93]
    )


def _turned_brass():
    """End-grain swirls on turned fittings."""
    y, x = (np.mgrid[:256, :256] - 127.5) / 128
    azimuth = np.arctan2(y, x)
    rings = np.hypot(y, x)
    shade = (
        203 + 40 * np.cos(2 * azimuth + 0.5) + 13 * np.cos(4 * azimuth) + 9 * np.sin(180 * rings)
    )
    return shade[:, :, None] * np.array([1, 1, 0.98])


def _mat():
    y, x = np.mgrid[:128, :1024]
    ribs = 210 + 18 * np.sin(0.64 * (x - y)) + 18 * np.cos(0.64 * (x + y))
    return np.repeat(ribs[:, :, None], 3, axis=2)


def _graduations():
    """Printed millimetre readings beside the brass index marks on the fascia."""
    strip = Image.new("RGB", (2048, 64), (255, 255, 255))
    draw = ImageDraw.Draw(strip)
    draw.rectangle((0, 0, 2048, 64), (24, 38, 47))
    draw.line((0, 59, 2048, 59), (161, 135, 88), width=3)
    font = ImageFont.load_default(size=34)
    for position in (-240, -160, -80, 80, 160, 240):
        center = position + 15 * (1 if position > 0 else -1)
        draw.text(
            (1024 + center * 2048 / 600, 35),
            str(abs(position)),
            font=font,
            fill=(255, 247, 215),
            anchor="mm",
            stroke_width=1,
        )
    return np.asarray(strip)


def _wall():
    y, x = np.mgrid[:256, :128] / np.array([256, 128])[:, None, None]
    shade = np.interp(y, [0, 0.1, 0.325, 0.44, 0.495, 0.5, 1], [142, 180, 236, 226, 161, 136, 135])
    return np.repeat((shade + 9 * np.sin(x * 2 * np.pi))[:, :, None], 3, axis=2)


@cache
def _pixels():
    return {
        name: np.clip(rgb, 0, 255).astype("uint8").ravel()
        for name, rgb in (
            ("cube", _brushed()),
            ("ceramic", _dial()),
            ("walnut", _walnut()),
            ("brass", _turned_brass()),
            ("graphite", _mat()),
            ("case", _graduations()),
            ("backdrop", _wall()),
        )
    }


def finish_materials(model):
    """Populate procedural material buffers before the first OpenGL context."""
    for name, pixels in _pixels().items():
        start = model.tex_adr[model.texture(name).id]
        model.tex_data[start : start + pixels.size] = pixels
