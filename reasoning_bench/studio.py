"""Geometry shared by offline rendering and the optional Cycles policy camera."""

import base64
import io

import mujoco as mj
from PIL import Image


def print_textures(model):
    """Keep the original scale readings attached to their physical surfaces."""
    images = {}
    for name in ("ceramic", "case"):
        idx = model.texture(name).id
        h, w = int(model.tex_height[idx]), int(model.tex_width[idx])
        start = model.tex_adr[idx]
        pixels = model.tex_data[start : start + 3 * h * w].reshape(h, w, 3)
        buf = io.BytesIO()
        Image.fromarray(pixels).save(buf, format="PNG")
        images[name] = base64.b64encode(buf.getvalue()).decode("ascii")
    return images


def geometry(model):
    items = []
    for i in range(model.ngeom):
        g = model.geom(i)
        mat = int(model.geom_matid[i])
        kind = mj.mjtGeom(model.geom_type[i]).name.removeprefix("mjGEOM_").lower()
        item = {
            "name": g.name or f"{model.body(model.geom_bodyid[i]).name}_{i}",
            "kind": kind,
            "body": model.body(model.geom_bodyid[i]).name,
            "size": g.size.tolist(),
            "material": model.material(mat).name if mat >= 0 else "",
            "rgba": (model.mat_rgba[mat] if mat >= 0 else g.rgba).tolist(),
            "mesh": None,
        }
        if kind == "mesh":
            idx = model.geom_dataid[i]
            v, f = model.mesh_vertadr[idx], model.mesh_faceadr[idx]
            item.update(
                mesh=model.mesh(idx).name,
                vertices=model.mesh_vert[v : v + model.mesh_vertnum[idx]].tolist(),
                faces=model.mesh_face[f : f + model.mesh_facenum[idx]].tolist(),
            )
        items.append(item)
    return items
