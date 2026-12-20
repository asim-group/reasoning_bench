"""Geometry shared by offline rendering and the optional Cycles policy camera."""

import mujoco as mj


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
