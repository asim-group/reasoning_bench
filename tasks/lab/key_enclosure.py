"""Closed perimeter for the tactile keyhole jig, independent of gate order."""

import mujoco as mj
import numpy as np

from .assembly import box, mm


def _cover(axis, sign):
    """One folded wall of the housing, with its outer face at depth zero."""
    # The existing plates span X = ±104 and Y = 69 ±107 mm. Only the end
    # walls extend past the corners, so adjacent collision faces meet once.
    edge = (106, 109)[axis]
    span = (214, 212)[axis]

    def point(u, depth, z):
        v = sign * (edge + depth)
        return (v, 69 + u, z) if axis == 0 else (u, 69 + v, z)

    def strip(u, depth, z, width, thickness, height, finish, *, collide=False):
        size = (thickness, width) if axis == 0 else (width, thickness)
        return box(*point(u, depth, z), *size, height, finish, paint=not collide)

    parts = strip(0, -1, 40, span, 2, 64, "key_roof", collide=True)
    for z in (8, 72):
        # A dark gasket bridges the bevel between the cover and each plate.
        parts += strip(0, 0.08, z, span, 0.16, 2, "rubber")
    for end in (-1, 1):
        # The screws line up with the existing corner pillars.
        u = end * (98, 96)[axis]
        parts += strip(u, 0.18, 40, 14, 0.36, 60, "key_gate")
        for z in (17, 63):
            parts += (
                f'<geom type="cylinder" fromto="{mm(*point(u, 0.36, z), *point(u, 1, z))}" '
                'size=".003" material="steel" mass="0" contype="0" conaffinity="0"/>'
            )
            parts += strip(u, 1.04, z, 3.8, 0.08, 0.95, "key_base")
    return parts


def fixture():
    """Return a fixed 2 mm shell outside the plate footprint and key travel."""
    walls = "".join(_cover(axis, sign) for axis in (0, 1) for sign in (-1, 1))
    return f'<body name="enclosure">{walls}</body>'


def _rounded(value, decimals):
    """Canonicalize signed zeros as well as limiting the precision."""
    return (np.round(value, decimals) + 0.0).tolist()


def readings(t, request):
    """Derive all tool feedback from one encoder sample, including past poses."""
    # A raw Z value of 211.77 vs 211.78 mm predicted the offset after a
    # fixed lift. Quantize at the sensor, before computing the entire pose.
    d = mj.MjData(t.model)
    arm = t.arm

    def pose(state):
        joint = state["joints"]
        enc = {k: _rounded(joint[k], 4) for k in ("qpos", "qvel")}
        d.qpos[arm.axes] = enc["qpos"]
        mj.mj_kinematics(t.model, d)
        return {
            **state,
            "joints": {**joint, **enc},
            "tip_mm": _rounded(arm.tip(d) * 1000, 2),
            "opening_mm": round(state["opening_mm"], 1) + 0.0,
        }

    out = request.copy()
    if "observation" in request:
        out["history"] = [{**step, "after": pose(step["after"])} for step in request["history"]]
        out["observation"] = pose(request["observation"])
    else:
        out = pose(request)
    if "jacobian_mm_rad_per_rad" in request:
        mj.mj_comPos(t.model, d)
        jac = np.zeros((6, t.model.nv))
        mj.mj_jac(t.model, d, jac[:3], jac[3:], arm.tip(d), arm.hand)
        jac[:3] *= 1000
        out["jacobian_mm_rad_per_rad"] = _rounded(jac[:, arm.velocities], 5)
        out["tool_rotation_world"] = _rounded(d.xmat[arm.hand].reshape(3, 3), 6)
        out["finger_contact_n"] = round(request["finger_contact_n"], 2) + 0.0
    out["pad_history"] = [
        {k: _rounded(v, 3 if k == "normal_impulse_ns" else 2) for k, v in panel.items()}
        for panel in request.get("pad_history", [])
    ]
    return out
