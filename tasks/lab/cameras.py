"""Render policy images from a frozen MuJoCo pose with local Blender Cycles."""

import io
import json
import shutil
import subprocess
import sysconfig
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from PIL import Image

from reasoning_bench.studio import geometry

GUIDE_VIEWS = {
    "cycles-machined": "bayonet-machined-v1",
    "cycles-molded": "bayonet-molded-v1",
    "cycles-lens": "bayonet-molded-v1",
}


def camera_data(t, *, forward=False):
    """Apply the optical pose resolution only to a copy of the simulation."""
    m = t.model
    sealed = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "sealed_insert") >= 0
    # A standalone frozen MuJoCo pose may only contain a model and data.
    profile = getattr(getattr(t, "design", None), "sensor_profile", None)
    quantized = profile in ("flywheel-twist-v1", "scale-transfer-v1")
    rail = mj.mj_name2id(m, mj.mjtObj.mjOBJ_TENDON, "spring_front") >= 0
    if not (sealed or rail or forward or quantized):
        return t.data
    d = mj.MjData(m)
    d.qpos[:] = t.data.qpos
    if quantized:
        # Render rotations to 0.1 mrad and translations to 0.1 mm.
        # A microscopic squeeze displacement can otherwise change a few pixels.
        d.qpos[:] = d.qpos.round(4) + 0.0
        mj.mj_normalizeQuat(m, d.qpos)
    if rail:
        # Match the instrument's 0.1 mm resolution and its sampling instant.
        # After mj_step, qpos is one integration step ahead of the displayed
        # body transforms. All three rail slides run along world X.
        for name in ("travel", "dashpot", "second_dashpot"):
            body = m.jnt_bodyid[m.joint(name).id]
            travel = t.data.xpos[body, 0] - m.body_pos[body, 0]
            d.joint(name).qpos[0] = round(float(travel), 4) + 0.0
    if sealed:
        # A few micrometres of settling and microradians of lean can encode
        # the insert position in individual pixels before the first contact.
        for i in m.jnt_qposadr[m.jnt_type == mj.mjtJoint.mjJNT_FREE]:
            pose = d.qpos[i : i + 7]
            pose[:] = pose.round(5) + 0.0
            pose[3:] /= np.linalg.norm(pose[3:])
        # A squeeze at rest changes jaw deflection by a few micrometres.
        # Use the same imaging precision for both renderers at all times.
        d.qpos[-2:] = d.qpos[-2:].round(4) + 0.0
        d.qpos[-9:-2] = d.qpos[-9:-2].round(6) + 0.0
    mj.mj_forward(m, d)
    return d


def _cables(objects, poses, m, d):
    """Use MuJoCo's actual spatial tendon path for each frozen Cycles pose."""
    for i in range(m.ntendon):
        # A fixed joint coupling has no visible cable path or material.
        if d.ten_wrapnum[i] < 2:
            continue
        begin = d.ten_wrapadr[i]
        points = d.wrap_xpos.reshape(-1, 3)[begin : begin + d.ten_wrapnum[i]]
        mat = m.material(m.tendon_matid[i])
        for j, (a, b) in enumerate(pairwise(points)):
            length = float(np.linalg.norm(b - a))
            if length < 1e-8:
                continue
            quat = np.zeros(4)
            mj.mju_quatZ2Vec(quat, (b - a) / length)
            objects.append(
                {
                    "name": f"{m.tendon(i).name}_{j}",
                    "body": "tendon",
                    "kind": "capsule",
                    "size": [float(m.tendon_width[i]), length / 2, 0.0],
                    "material": mat.name,
                    "rgba": mat.rgba.tolist(),
                    "mesh": None,
                }
            )
            poses.append([*((a + b) / 2).tolist(), *quat.tolist()])


def snapshot(t):
    """Export visible geometry and calibrated cameras, without mass, seed or solution."""
    m = t.model
    d = camera_data(t, forward=True)
    pose = np.zeros((m.ngeom, 7))
    pose[:, :3] = d.geom_xpos
    for quat, mat in zip(pose[:, 3:], d.geom_xmat, strict=True):
        mj.mju_mat2Quat(quat, mat)
    # Sub-micron settling differences can fingerprint a hidden mass in Cycles.
    # Quantize only the exported poses and canonicalize signed zero.
    pose = pose.round(6) + 0.0
    pose[:, 3:] /= np.linalg.norm(pose[:, 3:], axis=1, keepdims=True)
    objects = geometry(m)
    if t.design.fitted_pads:
        # Render the two original rubber surfaces. The new convex bodies
        # are collision geometry only and remain invisible.
        for item in objects:
            if item.get("mesh") == "finger_graphite" and item["body"] in ("jaw_left", "jaw_right"):
                item["material"] = "rubber"
    hidden = [
        mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, name) for name in ("sealed_core", "sealed_insert")
    ]
    # Match the MuJoCo camera's exclusion of internal collision parts.
    # Even occluded metal can disclose gate order through indirect light.
    for name in t.design.concealed_bodies:
        hidden.extend(np.flatnonzero(m.geom_bodyid == m.body(name).id))
    for insert in sorted(hidden, reverse=True):
        if insert >= 0:
            del objects[insert]
            pose = np.delete(pose, insert, axis=0)
    poses = pose.tolist()
    _cables(objects, poses, m, d)
    return {
        "task": "lab",
        "fps": 25,
        "objects": objects,
        "frames": [poses],
        "cameras": {
            name: {
                "pos": d.camera(name).xpos.tolist(),
                "mat": d.camera(name).xmat.ravel().tolist(),
                "fovy": float(m.camera(name).fovy[0]),
            }
            for name in ("top", "side", "detail")
        },
    }


def cycles(t, views, *, width=512, samples=8, window=False, lens=False, machined=False, guide=None):
    """Render the views requested by the actor. Never silently change renderer."""
    blender = shutil.which("blender")
    root = Path(__file__).resolve().parents[1]
    script = (
        root.parent / "tools/render_studio.py"
        if root.name == "tasks"
        else Path(sysconfig.get_path("data")) / "share/reasoning-bench/render_studio.py"
    )
    if not blender or not script.is_file():
        raise ValueError("Cycles needs Blender on PATH and the packaged studio renderer")
    if t.design.sensor_profile == "scale-transfer-v1":
        from .scale_optics import render

        if window or lens or machined or guide is not None:
            raise ValueError("Scale Transfer uses the workshop perspective lenses")
        return render(t, views, width, samples)

    if not views or any(v not in ("top", "side", "detail") for v in views):
        raise ValueError("Unknown camera for Cycles")
    if guide is not None and (
        guide not in GUIDE_VIEWS or window or lens or machined or "detail" in views
    ):
        raise ValueError("Enclosed Bayonet guides require standard top or side cameras")
    if machined and not lens:
        raise ValueError("Machined rail hardware requires the fixed lens")
    if lens and (not window or "detail" in views):
        raise ValueError("The fixed lens requires window lighting and the top or side view")
    images = []
    with TemporaryDirectory(prefix="lab-optics-") as tmp:
        folder = Path(tmp)
        scene = folder / "scene.json"
        capture = snapshot(t)
        if t.design.sensor_profile in ("flywheel-v1", "flywheel-twist-v1"):
            if "detail" in views or window or lens or machined or guide is not None:
                raise ValueError("Flywheel uses the standard top and side views")
            capture["hardware"] = "flywheel-v1"
        if window:
            capture["lighting"] = "dock-window-v1"
        if lens:
            capture["lens"] = "rail-lens-v1"
        if machined:
            capture["hardware"] = "rail-machined-v1"
        if guide is not None:
            capture["hardware"] = GUIDE_VIEWS[guide]
            if guide == "cycles-lens":
                capture["lens"] = "bayonet-lens-v1"
        scene.write_text(json.dumps(capture, allow_nan=False))
        for name in views:
            target = folder / f"{name}.png"
            try:
                result = subprocess.run(
                    [
                        blender,
                        "-b",
                        "--factory-startup",
                        "--python-exit-code",
                        "1",
                        "-P",
                        str(script),
                        "--",
                        str(scene),
                        "--view",
                        "inspection" if name == "detail" else name,
                        "--frame",
                        "0",
                        "--samples",
                        str(samples),
                        "--width",
                        str(width),
                        "--out",
                        str(target),
                    ],
                    cwd=folder,
                    capture_output=True,
                    timeout=120,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                raise RuntimeError(f"Cycles {name} view timed out") from None
            if result.returncode or not target.is_file():
                raise RuntimeError(f"Cycles failed to render the {name} camera")
            # Encode RGB only, so scene paths and render metadata never reach the model.
            with Image.open(target) as im:
                if im.size != (width, width):
                    raise ValueError("Unexpected Cycles camera dimensions")
                data = io.BytesIO()
                im.convert("RGB").save(data, format="PNG")
                images.append(data.getvalue())
    return images
