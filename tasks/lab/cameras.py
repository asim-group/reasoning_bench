"""Render policy images from a frozen MuJoCo pose with local Blender Cycles."""

import io
import json
import shutil
import subprocess
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from PIL import Image

from reasoning_bench.studio import geometry


def snapshot(t):
    """Export visible geometry and calibrated cameras, without mass, seed or solution."""
    # MuJoCo's integrated qpos and the last step's geom_xpos can differ by one
    # substep. Forward a scratch copy to keep the actual controller untouched.
    m = t.model
    d = mj.MjData(m)
    d.qpos[:] = t.data.qpos
    mj.mj_forward(m, d)
    pose = np.zeros((m.ngeom, 7))
    pose[:, :3] = d.geom_xpos
    for quat, mat in zip(pose[:, 3:], d.geom_xmat, strict=True):
        mj.mju_mat2Quat(quat, mat)
    # Sub-micron settling differences can fingerprint a hidden mass in Cycles.
    # Quantize only the exported poses and canonicalize signed zero.
    pose = pose.round(6) + 0.0
    pose[:, 3:] /= np.linalg.norm(pose[:, 3:], axis=1, keepdims=True)
    return {
        "task": "lab",
        "fps": 25,
        "objects": geometry(m),
        "frames": [pose.tolist()],
        "cameras": {
            name: {
                "pos": d.camera(name).xpos.tolist(),
                "mat": d.camera(name).xmat.ravel().tolist(),
                "fovy": float(m.camera(name).fovy[0]),
            }
            for name in ("top", "side", "detail")
        },
    }


def cycles(t, views, *, width=512, samples=8):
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
    if not views or any(v not in ("top", "side", "detail") for v in views):
        raise ValueError("Unknown camera for Cycles")
    images = []
    with TemporaryDirectory(prefix="lab-optics-") as tmp:
        folder = Path(tmp)
        scene = folder / "scene.json"
        scene.write_text(json.dumps(snapshot(t), allow_nan=False))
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
