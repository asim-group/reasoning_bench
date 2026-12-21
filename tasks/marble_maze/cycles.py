"""One persistent Blender process per Runoff perspective camera.

A single scene description contains static visual geometry and calibration.
Each exposure transmits only a frozen pose, with no simulation advances.
"""

import json
import shutil
import subprocess
import sysconfig
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from PIL import Image

from reasoning_bench.studio import geometry

WIDTH = 640
SAMPLES = 22
SEED = 13


def studio_path():
    root = Path(__file__).resolve().parents[1]
    if root.name == "tasks":
        return root.parent / "tools/render_studio.py"
    return Path(sysconfig.get_path("data")) / "share/reasoning-bench/render_studio.py"


def scene_data(trial):
    """Export all visible mesh instances and the fixed MuJoCo pinhole calibration."""
    m, d = trial.model, trial.data
    items = geometry(m)
    for i, item in enumerate(items):
        if item["name"].startswith(("deck_", "wall_", "slot_")):
            item["local"] = m.geom_pos[i].tolist()
    return {
        "objects": items,
        "top": {
            "pos": d.camera("top").xpos.tolist(),
            "mat": d.camera("top").xmat.ravel().tolist(),
            "fovy": float(m.camera("top").fovy[0]),
        },
        "width": WIDTH,
        "samples": SAMPLES,
        "seed": SEED,
    }


def pose(trial):
    """Use the current displayed transforms without calling mj_forward or mj_step."""
    d = trial.data
    transforms = np.empty((trial.model.ngeom, 7))
    transforms[:, :3] = d.geom_xpos
    for quat, mat in zip(transforms[:, 3:], d.geom_xmat, strict=True):
        mj.mju_mat2Quat(quat, mat)
    return {
        "transforms": transforms.tolist(),
        "tray_position": d.xpos[trial.board].tolist(),
        "tray_rotation": d.xmat[trial.board].reshape(3, 3).tolist(),
    }


class CyclesCamera:
    """Expose RGB only, and fail closed on unsupported cameras or render failure."""

    def __init__(self, trial):
        if (
            not trial.runoff
            or getattr(trial, "camera", None) != "perspective"
            or trial.lighting is not None
            or mj.mj_name2id(trial.model, mj.mjtObj.mjOBJ_BODY, "turnstile") >= 0
            or mj.mj_name2id(trial.model, mj.mjtObj.mjOBJ_GEOM, "cover_0") >= 0
        ):
            raise ValueError(
                "Cycles requires uncovered Runoff with the perspective servo camera and default lighting"
            )
        self.trial = trial
        self.process = self.directory = None
        self.closed = False
        self.last = self.rgb = None

    def _start(self):
        blender = shutil.which("blender")
        studio = studio_path()
        worker = Path(__file__).with_name("cycles_worker.py")
        if not blender or not studio.is_file() or not worker.is_file():
            raise ValueError("Cycles needs Blender on PATH and the packaged studio renderer")
        self.directory = TemporaryDirectory(prefix="runoff-camera-")
        path = Path(self.directory.name)
        (path / "scene.json").write_text(json.dumps(scene_data(self.trial), allow_nan=False))
        self.output = path / "ready.png"
        self.process = subprocess.Popen(
            [
                blender,
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "-t",
                "6",
                "-P",
                str(worker),
                "--",
                str(studio),
            ],
            cwd=path,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def image(self):
        if self.closed:
            raise RuntimeError("The Cycles camera is closed")
        packet = json.dumps(pose(self.trial), allow_nan=False, separators=(",", ":")).encode()
        if packet == self.last:
            return self.rgb.copy()
        try:
            if self.process is None:
                self._start()
            (self.output.parent / "pose.json").write_bytes(packet)
            self.process.stdin.write(b"render\n")
            self.process.stdin.flush()
            deadline = time.monotonic() + 120
            while not self.output.is_file():
                if self.process.poll() is not None:
                    raise RuntimeError("Blender failed to render the Runoff camera")
                if time.monotonic() >= deadline:
                    raise RuntimeError("Cycles Runoff camera timed out")
                time.sleep(0.02)
            with Image.open(self.output) as im:
                if im.size != (WIDTH, WIDTH):
                    raise ValueError("Unexpected Cycles camera dimensions")
                self.rgb = np.array(im.convert("RGB"))
            self.output.unlink()
            self.last = packet
            return self.rgb.copy()
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.trial = self.last = self.rgb = None
        if self.process is not None:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.directory is not None:
            self.directory.cleanup()
