"""Persistent Blender cameras for both trays and the Balance fixture.

A single scene description contains static visual geometry and calibration.
Each exposure transmits only a frozen pose, with no simulation advances.
"""

import json
import shutil
import subprocess
import sysconfig
import time
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from PIL import Image

from reasoning_bench.studio import geometry

WIDTH = 640
SAMPLES = 22
SEED = 13
_RESET_LIMIT = 32
_resets = ContextVar("cycles_resets", default=None)


@contextmanager
def exposure_cache(*, enabled=True):
    """Share identical initial exposures within one sequential run only.

    Exclude moving frames so a long episode cannot evict its partner's reset.
    An independent audit can nest enabled=False or omit this context entirely.
    """
    entries, stats = OrderedDict(), {"hits": 0, "misses": 0}
    token = _resets.set((entries, stats) if enabled else None)
    try:
        yield stats
    finally:
        _resets.reset(token)
        entries.clear()


def studio_path():
    root = Path(__file__).resolve().parents[1]
    if root.name == "tasks":
        return root.parent / "tools/render_studio.py"
    return Path(sysconfig.get_path("data")) / "share/reasoning-bench/render_studio.py"


def _uniform_spheres(model):
    """Only unmarked spheres are optically invariant under rotation."""
    if mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "marble_0") < 0:
        return []
    ids = [model.geom(f"marble_{i}").id for i in range(4)]
    finish = model.material("enamel")
    if (
        np.any(model.geom_type[ids] != mj.mjtGeom.mjGEOM_SPHERE)
        or np.any(model.geom_matid[ids] != finish.id)
        or np.any(finish.texid >= 0)
    ):
        raise ValueError("Four Marbles requires four uniform untextured spheres")
    return ids


def scene_data(trial):
    """Export all visible mesh instances and the fixed MuJoCo pinhole calibration."""
    m, d = trial.model, trial.data
    items = geometry(m)
    for i, item in enumerate(items):
        if item["name"].startswith(("deck_", "wall_", "slot_")):
            item["local"] = m.geom_pos[i].tolist()
    data = {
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
    if _uniform_spheres(m):
        data["four_marbles"] = True
    return data


def pose(trial):
    """Use the current displayed transforms without calling mj_forward or mj_step."""
    d = trial.data
    transforms = np.empty((trial.model.ngeom, 7))
    transforms[:, :3] = d.geom_xpos
    for quat, mat in zip(transforms[:, 3:], d.geom_xmat, strict=True):
        mj.mju_mat2Quat(quat, mat)
    # Keep true centre motion. Rotating a tessellated approximation of a
    # featureless sphere would add artificial silhouette and highlight cues.
    transforms[_uniform_spheres(trial.model), 3:] = (1, 0, 0, 0)
    return {
        "transforms": transforms.tolist(),
        "tray_position": d.xpos[trial.board].tolist(),
        "tray_rotation": d.xmat[trial.board].reshape(3, 3).tolist(),
    }


class BlenderCamera:
    """Transport for a fixed scene and a stream of visual transforms."""

    def __init__(self, trial):
        self.trial = trial
        self.process = self.directory = None
        self.closed = False
        self.last = self.rgb = None

    def _start(self, packet):
        blender = shutil.which("blender")
        studio = studio_path()
        worker = self.worker
        if not blender or not studio.is_file() or not worker.is_file():
            raise ValueError("Cycles needs Blender on PATH and the packaged studio renderer")
        scene = json.dumps(self.description(self.trial), allow_nan=False).encode()
        pending = None
        cache = _resets.get()
        if cache is not None and self.trial.data.time == 0:
            entries, stats = cache
            # Bind the actual renderer inputs. Physical inertia, case IDs and
            # policy metadata play no role in selecting an exposure.
            binary = Path(blender).resolve()
            key = (
                binary,
                binary.stat().st_mtime_ns,
                sha256(worker.read_bytes()).digest(),
                sha256(studio.read_bytes()).digest(),
                sha256(scene).digest(),
                packet,
            )
            if key in entries:
                stats["hits"] += 1
                entries.move_to_end(key)
                self.rgb = np.frombuffer(entries[key], dtype=np.uint8).reshape(WIDTH, WIDTH, 3)
                self.last = packet
                return None
            stats["misses"] += 1
            pending = entries, key
        self.directory = TemporaryDirectory(prefix="bench-camera-")
        path = Path(self.directory.name)
        (path / "scene.json").write_bytes(scene)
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
        return pending

    def image(self):
        if self.closed:
            raise RuntimeError("The Cycles camera is closed")
        packet = json.dumps(
            self.snapshot(self.trial), allow_nan=False, separators=(",", ":")
        ).encode()
        if packet == self.last:
            return self.rgb.copy()
        try:
            pending = self._start(packet) if self.process is None else None
            if self.process is None:
                return self.rgb.copy()
            (self.output.parent / "pose.json").write_bytes(packet)
            self.process.stdin.write(b"render\n")
            self.process.stdin.flush()
            deadline = time.monotonic() + 120
            while not self.output.is_file():
                if self.process.poll() is not None:
                    raise RuntimeError("Blender failed to render the Cycles camera")
                if time.monotonic() >= deadline:
                    raise RuntimeError("Cycles camera timed out")
                time.sleep(0.02)
            with Image.open(self.output) as im:
                if im.size != (WIDTH, WIDTH):
                    raise ValueError("Unexpected Cycles camera dimensions")
                self.rgb = np.array(im.convert("RGB"))
            self.output.unlink()
            self.last = packet
            if pending is not None:
                entries, key = pending
                entries[key] = self.rgb.tobytes()
                if len(entries) > _RESET_LIMIT:
                    entries.popitem(last=False)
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


class CyclesCamera(BlenderCamera):
    """Expose RGB only, and fail closed on unsupported cameras or render failure."""

    worker = Path(__file__).with_name("cycles_worker.py")

    def description(self, trial):
        return scene_data(trial)

    def snapshot(self, trial):
        return pose(trial)

    def __init__(self, trial):
        if (
            not (trial.runoff or _uniform_spheres(trial.model))
            or getattr(trial, "camera", None) != "perspective"
            or trial.lighting is not None
            or mj.mj_name2id(trial.model, mj.mjtObj.mjOBJ_BODY, "turnstile") >= 0
            or mj.mj_name2id(trial.model, mj.mjtObj.mjOBJ_GEOM, "cover_0") >= 0
        ):
            raise ValueError(
                "Cycles requires uncovered Runoff or Four Marbles with the perspective servo camera and default lighting"
            )
        super().__init__(trial)
