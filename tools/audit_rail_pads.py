"""Measure Panda pad contact locations on frozen, unmodified Astra commands.

Each integration step supplies solver contacts and the matching pre-step
visual mesh transforms. Compare in the local STL frame without moving any
collision shapes or cameras. The arm is actuated during the measurement.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.experiment import run

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/research/trials/rail-window-astra-001"


def dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def distances_mm(points, triangles):
    """Minimum distances to faces, including edges and degenerate triangles."""
    a, b, c = triangles.transpose(1, 0, 2)
    u, v = b - a, c - a
    normal = np.cross(u, v)
    norm2 = dot(normal, normal)
    s_axis, t_axis = np.cross(v, normal), np.cross(normal, u)
    edges = [
        (x, y - x, 1 / np.maximum(1e-28, dot(y - x, y - x))) for x, y in ((a, b), (b, c), (c, a))
    ]
    out = np.empty(len(points))
    for i in range(0, len(points), 128):
        p = points[i : i + 128, None, :]
        d = p - a
        s, t = dot(d, s_axis), dot(d, t_axis)
        inside = (norm2 > 1e-28) & (s >= 0) & (t >= 0) & (s + t <= norm2)
        d2 = np.where(inside, dot(d, normal) ** 2 / np.maximum(1e-28, norm2), np.inf)
        for start, edge, inverse in edges:
            offset = p - start
            delta = offset - np.clip(dot(offset, edge) * inverse, 0, 1)[..., None] * edge
            np.minimum(d2, dot(delta, delta), out=d2)
        out[i : i + len(p)] = np.sqrt(d2.min(axis=1)) * 1000
    return out


class Sample:
    def __init__(self):
        self.trace = []
        self.points = []
        self.forces = []
        self.wrench = np.empty(6)

    def bind(self, m):
        self.handle = m.geom("handle").id
        mesh = m.mesh("finger_graphite").id
        self.pads = {}
        for side in ("left", "right"):
            mask = (
                (m.geom_bodyid == m.body("jaw_" + side).id)
                & (m.geom_type == mj.mjtGeom.mjGEOM_MESH)
                & (m.geom_dataid == mesh)
            )
            (visual,) = np.flatnonzero(mask)
            self.pads[m.geom("pad_" + side).id] = visual
        v = m.mesh_vertadr[mesh]
        f = m.mesh_faceadr[mesh]
        vertices = m.mesh_vert[v : v + m.mesh_vertnum[mesh]].astype(np.float64)
        self.triangles = vertices[m.mesh_face[f : f + m.mesh_facenum[mesh]]]

    def __call__(self, t):
        m, d = t.model, t.data
        if not self.trace:
            self.bind(m)
        self.trace.append((d.qpos[0] * 1000, t.force))
        for i, c in enumerate(d.contact):
            a, b = c.geom
            pad = b if a == self.handle else a if b == self.handle else None
            if pad not in self.pads:
                continue
            mj.mj_contactForce(m, d, i, self.wrench)
            if self.wrench[0] <= 0:
                continue
            g = self.pads[pad]
            self.points.append((c.pos - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3))
            self.forces.append(self.wrench[0])

    def summary(self):
        if not self.points:
            raise ValueError("No jaw contact captured")
        mm = distances_mm(np.array(self.points), self.triangles)
        return {
            "points": len(mm),
            "max_mm": round(float(mm.max()), 7),
            "median_mm": round(float(np.median(mm)), 7),
            "load_weighted_mm": round(float(np.average(mm, weights=self.forces)), 7),
            "over_1_mm": int(np.sum(mm > 1)),
        }


def compare(seed, dt):
    if seed not in (0, 1):
        raise ValueError("Use the first direct rail pair")
    row = json.loads((ARCHIVE / f"reversing-rail-{seed:04}" / "episode.json").read_bytes())
    actions = [step["action"] for step in row["trajectory"]]
    result = {
        "seed": seed,
        "integration_ms": 1000 * dt / 4,
        "commands_sha256": hashlib.sha256(json.dumps(actions).encode()).hexdigest(),
    }
    histories = []
    for fitted, label in [(False, "urdf"), (True, "fitted")]:
        probe = Sample()
        r = run(
            "reversing-rail",
            seed,
            3,
            interface="servo",
            model="audit",
            rgb=True,
            actions=actions,
            joint_profile=row.get("joint_profile"),
            fitted_pads=fitted,
            dt=dt,
            on_step=probe,
        )
        if r["physics"]["external"] or r["physics"]["warnings"]:
            raise ValueError("Invalid simulation")
        result[label] = {
            **probe.summary(),
            "scene": r["scene"],
            "reason": r["reason"],
            "peak_hand_n": r["physics"]["peak_hand_force_n"],
            "impulse_ns": r["normal_impulse_ns"],
        }
        if not fitted and dt == 0.002:
            result["archive_differences"] = [
                k
                for k in (
                    "scene",
                    "reason",
                    "physics",
                    "trajectory",
                    "final",
                    "journey",
                    "pad_history",
                )
                if r[k] != row[k]
            ]
        histories.append(np.array(probe.trace))
    a, b = histories
    n = min(len(a), len(b))
    delta = b[:n] - a[:n]
    width = round(10 / result["integration_ms"])
    avg = np.convolve(delta[:, 1], np.ones(width) / width, "valid")
    result.update(
        max_cart_shift_mm=round(float(abs(delta[:, 0]).max()), 7),
        max_load_change_n=round(float(abs(delta[:, 1]).max()), 7),
        max_10ms_mean_change_n=round(float(abs(avg).max()), 7),
        load_change_above_3n_ms=round(
            float(np.sum(abs(delta[:, 1]) > 3) * result["integration_ms"]), 4
        ),
        common_ticks=n,
        extra_ticks=len(b) - len(a),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evidence = {
        "scope": "Every positive jaw-to-handle solver contact on two frozen Astra trajectories. Distances use the closest point on the visible graphite triangles. This checks simulation geometry only.",
        "results": [compare(seed, dt) for dt in (0.002, 0.001) for seed in (0, 1)],
    }
    with args.out.open("x") as stream:
        print(json.dumps(evidence, indent=2, allow_nan=False), file=stream)
