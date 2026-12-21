"""Audit two Shuttle misses and their controls using archived camera decisions.

    python -m tools.audit_rail_release runs/continuous/rail-shuttle-transfer-001 \
        runs/continuous/rail-fitted-001 --out runs/continuous/rail-physics-0436/release.json

Replay the whole simulation at each resolution. Only the recorded decision
frames are used. No new rendering, model inference, tuning or hardware data.
"""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.experiment import run
from PIL import Image

from examples.rail_shuttle import OpenFirst, Policy

MISSES = (90, 66)
CONTROLS = (89, 91)


def commands(folder, row):
    """Check both image decisions and require exactly one extra opening command."""
    one, staged = Policy(), OpenFirst()
    original, alternative, digests = [], [], []
    if len(row["trajectory"]) != 8:
        raise ValueError("Expected eight original Shuttle actions")
    for i, (call, entry) in enumerate(zip(row["calls"], row["trajectory"], strict=True)):
        obs = {"prompt": row["prompt"]}
        if i in (0, 5):
            data = (folder / f"observation-{i}-1.png").read_bytes()
            digest = sha256(data).hexdigest()
            if digest != call["image_sha256"][1]:
                raise ValueError(f"Side image mismatch at decision {i}")
            digests.append(digest)
            with Image.open(BytesIO(data)) as frame:
                obs["rgb_side"] = np.asarray(frame)
        action = one.act(obs)
        if action != call["response"] or action != entry["action"]:
            raise ValueError(f"Recorded joint command mismatch at {i}")
        original.append(action)
        alternative.append(staged.act(obs))
    alternative.append(staged.act({}))
    opening = [*original[6][:7], 48, 110]
    if alternative != [*original[:7], opening, original[7]]:
        raise ValueError("Unexpected change outside the opening command")
    return original, alternative, digests


class Release:
    """Observe signed contributions to driver momentum on each solver step."""

    def __init__(self):
        self.samples = []

    def __call__(self, t):
        m, d = t.model, t.data
        if t.used < 8:
            self.initial = float(d.qvel[2])
            return
        if not self.samples:
            if (
                mj.mj_isSparse(m)
                or m.joint("drive").dofadr[0] != 2
                or m.ntendon != 1
                or m.tendon("drive_slot").id != 0
            ):
                raise ValueError("Unexpected Shuttle transmission or Jacobian")
            self.mass = float(m.body_subtreemass[m.body("driver").id])
            self.damping = float(m.dof_damping[2])
            self.handle = m.geom("handle").id
            self.pads = [m.geom("pad_" + side).id for side in ("left", "right")]
        # Rows of J map qvel into constraint space. J^T f also accounts for
        # tangential contact loads and the transmission's signed gearing.
        jac = d.efc_J.reshape(-1, m.nv)[:, 2]
        limit = d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_TENDON
        slot = jac[limit] @ d.efc_force[limit]
        pads = [0.0, 0.0]
        for c in d.contact:
            if c.efc_address < 0 or self.handle not in c.geom:
                continue
            other = c.geom[1] if c.geom[0] == self.handle else c.geom[0]
            rows = slice(c.efc_address, c.efc_address + c.dim)
            pads[self.pads.index(other)] += jac[rows] @ d.efc_force[rows]
        self.samples.append((d.qvel[2], slot, *pads))

    def metrics(self, result):
        dt = result["integration_ms"] / 1000
        data = np.asarray(self.samples)
        # Exclude the 250 ms grade. An interrupted hold has no recorded
        # duration, so refuse to conflate it with a withdrawal.
        if result["success"]:
            data = data[: -round(0.250 / dt)]
        elif result["trajectory"][-1]["after"] != result["final"]:
            raise ValueError("Cannot isolate a partially completed hold")
        if not len(data):
            raise ValueError("Missing release samples")
        v, slot, pads = data[:, 0], data[:, 1], data[:, 2:]
        previous = np.r_[self.initial, v[:-1]]
        # implicitfast evaluates viscous drag at the end velocity.
        impulse = dt * (pads.sum(axis=1) + slot - self.damping * v)
        error = float(np.max(abs(self.mass * (v - previous) - impulse)))
        if not np.isfinite(error) or error > 1e-10:
            raise ValueError("Unaccounted driver impulse")
        loaded = abs(pads) > 0.001
        if not loaded[0].all():
            raise ValueError("Expected both pads loaded at withdrawal onset")
        last = np.flatnonzero(loaded.any(axis=1))[-1]
        force = float(pads[last].sum())
        return {
            "pad_impulse_mns": (1000 * dt * pads.sum(axis=0)).round(6).tolist(),
            "pad_recontacts": np.sum(loaded[1:] & ~loaded[:-1], axis=0).tolist(),
            "peak_abs_slot_n": round(float(abs(slot).max()), 6),
            "slot_impulse_mns": round(float(slot.sum() * dt * 1000), 6),
            "last_pad_step": {
                "end_ms": round(float(last + 1) * dt * 1000, 6),
                "force_n": round(force, 6),
                "impulse_mns": round(force * dt * 1000, 6),
                "before_mm_s": round(float(previous[last]) * 1000, 6),
                "after_mm_s": round(float(v[last]) * 1000, 6),
            },
            "commit_mm_s": round(float(v[-1]) * 1000, 6),
            "max_step_balance_error_ns": error,
        }


def replay(row, actions, *, half=False):
    probe = Release()
    result = run(
        "reversing-rail",
        row["seed"],
        3,
        dt=0.001 if half else 0.002,
        interface="servo",
        actions=actions,
        joint_profile=row.get("joint_profile"),
        model=row["model"],
        rgb=True,
        camera_only=True,
        fitted_pads=row.get("fitted_pads", False),
        on_step=probe,
    )
    if result["scene"] != row["scene"] or result["integration_ms"] != (0.125 if half else 0.25):
        raise ValueError("Shuttle scene or integration step changed")
    if result["physics"]["warnings"] or result["physics"]["external"]:
        raise ValueError("Invalid simulation")
    if [v["action"] for v in result["trajectory"]] != actions:
        raise ValueError("Incomplete motor replay")
    if len(actions) == 8 and not half:
        for key in (
            "trajectory",
            "journey",
            "physics",
            "final",
            "reason",
            "success",
            "normal_impulse_ns",
            "pad_history",
        ):
            if result[key] != row[key]:
                raise ValueError(f"Original simulation mismatch in {key}")
    return {
        "integration_ms": result["integration_ms"],
        "reason": result["reason"],
        "terminal_mm_s": result["journey"]["driver_mm_s"],
        "elapsed_ms": result["journey"]["elapsed_ms"],
        **probe.metrics(result),
    }


def audit(folder, seed):
    case = folder / f"reversing-rail-{seed:04}"
    raw = (case / "episode.json").read_bytes()
    row = json.loads(raw)
    if (
        (row["task"], row["level"], row["seed"]) != ("reversing-rail", 3, seed)
        or row["model"] != "custom/rail_shuttle.py:Policy"
        or not row["camera_only"]
        or row["interface"] != "servo"
        or row.get("fitted_pads", False) != (seed == 66)
    ):
        raise ValueError("Expected the original Shuttle servo capture and pad profile")
    one, staged, images = commands(case, row)
    output = {
        "seed": seed,
        "fitted_pads": seed == 66,
        "episode_sha256": sha256(raw).hexdigest(),
        "scene_sha256": row["scene"],
        "decision_images_sha256": images,
    }
    for label, actions in (("Policy", one), ("OpenFirst", staged)):
        output[label] = {
            "commands_sha256": sha256(json.dumps(actions).encode()).hexdigest(),
            "measurements": [
                replay(row, actions, half=half)
                for half in ((False, True) if seed in MISSES else (False,))
            ],
        }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transfer", type=Path)
    parser.add_argument("fitted", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "scope": (
            "MuJoCo simulation diagnostic only. Both controllers use the stored reset and "
            "return images. Each replay starts at reset. Signed forces and speeds follow "
            "driver X. The window runs from command eight through withdrawal, excluding "
            "the hold. Pad arrays are left then right. A recontact resumes above 1 mN "
            "in absolute X load. The last pad step reports the net impulse of that step. "
            "Terminal speeds include any completed 250 ms hold."
        ),
        "cases": [audit(args.fitted if s == 66 else args.transfer, s) for s in MISSES + CONTROLS],
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
