"""Local Blind Brake reference sensitivity study, independent of benchmark scores.

Run with .venv/bin/python tools/continuous_lab.py --out runs/continuous/physics
Create OUT/STOP to pause after the current pair. Remove it before resuming.
All perturbation bands are engineering stress tests, not measured tolerances.
"""

import argparse
import fcntl
import json
import math
import os
import time
import xml.etree.ElementTree as ET
from collections import Counter
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random

import mujoco as mj
import numpy as np
from lab.blind_brake import build
from lab.core import Trial
from lab.experiment import dump, joint_library, support_loads, telemetry

VERSION = "blind-brake-sensitivity-v2"
CONDITIONS = tuple((level, seed) for level in (3, 2, 1) for seed in range(8)) + tuple(
    (3, seed) for seed in range(8, 16)
)


def parameters(index):
    """Cover 32 conditions every cycle, with common random numbers for each twin pair."""
    pair = index // 2
    rng = Random(f"{VERSION}-{pair}")
    family = ("combined", "friction", "mass", "bumper")[(pair + index // len(CONDITIONS)) % 4]

    def factor(group, spread):
        return round(rng.uniform(1 - spread, 1 + spread), 6) if family in (group, "combined") else 1

    return {
        "family": family,
        "friction": factor("friction", 0.12),
        "amber_mass": factor("mass", 0.07),
        "blue_mass": factor("mass", 0.07),
        "time_constant": factor("bumper", 0.20),
        "damping_ratio": factor("bumper", 0.10),
    }


def perturb(design, factors):
    """Recompile each free puck so inertia, gravity and collision parameters agree."""
    root = ET.fromstring(f"<scene>{design.world}</scene>")
    for body in root.findall("body"):
        color = body.attrib["name"].split("_")[-1]
        core = next(g for g in body.findall("geom") if float(g.attrib["mass"]) > 0)
        core.set("mass", str(float(core.attrib["mass"]) * factors[color + "_mass"]))
        mu, torsion, rolling = core.attrib["friction"].split()
        core.set("friction", f"{float(mu) * factors['friction']} {torsion} {rolling}")
        bumper = body.find("geom[@name]")
        tau, damping = map(float, bumper.attrib["solref"].split())
        bumper.set(
            "solref", f"{tau * factors['time_constant']} {damping * factors['damping_ratio']}"
        )
    return replace(design, world="".join(ET.tostring(g, encoding="unicode") for g in root))


def _hold_failure(trial, step):
    """Capture the first rejected sample before a later step can hide motion."""
    data = trial.data
    pucks = {}
    for name in ("rear_amber", "rear_blue", "front_amber", "front_blue"):
        body = data.body(name)
        pucks[name] = {
            "xyz_mm": (1000 * body.xpos).round(5).tolist(),
            "up_z": float(body.xmat[8]),
            "speed_mm_s": float(1000 * np.linalg.norm(body.cvel[3:])),
            "spin_rad_s": float(np.linalg.norm(body.cvel[:3])),
        }
    return {
        "elapsed_ms": round(1000 * trial.dt * step, 6),
        "contacts_valid": bool(trial._contacts_valid),
        "hand_force_n": float(trial.force),
        "tip_z_mm": float(1000 * trial.arm.tip(data)[2]),
        "grade": bool(trial.design.grade(data)),
        "pucks": pucks,
    }


def replay(design, actions, dt, *, hold=None):
    with closing(Trial(design, dt=dt)) as trial:
        trial.budget = len(actions)
        for action in actions:
            if trial.error:
                break
            trial.act(action)
        held = True
        if hold is not None:
            hold.update(steps=0, failed_steps=0, first_failure=None)
        for _ in range(round(0.25 / trial.dt)):
            if trial.error:
                break
            trial._step()
            accepted = bool(trial.success() and trial.arm.tip(trial.data)[2] >= 0.08)
            if hold is not None:
                hold["steps"] += 1
                if not accepted:
                    hold["failed_steps"] += 1
                    if held:
                        hold["first_failure"] = _hold_failure(trial, hold["steps"])
            held &= accepted
        if not np.isfinite(trial.data.qpos).all() or not np.isfinite(trial.data.qvel).all():
            raise FloatingPointError("Nonfinite terminal state")
        physics = telemetry(trial)
        residual = support_loads(trial)["max_relative_residual"]
        invalid = []
        if trial.error:
            invalid.append(trial.error)
        for key, failed in {
            "warnings": physics["warnings"],
            "external": physics["external"],
            "no_contact": not trial.contacts,
            "speed": physics["peak_speed_ratio"] > 1,
            "penetration": physics["penetration_mm"] > 2,
            "hand_loaded": physics["final_hand_force_n"] > 0.05,
            "support_residual": residual > 0.01,
        }.items():
            if failed:
                invalid.append(key)
        xy = (trial.data.body("front_blue").xpos[:2] * 1000).round(4).tolist()
        return {
            "integration_ms": trial.dt * 1000,
            "landing_mm": xy,
            "error_mm": round(math.dist(xy, trial.initial["target_mm"]), 4),
            "held": held if not invalid else None,
            "invalid": invalid,
            "support_residual": residual,
            "normal_impulse_ns": round(float(trial.normal_impulse), 6),
            "physics": physics,
        }


def _plane_cylinder_mm(model, data, ids):
    """Signed overlap from the cylinder support function at the contact-generation pose."""
    plane, cylinder = ids
    if model.geom_type[cylinder] == mj.mjtGeom.mjGEOM_PLANE:
        plane, cylinder = cylinder, plane
    if (
        model.geom_type[plane] != mj.mjtGeom.mjGEOM_PLANE
        or model.geom_type[cylinder] != mj.mjtGeom.mjGEOM_CYLINDER
    ):
        return None
    normal = data.geom_xmat[plane, 2::3]
    axis = data.geom_xmat[cylinder, 2::3]
    radius, half_height = model.geom_size[cylinder, :2]
    # A cross product preserves tiny tilts even when the dot product rounds to one.
    extent = half_height * abs(axis @ normal) + radius * np.linalg.norm(np.cross(axis, normal))
    height = (data.geom_xpos[cylinder] - data.geom_xpos[plane]) @ normal
    return round(float(1000 * (extent - height)), 8)


def _trace_bumper(design, trace):
    """Track the deepest overlap anywhere on the rig and the front bumper impulse."""

    def bind(model):
        check = design.contact_rule(model)
        amber, blue = (model.geom(f"front_{color}_bumper").id for color in ("amber", "blue"))
        bodies = model.geom_bodyid[[amber, blue]]
        dofs = model.body_dofadr[bodies]
        force = np.zeros(6)
        closest = 0.0
        trace.update(
            deepest_contact=None,
            front_bumper_x_impulse_ns=0.0,
            blue_exit_x_m_s=None,
            separation_speed_m_s=None,
        )

        def watch(data):
            nonlocal closest
            valid = check(data)
            # Trial calls us after mj_step only when contacts are present.
            distances = data.contact.dist
            k = int(distances.argmin())
            if distances[k] < closest:
                closest = float(distances[k])
                ids = data.contact[k].geom
                mj.mj_contactForce(model, data, k, force)
                trace["deepest_contact"] = {
                    "step_end_s": round(data.time, 7),
                    "bodies": [model.body(model.geom_bodyid[g]).name for g in ids],
                    "geoms": [model.geom(g).name or f"geom-{g}" for g in ids],
                    "penetration_mm": round(-1000 * closest, 4),
                    "normal_force_n": round(float(force[0]), 5),
                }
                overlap = _plane_cylinder_mm(model, data, ids)
                if overlap is not None:
                    trace["deepest_contact"]["analytic_overlap_mm"] = overlap
            first, second = data.contact.geom.T
            pairs = ((first == amber) & (second == blue)) | ((first == blue) & (second == amber))
            for i in np.flatnonzero(pairs):
                mj.mj_contactForce(model, data, i, force)
                if force[0] <= 0:
                    continue
                # The contact frame maps world vectors into the contact basis.
                # MuJoCo reports force on the second geom. Integrate on blue.
                fx = force[:3] @ data.contact[i].frame.reshape(3, 3)[:, 0]
                sign = 1 if second[i] == blue else -1
                trace["front_bumper_x_impulse_ns"] += float(sign * fx * model.opt.timestep)
                # Sample the free-joint velocities at the last loaded step.
                # Relative center separation and receiver exit velocity differ.
                axis = data.xpos[bodies[1]] - data.xpos[bodies[0]]
                relative = data.qvel[dofs[1] : dofs[1] + 3] - data.qvel[dofs[0] : dofs[0] + 3]
                trace["separation_speed_m_s"] = float(relative @ axis / np.linalg.norm(axis))
                trace["blue_exit_x_m_s"] = float(data.qvel[dofs[1]])
            return valid

        return watch

    return replace(design, contact_rule=bind)


def _resolution(a, b, target, radius):
    """Compare the two finest landings with the nearer radial score boundary."""
    shift = math.dist(a["landing_mm"], b["landing_mm"])
    margin = min(abs(math.dist(r["landing_mm"], target) - radius) for r in (a, b))
    reasons = []
    if a["invalid"] or b["invalid"]:
        reasons.append("invalid")
    elif a["held"] != b["held"]:
        reasons.append("classification_flip")
    if shift > margin:
        reasons.append("shift_exceeds_margin")
    return {
        "unresolved": bool(reasons),
        "reasons": reasons,
        "radius_mm": radius,
        "finest_shift_mm": round(shift, 6),
        "smaller_radial_margin_mm": round(margin, 6),
    }


def sample(index, *, refine=False):
    if type(index) is not int or index < 0:
        raise ValueError("Expected a nonnegative sample index")
    level, seed = CONDITIONS[index % len(CONDITIONS)]
    # Preserve the original stroke on resume and when refining earlier journal entries.
    nominal = build("blind-brake", seed, level, original_reference=True)
    with closing(Trial(nominal)) as trial:
        library = joint_library(trial, privileged=True)
        actions = [v for name in nominal.reference for v in library[name]]
        scene = trial.scene_hash
    factors = parameters(index)
    design = perturb(nominal, factors)
    if refine:
        # Keep original run records intact so they can be compared verbatim
        # against a previously completed journal pair.
        impacts, holds = [], []

        def inspect(scene, dt):
            trace = {"integration_ms": 1000 * dt / scene.substeps}
            impacts.append(trace)
            hold = {"integration_ms": trace["integration_ms"]}
            holds.append(hold)
            return replay(_trace_bumper(scene, trace), actions, dt, hold=hold)

        a, b = [inspect(design, dt) for dt in (0.002, 0.001)]
    else:
        a, b = [replay(design, actions, dt) for dt in (0.002, 0.001)]
    shift = math.dist(a["landing_mm"], b["landing_mm"])
    if a["invalid"] or b["invalid"]:
        status = "invalid"
    elif a["held"] != b["held"] or shift > 2:
        status = "step_sensitive"
    else:
        status = "held" if a["held"] else "missed"
    result = {
        "version": VERSION,
        "index": index,
        "seed": seed,
        "level": level,
        "nominal_scene": scene,
        "commands_sha256": sha256(json.dumps(actions).encode()).hexdigest(),
        "factors": factors,
        "status": status,
        "step_shift_mm": round(shift, 4),
        "runs": [a, b],
    }
    if refine:
        # A diagnostic must preserve the initial classification and commands.
        result["refinement"] = [inspect(replace(design, substeps=n), 0.001) for n in (8, 16)]
        result["impacts"] = impacts
        result["holds"] = holds
        result["resolution"] = _resolution(
            *result["refinement"], trial.initial["target_mm"], trial.initial["radius_mm"]
        )
    return result


def worker(out, hours=24, interval=45, samples=None):
    if not (math.isfinite(hours) and hours > 0 and math.isfinite(interval) and interval >= 0):
        raise ValueError("Expected finite positive hours and nonnegative interval")
    if samples is not None and samples < 1:
        raise ValueError("Expected a positive sample limit")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stop = out / "STOP"
    end = time.monotonic() + hours * 3600
    totals, families = Counter(), Counter()
    summary = {
        "study": VERSION,
        "scope": "Fixed private reference under simulated perturbations. No policy scores.",
        "counts": totals,
        "families": families,
        "pairs": 0,
        "updated_unix": None,
        "max_valid_step_shift_mm": 0,
    }

    def ingest(row):
        if row["version"] != VERSION or row["index"] != summary["pairs"]:
            raise ValueError(
                "Incompatible or nonsequential journal, use a separate output directory"
            )
        totals[row["status"]] += 1
        families[row["factors"]["family"]] += 1
        if row["status"] != "invalid":
            summary["max_valid_step_shift_mm"] = max(
                summary["max_valid_step_shift_mm"], row["step_shift_mm"]
            )
        summary["pairs"] += 1
        summary["updated_unix"] = row["finished_unix"]
        summary["last"] = {k: row[k] for k in ("index", "level", "seed", "status", "step_shift_mm")}

    with (out / "journal.jsonl").open("a+b") as journal:
        fcntl.flock(journal, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal.seek(0)
        while True:
            pos = journal.tell()
            line = journal.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                journal.truncate(pos)
                break
            ingest(json.loads(line))
        started = summary["pairs"]
        while not stop.exists() and time.monotonic() < end:
            row = sample(summary["pairs"])
            row["finished_unix"] = int(time.time())
            encoded = json.dumps(row, allow_nan=False, separators=(",", ":"))
            journal.write((encoded + "\n").encode())
            journal.flush()
            os.fsync(journal.fileno())
            ingest(row)
            dump(out / "summary.json", summary)
            if samples is not None and summary["pairs"] - started >= samples:
                break
            wake = min(end, time.monotonic() + interval)
            while not stop.exists() and (delay := wake - time.monotonic()) > 0:
                time.sleep(min(delay, 1))
        dump(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/continuous/physics"))
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--interval", type=float, default=45)
    parser.add_argument("--samples", type=int, help="Limit new pairs this invocation")
    parser.add_argument(
        "--refine-index",
        type=int,
        help="Inspect one sample at four resolutions without writing to the journal",
    )
    options = vars(parser.parse_args())
    idx = options.pop("refine_index")
    print(
        json.dumps(
            worker(**options) if idx is None else sample(idx, refine=True),
            indent=2,
            allow_nan=False,
        )
    )
