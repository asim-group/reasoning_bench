"""Audit Level 3 eccentric Keyhole Track using frozen Panda joint trajectories.

Run python tools/check_turn_physics.py --out runs/continuous/key-turn-physics/turn.jsonl
from the checkout. Each row gives the two integration steps for one command stream.
The entrance margin is the minimum signed shoe-to-plate distance during insertion.
The switch margin is the smaller projected side clearance during the height change.
Each crossing clearance uses the actual flange center and its rotated vertical extent.
These are private feasibility checks and counterexamples, independent of policy scores.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.core import Trial
from lab.experiment import joint_library, run
from lab.keyhole_track import build, eccentricity, layout, offset

TASK = "keyhole-track"
CONTROLS = ("no_turn", "reverse_offset", "wrong_order", "no_undo")


def commands(seed, case):
    # Only the planner changes. Each replay builds a fresh, unmodified test rig.
    design = build(TASK, seed ^ int(case == "wrong_order"), 3)
    path = design.reference_skills["route"]
    if case == "high_approach":
        x, y, _, gap, ms = path[0]
        path[0] = (x, y, 212, gap, ms)
    if case in ("no_turn", "reverse_offset"):
        # With no turn the foot's X offset vanishes. Center that attempt as well.
        x = offset(seed) - (eccentricity(seed) if case == "reverse_offset" else 0)
        for i in (4, 5):
            path[i] = (x, *path[i][1:])
        if case == "no_turn":
            design.reference_yaw["route"] = (0.0,) * len(path)
    elif case == "no_undo":
        design.reference_yaw["route"] = (0.0,) * 3 + (np.pi / 2,) * 9
    with closing(Trial(design)) as t:
        library = joint_library(t, privileged=True)
        return [v for name in design.reference for v in library[name]]


class Foot:
    """Track the brass box center independently of the runner's stem crossings."""

    def __init__(self, seed):
        self.x, self.y, self.bend, self.goal, sill, _ = layout(seed, 3)
        self.mid = offset(seed)
        self.side = 1 if self.x > 0 else -1
        self.high_first = self.side == sill
        self.events = []
        self.entry = self.switch = None
        self.unexpected = set()
        self.rubs = set()
        self.roof_peak = self.roof_impulse = self.roof_overlap = 0.0
        self.force = np.zeros(6)

    def begin(self, slug, index, t):
        m = t.model
        self.key = t.data.body("key")
        self.shoe = shoe = m.body_geomadr[self.key.id]
        self.center = t.data.geom_xpos[shoe]
        self.half = 1000 * m.geom_size[shoe]
        self.roof = m.body("canopy").id
        self.arm = m.geom_contype == 16
        pairs = self.arm[:, None] & (m.geom_bodyid[None, :] != self.key.id)
        pairs |= (m.geom_bodyid[:, None] == self.key.id) & (m.geom_bodyid[None, :] == self.roof)
        self.inspect = pairs | pairs.T
        self.tiles = np.flatnonzero((m.geom_bodyid == self.roof) & (m.geom_contype != 0))

    def frame(self, t):
        pass

    def action(self, i, action):
        pass

    def step(self, t):
        m, d = t.model, t.data
        # Distinguish hand collisions from incidental rubbing of the key on the plate.
        if d.ncon:
            geoms = d.contact.geom
            if self.inspect[geoms[:, 0], geoms[:, 1]].any():
                ids = m.geom_bodyid[geoms]
                load = 0.0
                for i, ((ga, gb), (a, b)) in enumerate(zip(geoms, ids, strict=True)):
                    if self.roof in (a, b) and self.key.id in (a, b):
                        part = (ga if a == self.key.id else gb) - self.shoe
                        self.rubs.add(("foot", "stem", "handle")[part])
                        mj.mj_contactForce(m, d, i, self.force)
                        load += self.force[0]
                        self.roof_overlap = max(self.roof_overlap, -1000 * d.contact.dist[i])
                    elif (self.arm[ga] and b != self.key.id) or (self.arm[gb] and a != self.key.id):
                        self.unexpected.add(f"{m.body(a).name}/{m.body(b).name}")
                self.roof_peak = max(self.roof_peak, load)
                self.roof_impulse += load * t.dt
        if t.used < 7 or len(self.events) == 2:
            return
        x, y, z = self.center * 1000
        r = self.key.xmat.reshape(3, 3)
        # Conservative axis-aligned half extents account for actual grip tilt.
        rx, _, rz = abs(r) @ self.half
        if z + rz >= 71 and z - rz <= 83 and abs(y - self.y) < 15:
            # A tilted corner can project outside the opening while clearing the slab.
            clearance = 1000 * min(
                mj.mj_geomDistance(m, d, self.shoe, tile, 0.01, None) for tile in self.tiles
            )
            self.entry = clearance if self.entry is None else min(self.entry, clearance)
        if abs(y - self.bend) > 9 or z + rz > 72:
            return
        if z + rz > 30 and z - rz < 46 and len(self.events) == 1:
            # The facing edges of the two gates are 28 mm apart.
            clearance = 14 - rx - abs(x - self.mid)
            self.switch = clearance if self.switch is None else min(self.switch, clearance)
        gate = 18 if not self.events else -18
        if self.side * (x - self.mid) <= gate:
            high = self.high_first != bool(self.events)
            self.events.append(
                {
                    "yaw_deg": round(float(np.degrees(np.arctan2(r[1, 0], r[0, 0]))), 4),
                    "z_mm": round(float(z), 4),
                    "clearance_mm": round(float(z - rz - 46 if high else 30 - z - rz), 4),
                }
            )

    def end(self, t, result):
        xyz = self.key.xpos * 1000
        self.z_error = abs(xyz[2] - 13)
        self.xy_error = max(abs(xyz[0] + self.x), abs(xyz[1] - self.goal))
        r = self.key.xmat.reshape(3, 3)
        self.angle = np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))
        self.stable = False
        if not result["success"]:
            return
        # Additional independent 250 ms coast after the runner's hold.
        for _ in range(round(0.25 / t.dt)):
            t._step()
            if not t.success() or t.arm.tip(t.data)[2] < 0.165 or not t.on_step.engaged:
                return
        self.stable = True


def measure(seed, actions, dt):
    probe = Foot(seed)
    row = run(
        TASK,
        seed,
        3,
        actions=actions,
        interface="joints",
        rgb=False,
        dt=dt,
        viewer=probe,
        on_step=probe.step,
    )
    actual = [r["action"] for r in row["trajectory"]]
    if actual != actions[: len(actual)] or row["integration_ms"] != 500 * dt:
        raise ValueError(f"Unexpected replay at {seed}, dt={dt}")
    p, g = row["physics"], row["passage"]
    return {
        "integration_ms": row["integration_ms"],
        "reason": row["reason"],
        "actions": len(actual),
        "warnings": p["warnings"],
        "external": p["external"],
        "unexpected_contacts": sorted(probe.unexpected),
        "roof_contacts": sorted(probe.rubs),
        "roof_peak_n": round(float(probe.roof_peak), 4),
        "roof_ns": round(float(probe.roof_impulse), 6),
        "roof_overlap_mm": round(float(probe.roof_overlap), 5),
        "penetration_mm": p["penetration_mm"],
        "peak_hand_n": p["peak_hand_force_n"],
        "peak_gate_n": g["peak_gate_normal_n"],
        "gate_ns": g["gate_impulse_ns"],
        "insertions": g["insertions"],
        "stem_crossings": len(g["crossings"]),
        "foot_crossings": probe.events,
        "entry_margin_mm": None if probe.entry is None else round(float(probe.entry), 4),
        "switch_margin_mm": None if probe.switch is None else round(float(probe.switch), 4),
        "final_xy_error_mm": round(float(probe.xy_error), 4),
        "final_z_error_mm": round(float(probe.z_error), 4),
        "tip_z_mm": row["final"]["tip_mm"][2],
        "final_hand_n": p["final_hand_force_n"],
        "final_rotation_deg": round(float(probe.angle), 4),
        "base_load_n": sum(
            c["force_n"]
            for c in row["support_loads"]["vertical_contacts_n"]
            if c["support"] == "baseplate" and c["part"] == "key"
        ),
        "extra_hold": probe.stable,
    }


def pair(job):
    seed, case = job
    actions = commands(seed, case)
    return {
        "seed": seed,
        "case": case,
        "mujoco": mj.__version__,
        "commands_sha256": sha256(json.dumps(actions).encode()).hexdigest(),
        "runs": [measure(seed, actions, dt) for dt in (0.002, 0.001)],
    }


def expected(case, r):
    """Distinguish physical obstruction from the final orientation check."""
    if r["warnings"] or r["external"] or r["unexpected_contacts"] or r["insertions"] != 1:
        return False
    if r["stem_crossings"] != len(r["foot_crossings"]):
        return False
    # The slot can guide the stem, but the shoe must clear the opening.
    if (r["entry_margin_mm"] or 0) <= 0 or set(r["roof_contacts"]) - {"stem"}:
        return False
    if case in ("no_turn", "reverse_offset", "wrong_order"):
        crossings = 0 if case == "wrong_order" else 1
        return (
            r["reason"] == "gate_limit"
            and r["stem_crossings"] == crossings
            and (r["gate_ns"] >= 0.5 or r["peak_gate_n"] >= 75)
        )
    if not (
        r["actions"] == 17
        and r["tip_z_mm"] >= 165
        and r["final_hand_n"] < 0.05
        and r["final_xy_error_mm"] <= 2.4
        and r["final_z_error_mm"] <= 0.3
        and abs(r["base_load_n"] / (0.213 * 9.81) - 1) < 0.01
        and r["stem_crossings"] == 2
        and all(e["clearance_mm"] > 0 and abs(e["yaw_deg"] - 90) < 2 for e in r["foot_crossings"])
        and (r["switch_margin_mm"] or 0) > 0
        and r["gate_ns"] == r["peak_gate_n"] == 0
    ):
        return False
    if case == "no_undo":
        return r["reason"] == "plan_ended" and r["final_rotation_deg"] > 85
    return r["reason"] == "success" and r["extra_hold"] and r["final_rotation_deg"] <= 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--high-approach", action="store_true", help="Repeat the 212 mm approach on seed 133"
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(s, "reference") for s in range(128, 144)]
    jobs += [(s, c) for s in (128, 129, 130, 131, 132, 135) for c in CONTROLS]
    if args.high_approach:
        jobs = [(133, "high_approach")]
    counts = {case: Counter() for _, case in jobs}
    failures = []
    with args.out.open("x") as f, ProcessPoolExecutor(2) as pool:
        for record in pool.map(pair, jobs):
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=f, flush=True)
            case = record["case"]
            for row in record["runs"]:
                counts[case][row["reason"]] += 1
                if not expected(case, row):
                    failures.append([record["seed"], case, row["integration_ms"]])
    print(json.dumps({"outcomes": counts, "unexpected": failures}))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
