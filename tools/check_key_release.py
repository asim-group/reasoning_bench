"""Diagnose the archived Astra keyhole-track 128 near miss entirely offline.

Run python tools/check_key_release.py --out runs/key-release.json.
Use --trials runs/continuous for a local copy of the archived servo episode.
Add --hold to stop after pickup and measure 30 seconds with fixed joint targets.
The four original replays and all counterfactuals use the public runner. No
images, new policy requests or edits to the archived decisions are needed.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from lab.core import Trial, scene
from lab.experiment import run
from lab.keyhole_track import build, layout

ARCHIVE = Path("key-turn-servo-001/keyhole-track-0128/episode.json")
TASK = "keyhole-track"
CASES = {
    "original": "Frozen 24-command sequence. A replay exhausts the plan where Astra stopped.",
    "centered_handle": "Cancel the upright moment with 37 g of the 42 g handle at local Y=+10 mm.",
    "centered_foot": "Cancel the same moment with 60 g of the 74 g shoe at local Y=+7/6 mm.",
    "approx": "Original key with MuJoCo diagexact disabled.",
    "centered_handle_approx": "Handle insert with diagexact disabled.",
    "centered_foot_approx": "Shoe insert with diagexact disabled.",
    "tighter": "Close to 32 mm instead of 34 mm throughout the grasp.",
    "longer": "Add 3 seconds to the final traverse (command 21).",
    "impratio_100": "Raise MuJoCo friction-to-normal impedance ratio from 10 to 100. Same commands and friction coefficients.",
    "toward": "Perturb joints 2, 4 and 6 by (+0.75, +1, -0.25) mrad in commands 22 and 23.",
    "away": "Use the opposite joint perturbation in commands 22 and 23.",
}


def inputs(episode, case):
    actions = [step["action"].copy() for step in episode["trajectory"]]
    if case == "tighter":
        for a in actions[2:22]:
            a[7] = 32
    elif case == "longer":
        actions[20][-1] += 3000
    elif case in ("toward", "away"):
        # A near-horizontal displacement. dq2 - dq4 - dq6 = 0 preserves wrist pitch.
        for a in actions[21:23]:
            for joint, delta in ((1, 0.00075), (3, 0.001), (5, -0.00025)):
                a[joint] = round(a[joint] + (delta if case == "toward" else -delta), 8)
    return actions


def source(design, case):
    xml = scene(design)
    if not (case.startswith("centered_") or case.endswith("approx") or case == "impratio_100"):
        return xml
    root = ET.fromstring(xml)
    if case.startswith("centered_"):
        body = root.find(".//body[@name='key']")
        # Two distinct passive mass distributions give the same total mass,
        # COM and collision surfaces. Recompile to get the corresponding inertias.
        if case.startswith("centered_handle"):
            body.find("geom[@material='key_handle']").set("mass", ".005")
            size, pos, mass = ".012 .004 .013", "0 .010 .102", ".037"
        else:
            body.find("geom[@material='key_shoe']").set("mass", ".014")
            size, pos, mass = ".017 .0057 .0048", f"0 {0.014 * 0.005 / 0.060} 0", ".060"
        ET.SubElement(
            body,
            "geom",
            type="box",
            size=size,
            pos=pos,
            mass=mass,
            conaffinity="0",
            contype="0",
            rgba="0 0 0 0",
        )
    if case.endswith("approx"):
        root.find("option/flag").set("diagexact", "disable")
    if case == "impratio_100":
        root.find("option").set("impratio", "100")
    return ET.tostring(root, encoding="unicode")


def rounded(values):
    return [round(float(v), 6) for v in values]


def roll(rotation):
    return np.degrees(np.arctan2(rotation[2, 1], rotation[2, 2]))


class Probe:
    """Observe the distal stem at the same sample as the handle and fingers."""

    def __init__(self):
        self.snapshots = {}
        self.events = {}
        self.contacts = set()
        self.roof_ns = self.roof_peak = 0.0
        self.force = np.zeros(6)

    def begin(self, slug, index, t):
        self.t = t
        self.key = t.data.body("key")
        self.base = t.model.body("baseplate").id
        self.canopy = t.model.body("canopy").id
        b = t.model.body("key")
        self.mass = float(b.mass[0])
        self.com = rounded(1000 * b.ipos)
        axes = np.empty(9)
        mj.mju_quat2Mat(axes, b.iquat)
        axes = axes.reshape(3, 3)
        self.iyz = round(float((axes @ np.diag(b.inertia) @ axes.T)[1, 2]), 12)
        self.torque = round(float(b.ipos[1] * self.mass * t.model.opt.gravity[2] * 1000), 6)
        start, _, _, self.y, _, _ = layout(128, 3)
        self.x = -start

    def snapshot(self):
        t = self.t
        k = self.key.xmat.reshape(3, 3)
        # Panda local -Y, -X, -Z coincide with the key X, Y, Z at an ideal grasp.
        hand = -t.data.xmat[t.arm.hand].reshape(3, 3)[:, [1, 0, 2]]
        stem = self.key.xpos * 1000
        tip = t.arm.tip(t.data) * 1000
        handle = stem + 102 * k[:, 2]
        return rounded(
            (
                t.data.time,
                tip[1] - self.y,
                handle[1] - self.y,
                stem[1] - self.y,
                stem[2],
                tip[2] - handle[2],
                roll(k),
                roll(hand),
                roll(hand.T @ k),
                t.force,
            )
        )

    def action(self, i, action):
        if i - 1 in (3, 4, 11, 13, 16, 20, 21, 22, 23):
            self.snapshots[i - 1] = self.snapshot()

    def frame(self, t):
        pass

    def step(self, t):
        if t.used < 22 or t.used > 23:
            return
        if t.used == 23 and t.force < 0.05 and "unloaded" not in self.events:
            self.events["unloaded"] = self.snapshot()
        if t.data.ncon:
            ids = t.model.geom_bodyid[t.data.contact.geom]
            if self.base in ids and "touchdown" not in self.events:
                self.events["touchdown"] = self.snapshot()
            if self.canopy in ids:
                load = 0.0
                for i, pair in enumerate(ids):
                    if self.canopy in pair and self.key.id in pair:
                        self.contacts.add(t.used)
                        mj.mj_contactForce(t.model, t.data, i, self.force)
                        load += self.force[0]
                self.roof_peak = max(self.roof_peak, load)
                self.roof_ns += load * t.dt

    def end(self, t, result):
        self.snapshots[t.used] = self.snapshot()
        p = self.key.xpos * 1000
        self.xyz = rounded((p[0] - self.x, p[1] - self.y, p[2] - 13))
        r = self.key.xmat.reshape(3, 3)
        self.angle = round(float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))), 6)
        del self.t


def measure(job):
    path, case, ms = job
    episode = json.loads(path.read_bytes())
    design = build(TASK, 128, 3)
    design.substeps = round(2 / ms)
    actions = inputs(episode, case)
    observer = Probe()
    with (
        patch("lab.experiment.build", return_value=design),
        patch("lab.core.scene", side_effect=lambda d: source(d, case)),
    ):
        result = run(
            TASK,
            128,
            3,
            interface="servo",
            model="replay",
            actions=actions,
            dt=0.002,
            rgb=False,
            viewer=observer,
            on_step=observer.step,
        )
    actual = [r["action"] for r in result["trajectory"]]
    if actual != actions[: len(actual)] or result["integration_ms"] != ms:
        raise ValueError(f"Replay mismatch for {case} at {ms} ms")
    if case == "original" and ms == 1:
        for field in ("scene", "trajectory", "physics", "passage", "support_loads", "success"):
            if episode[field] != result[field]:
                raise ValueError(f"Archived {field} did not reproduce")
    p, g = result["physics"], result["passage"]
    return {
        "case": case,
        "integration_ms": ms,
        "commands_sha256": sha256(json.dumps(actions).encode()).hexdigest(),
        "scene_sha256": result["scene"],
        "key_mass_g": round(1000 * observer.mass, 6),
        "key_com_mm": observer.com,
        "key_iyz_kg_m2": observer.iyz,
        "upright_moment_mnm": observer.torque,
        "reason": result["reason"],
        "success": result["success"],
        "actions": len(actual),
        "gate_crossings": len(g["crossings"]),
        "gate_ns": g["gate_impulse_ns"],
        "roof_contact_commands_22_23": sorted(observer.contacts),
        "roof_peak_n_22_23": round(float(observer.roof_peak), 5),
        "roof_ns_22_23": round(float(observer.roof_ns), 7),
        "trace": observer.snapshots,
        "events": observer.events,
        "final_xyz_error_mm": observer.xyz,
        "final_angle_deg": observer.angle,
        "xy_margin_mm": round(2.4 - max(abs(v) for v in observer.xyz[:2]), 6),
        "tip_z_mm": result["final"]["tip_mm"][2],
        "base_n": sum(
            s["force_n"]
            for s in result["support_loads"]["vertical_contacts_n"]
            if s["support"] == "baseplate" and s["part"] == "key"
        ),
        "physics": p,
    }


def hold(job):
    """Isolate drift without touching the jig or executing the insertion."""
    path, case, ms = job
    design = build(TASK, 128, 3)
    design.substeps = round(2 / ms)
    actions = inputs(json.loads(path.read_bytes()), case)[:4]
    with (
        patch("lab.core.scene", side_effect=lambda d: source(d, case)),
        closing(Trial(design)) as t,
    ):
        probe = Probe()
        probe.begin(TASK, 1, t)
        for action in actions:
            t.act(action)
            if t.error:
                break
        before = probe.snapshot()
        t._settle(30)
        after = probe.snapshot()
        return {
            "case": case,
            "integration_ms": ms,
            "commands_sha256": sha256(json.dumps(actions).encode()).hexdigest(),
            "before": before,
            "after": after,
            "reason": t.error or "held",
            "physics": {
                "warnings": int(t.data.warning.number.sum()),
                "external": bool(t.external),
                "penetration_mm": round(float(t.penetration * 1000), 6),
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=Path("docs/research/trials"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--hold", action="store_true", help="Measure stationary drift after command 4"
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    path = args.trials / ARCHIVE
    episode = json.loads(path.read_bytes())
    if (
        episode["task"],
        episode["seed"],
        episode["level"],
        episode["interface"],
        len(episode["trajectory"]),
    ) != (TASK, 128, 3, "servo", 24):
        parser.error("Expected the archived Level 3 seed 128 servo rollout")
    jobs = [(path, "original", ms) for ms in (0.125, 0.25, 0.5, 1.0)]
    jobs += [(path, case, ms) for case in CASES if case != "original" for ms in (1.0, 0.5)]
    if args.hold:
        jobs = [
            (path, case, ms)
            for case in (
                "original",
                "centered_handle",
                "centered_foot",
                "centered_handle_approx",
                "centered_foot_approx",
                "impratio_100",
            )
            for ms in (1.0, 0.5)
        ]
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(hold if args.hold else measure, jobs))
    invalid = [
        [r["case"], r["integration_ms"]]
        for r in rows
        if r["physics"]["warnings"]
        or r["physics"]["external"]
        or r["reason"] == "invalid_physics"
        or (args.hold and (r["reason"] != "held" or r["after"][9] < 0.05 or r["after"][4] < 90))
    ]
    report = {
        "scope": (
            "Commands 1–4 only, then 30 seconds holding constant targets before entering the jig."
            if args.hold
            else "Offline replay and sensitivity, no new policy scores."
        ),
        "episode": str(ARCHIVE),
        "episode_sha256": sha256(path.read_bytes()).hexdigest(),
        "model": episode["model"],
        "recorded_reason": episode["reason"],
        "mujoco": mj.__version__,
        "cases": {case: CASES[case] for _, case, _ in jobs},
        "coordinates": "Command ends and contact events. Y errors are relative to 132 mm. XY margin is 2.4 mm minus the larger absolute stem error. Negative means outside.",
        "orientation": "Local X roll of the key, tool grasp frame and key relative to tool. Iyz is the YZ entry of the inertia tensor about the COM in key coordinates.",
        "events": "Touchdown is first base contact from command 22. Unloaded is first hand force below 0.05 N during command 23.",
        "trace_and_event_columns": [
            "seconds",
            "tip_dy_mm",
            "handle_dy_mm",
            "stem_dy_mm",
            "stem_z_mm",
            "tip_minus_handle_z_mm",
            "key_roll_deg",
            "hand_roll_deg",
            "relative_roll_deg",
            "hand_n",
        ],
        "invalid": invalid,
    }
    if args.hold:
        report.pop("events")
        report["coordinates"] = (
            "Before and after the stationary hold. Y errors are relative to the finish at 132 mm."
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        # Keep each trial on one line to make comparisons and diffs manageable.
        f.write(json.dumps(report, indent=2, allow_nan=False).removesuffix("\n}"))
        f.write(',\n  "runs": [\n    ')
        f.write(",\n    ".join(json.dumps(r, allow_nan=False, separators=(",", ":")) for r in rows))
        f.write("\n  ]\n}\n")
    for r in rows:
        print(
            r["case"],
            r["integration_ms"],
            r["reason"],
            r["after"][8] if args.hold else r["xy_margin_mm"],
        )
    if invalid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
