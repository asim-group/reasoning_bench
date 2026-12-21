"""Replay frozen Bayonet trajectories and check pin clearance independently.

    python -m tools.audit_bayonet_ledge --trials docs/research/trials --out ledge.json

The two pins and guides are symmetric about Z. Work in the frame of a single
guide box. The centre line runs from radius 18 to 35 mm. Up to 45 degrees from
the guide, the nearest point to its inner corner lies on that segment. Beyond
45 degrees use the conservative 45-degree clearance. This is a geometric check
of simulated poses, not a sensor or a real-world force calibration.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.bayonet_load import fixture, pattern
from lab.experiment import run

RUNS = {"bayonet-ledge-astra-001": range(128, 130), "bayonet-ledge-001": range(128, 136)}
DEFAULT = Path(__file__).resolve().parents[1] / "docs/research/trials"


def clearance(angle, height, centre, half_width, bottom, top):
    """Pin-axis distance to nominal sector minus radius, exact near contact."""
    delta = np.deg2rad(np.minimum(np.abs(angle - centre), 45))
    lateral = np.maximum(30 * np.sin(delta) - half_width * np.cos(delta), 0)
    vertical = np.maximum(np.maximum(bottom - height, height - top), 0)
    return np.hypot(lateral, vertical) - 3.5


def geometry(states, side, code):
    """Calculate clearance, first crossing height and a swept lower bound."""
    z = 96 + 1000 * states[:, 0]
    angle = side * np.rad2deg(states[:, 1])
    if angle.min() < -45 or angle.max() > 120:
        raise ValueError("Unexpected trajectory outside gallery")
    # Any point on the pin axis travels by at most this much given linear
    # interpolation of travel and yaw. Distance to the fixed box is 1-Lipschitz.
    span = np.hypot(np.diff(z), 35 * np.diff(states[:, 1]))
    result = {}
    for i, centre in enumerate((17, 44)):
        bottom, top = (52, 85.7) if code & (1 << i) else (88.2, 96)
        for key, a, width, lo, hi in (
            (f"ledge{i}", centre - 4.5, 2.0, 87.1, 87.9),
            (f"gate{i}", centre, 1.2, bottom, top),
        ):
            gap = clearance(angle, z, a, width, lo, hi)
            crosses = np.flatnonzero((angle[:-1] < a) & (angle[1:] >= a))
            height = None
            if len(crosses):
                j = crosses[0]
                u = (a - angle[j]) / (angle[j + 1] - angle[j])
                height = round(float(z[j] + u * (z[j + 1] - z[j])), 5)
            result[key] = {
                "min_mm": round(float(gap.min()), 6),
                "swept_mm": round(float((gap[:-1] + gap[1:] - span).min() / 2), 6),
                "cross_z_mm": height,
            }
    return result


class Trace:
    def __init__(self, firm=False):
        self.firm = firm
        self.states = []
        self.contact = {}
        self.w = np.empty(6)
        self.seat = []
        self.lug_pen = 0.0

    def start(self, t):
        if self.states:
            return
        m = t.model
        self.states.append(t.data.qpos[:2].copy())
        self.lugs = {m.geom(f"lug{i}").id for i in [0, 1]}
        self.features = {}
        for i in range(m.ngeom):
            name = m.geom(i).name
            if name.startswith(("ledge", "gate")):
                group, number = name.split("_")
                self.features[i] = group[:-1] + number
                if self.firm:
                    # Only the guide obstacles change. Priority selects the
                    # 1 ms time constant instead of mixing with the 4 ms lug.
                    m.geom_priority[i] = 1
                    m.geom_solref[i, 0] = 0.001
            elif name.startswith(("cover", "cap", "base", "wrong", "divider", "end")):
                self.features[i] = name.rstrip("0123456789_")

    def step(self, t):
        d = t.data
        self.states.append(d.qpos[:2].copy())
        self.seat.append(sum(t.on_step.gauge.vertical))
        active = {}
        for j, (a, b) in enumerate(d.contact.geom):
            if b in self.lugs:
                a, b = b, a
            if a not in self.lugs:
                continue
            c = d.contact[j]
            self.lug_pen = max(self.lug_pen, -float(c.dist) * 1000)
            if b not in self.features:
                continue
            key = self.features[b]
            mj.mj_contactForce(t.model, d, j, self.w)
            record = self.contact.setdefault(
                key,
                {
                    "cmd": t.used,
                    "peak_n": 0.0,
                    "impulse_mns": 0.0,
                    "pen_mm": 0.0,
                    "solref_ms": float(c.solref[0]) * 1000,
                },
            )
            record["pen_mm"] = max(record["pen_mm"], -float(c.dist) * 1000)
            active[key] = active.get(key, 0.0) + float(self.w[0])
        for key, value in active.items():
            record = self.contact[key]
            record["peak_n"] = max(record["peak_n"], value)
            record["impulse_mns"] += value * t.dt * 1000

    def summary(self, seed, step):
        g = geometry(np.asarray(self.states), fixture(seed)[0], pattern(seed))
        n = round(5 / step)
        s = np.r_[0, np.cumsum(self.seat)]
        load = float(np.max(s[n:] - s[:-n]) / n)
        return {
            "geometry": g,
            "contacts": {
                k: {a: round(b, 6) for a, b in v.items()} for k, v in self.contact.items()
            },
            "peak_lug_pen_mm": round(self.lug_pen, 6),
            "peak_5ms_seat_n": round(load, 5),
        }


def rollout(seed, recording, dt, track):
    if (recording["seed"], recording["level"], recording["task"], recording["interface"]) != (
        seed,
        3,
        "bayonet",
        "servo",
    ):
        raise ValueError("Expected an archived level 3 Bayonet servo episode")
    actions = [row["action"] for row in recording["trajectory"]]
    r = run(
        "bayonet",
        seed,
        3,
        interface="servo",
        camera_only=True,
        model="replay",
        actions=actions,
        joint_profile=recording.get("joint_profile"),
        dt=dt,
        on_frame=track.start,
        on_step=track.step,
    )
    if r["scene"] != recording["scene"] or r["physics"]["warnings"] or r["physics"]["external"]:
        raise ValueError(f"Scene mismatch or invalid physics for {seed}")
    if (
        not track.firm
        and dt == 0.002
        and (r["reason"] != recording["reason"] or r["trajectory"] != recording["trajectory"])
    ):
        raise ValueError(f"Original motion did not reproduce for {seed}")
    return r


def replay(seed, recording, dt, firm=False):
    track = Trace(firm)
    r = rollout(seed, recording, dt, track)
    return {
        "step_ms": r["integration_ms"],
        "firm": firm,
        "outcome": r["reason"],
        "hand_n": r["physics"]["peak_hand_force_n"],
        "final": r["final"]["measurements"],
        **track.summary(seed, r["integration_ms"]),
    }


def document(cases):
    """Make nominal geometry and solver evidence directly comparable."""
    for case in cases:
        for replayed in case["replays"]:
            # Raw geometry is evaluated at the nominal dimensions. Rounding
            # positions to seven significant figures in MJCF costs <0.1 µm.
            mismatch = 0.0
            for key, gap in replayed["geometry"].items():
                contact = replayed["contacts"].get(key, {})
                sampled = max(0.0, -gap["min_mm"])
                mismatch = max(mismatch, abs(sampled - contact.get("pen_mm", 0.0)))
            replayed["max_depth_difference_mm"] = round(mismatch, 6)
    return {
        "scope": "Frozen Bayonet actuator replays in simulation. No policy reruns. The nominal replay checks every archived command and resulting numerical pose.",
        "variant": "Firm sets the two gates and ledges on both sides to a 1 ms solver time constant instead of 4 ms. Arms, pins and seats are unchanged.",
        "geometry": "Pin-axis distance to each nominal box minus 3.5 mm. A positive swept margin above 0.0001 mm confirms separation under linear yaw and travel interpolation, allowing for MJCF rounding. A nonpositive bound alone does not establish contact. Heights are at the first positive crossing of each guide centre.",
        "contacts": "Summed normal forces on both pins for each obstacle. Cmd is the first contact command, impulse covers the executed steps only. Peak 5 ms seat load measures vertical support. Depth difference compares peak solver penetration with sampled guide overlap, including the final integrated pose.",
        "cases": cases,
    }


def save(path, cases):
    report = document(cases)
    lines = [
        json.dumps(k) + ": " + json.dumps(v, allow_nan=False)
        for k, v in report.items()
        if k != "cases"
    ]
    records = ",\n".join(json.dumps(case, allow_nan=False, separators=(",", ":")) for case in cases)
    path.write_text("{\n" + ",\n".join(lines) + ',\n"cases": [\n' + records + "\n]\n}\n")


class ShallowContact:
    """Check all shallow contacts separately from the benchmark's flat-face predicate."""

    def __init__(self, firm):
        self.firm = firm
        self.w = np.empty(6)
        self.samples = []
        self.commands = []

    def start(self, t):
        if hasattr(self, "pocket"):
            return
        m = t.model
        self.pocket = {i for i in range(m.ngeom) if m.geom(i).name.startswith("pocket")}
        self.pins = {m.geom(f"lug{i}").id for i in (0, 1)}
        if self.firm:
            for i in self.pocket:
                m.geom_priority[i] = 1
                m.geom_solref[i, 0] = 0.001

    def step(self, t):
        normal = vertical = pen = flat = nz = 0.0
        for i, (a, b) in enumerate(t.data.contact.geom):
            sign = 1
            if b in self.pins:
                a, b, sign = b, a, -1
            if a not in self.pins or b not in self.pocket:
                continue
            c = t.data.contact[i]
            mj.mj_contactForce(t.model, t.data, i, self.w)
            normal += self.w[0]
            vertical += sign * (self.w[:3] @ c.frame.reshape(3, 3)[:, 2])
            pen = max(pen, -c.dist * 1000)
            nz = max(nz, sign * c.frame[2])
            if sign * c.frame[2] >= 0.99999:
                flat += self.w[0]
        self.commands.append(t.used)
        self.samples.append((normal, vertical, pen, flat, nz))

    def summary(self, step):
        samples = np.asarray(self.samples)
        active = samples[:, 0] > 0.05
        normal, vertical, pen, flat, nz = samples.max(axis=0).round(6).tolist()
        return {
            "commands": np.unique(np.asarray(self.commands)[active]).tolist(),
            "loaded_ms": step * int(active.sum()),
            "impulse_mns": round(step * float(np.sum(samples[:, 0])), 6),
            "peak_normal_n": normal,
            "peak_vertical_n": vertical,
            "max_penetration_mm": pen,
            "peak_flat_normal_n": flat,
            "max_normal_z": nz,
        }


def rim_report(path):
    raw = path.read_bytes()
    episode = json.loads(raw)
    measurements = []
    for firm, dt in [(False, 0.002), (True, 0.002), (False, 0.001)]:
        trace = ShallowContact(firm)
        r = rollout(128, episode, dt, trace)
        measurements.append(
            {
                "step_ms": r["integration_ms"],
                "firm_shallow": firm,
                "outcome": r["reason"],
                "first_committed_seat": r["lock"]["load"]["first_seat"],
                **trace.summary(r["integration_ms"]),
            }
        )
    return {
        "scope": "Astra 128 archived actions. Both pins combined on shallow faces only. Duration above 0.05 N. Flat means the normal points upward toward the seat with Z component at least 0.99999. The firm variant shortens the shallow contact time constant from 4 ms to 1 ms.",
        "sha256": sha256(raw).hexdigest(),
        "replays": measurements,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--run", type=Path, help="Audit all recorded seeds in one level 3 Ledge or Grip run."
    )
    source.add_argument(
        "--rim-only",
        action="store_true",
        help="Measure shallow rim loading on Astra 128 separately.",
    )
    args = parser.parse_args()
    if args.rim_only:
        report = rim_report(args.trials / "bayonet-ledge-astra-001/bayonet-0128/episode.json")
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return
    cases = []
    runs = RUNS
    if args.run:
        manifest = json.loads((args.run / "run.json").read_bytes())
        seeds = manifest["seeds"]
        if not seeds or any(type(s) is not int or s < 128 for s in seeds):
            parser.error("Expected Bayonet seeds from 128")
        args.trials = args.run.parent
        runs = {args.run.name: seeds}
    for folder, seeds in runs.items():
        for seed in seeds:
            raw = (args.trials / folder / f"bayonet-{seed:04d}" / "episode.json").read_bytes()
            recording = json.loads(raw)
            rows = []
            for dt, firm in [(0.002, False), (0.001, False), (0.001, True)]:
                row = replay(seed, recording, dt, firm)
                rows.append(row)
                print(folder, seed, row["step_ms"], firm, row["outcome"], flush=True)
            cases.append(
                {
                    "run": folder,
                    "seed": seed,
                    "sha256": sha256(raw).hexdigest(),
                    "gate_bits": pattern(seed),
                    "replays": rows,
                }
            )
    save(args.out, cases)


if __name__ == "__main__":
    main()
