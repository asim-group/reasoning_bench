"""Replay the malformed final batch of enclosed Keyhole Track 193 offline.

Run python tools/check_key_transient.py --out runs/rejection.json.
Only the archived replies are used. The production validator and contact
limits stay active. No network, renderer or new policy decisions are needed.
"""

import argparse
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from lab import experiment
from lab.core import RATES

ARCHIVE = Path("key-feel-servo-003/keyhole-track-0193/episode.json")
FOCUS = (7, 8, 9, 14, 15, 16, 18, 22, 23, 24, 25)


def vector(x):
    return np.round(x, 5).tolist()


class Recorder:
    """Collect diagnostic geometry and the actual post-command sensor reports separately."""

    def __init__(self, replies):
        self.replies = iter(replies)
        self.sensors = {}
        self.samples = {}
        self.canopy = {}
        self.force = np.zeros(6)
        self.speed = 0.0

    def reply(self, model, role, prompt, schema, images, **kwargs):
        # Capture the precision and timing the public prompt actually supplies.
        spec = json.loads(prompt)
        if "measurements" in spec["observation"]:
            raise ValueError("Unexpected object measurements")
        i = len(spec["history"])
        if i in FOCUS:
            self.sensors[i] = {
                "opening_mm": spec["observation"]["opening_mm"],
                **spec["pad_history"][-1],
            }
        return next(self.replies), "archived"

    def begin(self, slug, index, t):
        self.t = t
        m = t.model
        self.names = [m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
        self.key = t.data.body("key")
        shoe = m.body_geomadr[self.key.id]
        self.names[shoe : shoe + 3] = ["shoe", "stem", "handle"]
        self.joints = [m.joint(j).name for j in m.dof_jntid[-9:]]
        self.limits = m.jnt_range[m.dof_jntid[-2:], 1] * 1000

    def action(self, i, command):
        self.snapshot()
        self.start = self.t.ticks
        self.loads = {}
        self.peak = 0
        self.peak_parts = {}

    def waiting(self):
        pass

    def frame(self, t):
        pass

    def step(self, t):
        if t.peak_speed > self.speed:
            self.speed = t.peak_speed
            v = t.data.qvel[-9:]
            j = int(np.argmax(abs(v) / RATES))
            self.speed_peak = {
                "command": t.used,
                "command_ms": round((t.ticks - self.start) * t.dt * 1000, 3),
                "axis": self.joints[j],
                "measured": round(float(v[j]), 6),
                "rating": float(RATES[j]),
            }
        if t.used not in FOCUS:
            return
        d, m = t.data, t.model
        ms = (t.ticks - self.start) * t.dt * 1000
        parts = {}
        for i, (a, b) in enumerate(d.contact.geom):
            if m.geom_bodyid[b] == self.key.id:
                a, b = b, a
            pair = f"{self.names[a]}/{self.names[b]}"
            mj.mj_contactForce(m, d, i, self.force)
            if self.force[0] > 0:
                parts[pair] = parts.get(pair, 0.0) + float(self.force[0])
                if pair == "stem/canopy" and (t.used == 8 or t.error):
                    contact = d.contact[i]
                    self.canopy.setdefault(t.used, []).append(
                        [
                            round(ms, 3),
                            *vector(contact.pos * 1000),
                            round(float(-contact.dist * 1000), 7),
                            round(float(self.force[0]), 5),
                        ]
                    )
        if t.force > self.peak:
            self.peak = t.force
            self.peak_parts = {k: round(v, 5) for k, v in parts.items()}
        for name, load in parts.items():
            if name.startswith("handle/pad_"):
                continue
            row = self.loads.setdefault(name, [ms, ms, 0.0, 0.0, 0.0])
            row[1] = ms
            row[2] += 1000 * t.dt
            row[3] = max(row[3], load)
            row[4] += load * t.dt

    def snapshot(self):
        t = self.t
        if t.used not in FOCUS:
            return
        k = self.key
        tilt = np.degrees(np.arccos(np.clip(k.xmat[-1], -1, 1)))
        row = {
            "stem_mm": vector(k.xpos * 1000),
            "tip_mm": vector(t.arm.tip(t.data) * 1000),
            "tilt_deg": round(float(tilt), 5),
            "jaw_mm": vector(t.data.qpos[-2:] * 1000),
            "actuator_n": vector(t.data.actuator_force[-2:]),
            "contacts": {k: [round(float(x), 8) for x in v] for k, v in self.loads.items()},
        }
        if t.used in (15, 23):
            row.update(hand_peak_n=round(float(self.peak), 5), at_peak_n=self.peak_parts)
        if t.error:
            row.update(stall_ms=round(t.stall * t.dt * 1000, 3))
            row["overtravel_mm"] = vector(np.maximum(0, t.data.qpos[-2:] * 1000 - self.limits))
        if t.used in self.canopy:
            row["roof_points"] = self.canopy[t.used]
        self.samples[t.used] = row

    def end(self, t, record):
        self.snapshot()
        del self.t


def replay(episode, substeps, *, repair):
    replies = [deepcopy(c["response"]) for c in episode["calls"]]
    if repair:
        replies[-1]["joints"][0][7] = episode["trajectory"][-1]["action"][7]
    observer = Recorder(replies)
    design = experiment.build("keyhole-track", 193, 3, None)
    design.substeps = substeps
    # Keep the 100 Hz servo clock. Only the integration resolution changes.
    with (
        patch.object(experiment, "build", return_value=design),
        patch.object(experiment, "picture", return_value=b""),
        patch.object(experiment.agents, "ask", observer.reply),
    ):
        result = experiment.run(
            "keyhole-track",
            193,
            3,
            interface="servo",
            model="archive",
            rgb=True,
            camera_only=True,
            calls=episode["max_calls"],
            viewer=observer,
            on_step=observer.step,
        )
    steps = len(result["trajectory"])
    expected = [v for call in replies for v in call["joints"]]
    if [r["action"] for r in result["trajectory"]] != expected[:steps]:
        raise ValueError("Executed command mismatch")
    if result["scene"] != episode["scene"]:
        raise ValueError("Different scene from archive")
    if substeps == 2:
        if (
            result["trajectory"][:22] != episode["trajectory"]
            or result["pad_history"][:22] != episode["pad_history"]
        ):
            raise ValueError("Nominal prefix differs from archive")
        if not repair:
            for field in ("reason", "physics", "passage", "support_loads", "final", "success"):
                if episode[field] != result[field]:
                    raise ValueError(f"Nominal replay differs from archive in {field}")
    return {
        "integration_ms": result["integration_ms"],
        "repair_requested": repair,
        "batch_reached": len(result["calls"]) == len(replies),
        "executed": steps,
        "outcome": result["reason"],
        "physics": result["physics"],
        "speed_peak": observer.speed_peak,
        "upper_jaw_limits_mm": vector(observer.limits),
        "passage": result["passage"],
        "read_by_next_call": observer.sensors,
        "physics_by_command": observer.samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=Path("docs/research/trials"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new file")
    raw = (args.trials / ARCHIVE).read_bytes()
    episode = json.loads(raw)
    last = episode["calls"][-1]["response"]["joints"]
    if (
        (
            episode["task"],
            episode["seed"],
            episode["level"],
            episode["interface"],
            episode["sensor_profile"],
            episode["reason"],
        )
        != ("keyhole-track", 193, 3, "servo", "key-transient-v1", "invalid_action")
        or len(episode["trajectory"]) != 22
        or episode["trajectory"][-1]["action"][7] != 26
        or len(last) != 3
        or last[0][7:] != [1100, 1100]
    ):
        raise ValueError("Unexpected archive")
    rows = []
    for n, repair in ((2, False), (2, True), (4, True), (8, True), (16, True)):
        row = replay(episode, n, repair=repair)
        print(
            row["integration_ms"],
            repair,
            row["executed"],
            row["outcome"],
            row["speed_peak"],
            flush=True,
        )
        if not repair:
            # The entire unchanged nominal prefix is verified against the source above.
            row.pop("physics_by_command")
            row.pop("read_by_next_call")
        rows.append(row)
    report = {
        "scope": "Offline frozen replies, seed 193. No new scores or model requests. First row reproduces the archive. Later rows replace only the requested opening of command 23 by the preceding 26 mm. Rows ending before 23 also reproduce the unedited failure at that step.",
        "archive": str(ARCHIVE),
        "source_sha256": sha256(raw).hexdigest(),
        "mujoco": mj.__version__,
        "archived_batch": last,
        "read_by_next_call": "Selected command numbers with a subsequent request. No within-command feedback. Sensor values use the public precision. Images excluded.",
        "physics_by_command": "Selected command endpoints. The stem position is its axis at flange height. Jaw values and contact labels are private diagnostics. at_peak_n sums positive normal loads by pair at peak hand load. Opposing contacts may cancel in the net force.",
        "contacts": "Positive normal loads except handle/pad, summed by part pair at each step. Times relative to command start.",
        "contact_columns": ["first_ms", "last_ms", "active_ms", "peak_n", "impulse_ns"],
        "roof_points": "Individual loaded stem/roof contacts in command 8 and at safety cutoff.",
        "roof_point_columns": ["ms", "x_mm", "y_mm", "z_mm", "penetration_mm", "normal_n"],
        "speed_peak": "Individual jaw speed in m/s or arm joint speed in rad/s. A rating exceedance is reported separately from the simulator stop conditions.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False).removesuffix("\n}"))
        f.write(',\n  "rows": [\n    ')
        f.write(",\n    ".join(json.dumps(r, separators=(",", ":"), allow_nan=False) for r in rows))
        f.write("\n  ]\n}\n")
    if any(
        r["physics"]["warnings"] or r["physics"]["external"] or r["outcome"] == "invalid_physics"
        for r in rows
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
