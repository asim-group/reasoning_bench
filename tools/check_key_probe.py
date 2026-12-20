"""Replay the two enclosed Keyhole Track failures offline, including swapped gates.

Run python tools/check_key_probe.py --out runs/key-probe.json. Use --trials
runs/continuous to read the working copies. The 10 ms channels are computed
after the run from the pad signals alone. They never influence a command.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.experiment import run

TAG = "key-feel-servo-001"


def peak_window(samples, dt):
    """Select across full overlapping 10 ms windows, resetting at each stroke."""
    n = round(0.010 / dt)
    if len(samples) < n:
        return None
    pads = np.array(samples)
    data = np.column_stack((pads, abs(pads[:, 0] - pads[:, 1])))
    total = np.vstack((np.zeros(3), np.cumsum(data, axis=0)))
    means = (total[n:] - total[:-n]) / n
    spread = abs(means[:, 0] - means[:, 1])
    i = int(spread.argmax())
    return {
        "end_ms": round((i + n) * dt * 1000, 4),
        "downward_n": means[i, :2].round(5).tolist(),
        "spread_n": round(float(spread[i]), 5),
        "max_mean_abs_difference_n": round(float(means[:, 2].max()), 5),
    }


class Probe:
    def __init__(self, source):
        self.next_call = {}
        count = 0
        for index, call in enumerate(source["calls"], 1):
            self.next_call[count] = index
            count += len(call["response"]["joints"])
        self.start = 9 if source["seed"] == 160 else 8
        self.rows = []
        self.force = np.zeros(6)

    def begin(self, slug, index, t):
        self.t = t
        m = t.model
        self.key = m.body("key").id
        self.shoe = m.body_geomadr[self.key]
        self.parts = {i: m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)}
        for i, k in enumerate(("shoe", "stem", "handle")):
            self.parts[self.shoe + i] = k
        for pad in t.arm.pads:
            self.parts[pad] = m.geom(pad).name

    def frame(self, t):
        pass

    def action(self, i, action):
        if i > self.start:
            self.finish()
        self.samples = []
        self.contacts = {}
        self.peak = 0.0
        self.peak_parts = {}
        self.start_tick = self.t.ticks

    def step(self, t):
        if t.used < self.start:
            return
        self.samples.append(t.pads.current[:, 1].copy())
        # Contact identity and load are diagnostic ground truth. They are never
        # supplied to peak_window or used to select which samples to include.
        loads = {}
        m, d = t.model, t.data
        for i, (a, b) in enumerate(d.contact.geom):
            if self.key not in (m.geom_bodyid[a], m.geom_bodyid[b]):
                continue
            if m.geom_bodyid[a] != self.key:
                a, b = b, a
            pair = f"{self.parts[a]}/{self.parts[b]}"
            mj.mj_contactForce(m, d, i, self.force)
            loads[pair] = loads.get(pair, 0.0) + float(self.force[0])
        if t.force > self.peak:
            self.peak = t.force
            self.peak_parts = {k: round(v, 5) for k, v in loads.items() if v}
        ms = (t.ticks - self.start_tick) * t.dt * 1000
        for pair, load in loads.items():
            if load <= 0 or "/pad_" in pair:
                continue
            row = self.contacts.setdefault(pair, [ms, ms, 0.0, 0.0, 0.0])
            row[1] = ms
            row[2] += 1000 * t.dt
            row[3] = max(row[3], load)
            row[4] += load * t.dt

    def finish(self):
        t = self.t
        self.rows.append(
            {
                "command": t.used,
                "next_source_call": self.next_call.get(t.used),
                "duration_ms": round((t.ticks - self.start_tick) * t.dt * 1000, 4),
                "public_pad": t.pads.history[-1],
                "posthoc_10ms": peak_window(self.samples, t.dt),
                "contacts": {
                    k: [round(v, 6) for v in values] for k, values in self.contacts.items()
                },
                "peak_hand_n": round(float(self.peak), 5),
                "key_contact_n_at_hand_peak": self.peak_parts,
                "end_shoe_mm": (1000 * t.data.geom_xpos[self.shoe]).round(4).tolist(),
                "end_tip_mm": (1000 * t.arm.tip(t.data)).round(4).tolist(),
                "end_finger_mm": (1000 * t.data.qpos[-2:]).round(4).tolist(),
                "end_finger_actuator_n": t.data.actuator_force[-2:].round(4).tolist(),
            }
        )

    def end(self, t, record):
        if t.used >= self.start:
            self.finish()
        del self.t


def replay(episode, scene, dt, *, recenter=False):
    commands = [s["action"].copy() for s in episode["trajectory"]]
    if recenter:
        for a in commands[2:]:
            if a[7] != 18:
                raise ValueError("Unexpected grip setting in seed 161")
            a[7] = 34
    probe = Probe(episode)
    result = run(
        "keyhole-track",
        scene,
        3,
        interface="servo",
        model="replay",
        actions=commands,
        dt=dt,
        rgb=False,
        viewer=probe,
        on_step=probe.step,
    )
    if scene == episode["seed"] and not recenter and dt == 0.002:
        for field in ("trajectory", "scene", "physics", "passage", "pad_history", "reason"):
            if episode[field] != result[field]:
                raise ValueError(f"Nominal replay differs from archive in {field}")
    if [r["action"] for r in result["trajectory"]] != commands[: len(result["trajectory"])]:
        raise ValueError("Command prefix mismatch")
    return {
        "source": episode["seed"],
        "destination": scene,
        "grip_control": recenter,
        "commands_sha256": sha256(json.dumps(commands).encode()).hexdigest(),
        "integration_ms": result["integration_ms"],
        "outcome": result["reason"],
        "physics": result["physics"],
        "passage": result["passage"],
        "commands": probe.rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=Path("docs/research/trials"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new file")
    digests = {}
    results = []
    for seed in (160, 161):
        raw = (args.trials / TAG / f"keyhole-track-{seed:04d}" / "episode.json").read_bytes()
        e = json.loads(raw)
        if (e["seed"], e["task"], e["level"], e["interface"]) != (
            seed,
            "keyhole-track",
            3,
            "servo",
        ):
            raise ValueError("Unexpected recorded task or control mode")
        digests[seed] = sha256(raw).hexdigest()
        for dt in (0.002, 0.001):
            results.append(replay(e, seed, dt))
            results.append(replay(e, seed ^ 1, dt))
            if seed == 161:
                results.append(replay(e, seed, dt, recenter=True))
    invalid = [
        i
        for i, r in enumerate(results)
        if r["physics"]["warnings"] or r["physics"]["external"] or r["outcome"] == "invalid_physics"
    ]
    report = {
        "scope": "Offline replay of fixed Astra actions. Swaps and aperture controls are diagnostics only. No new scores.",
        "archive": TAG,
        "episode_sha256": digests,
        "mujoco": mj.__version__,
        "focus": "From command 9 for source 160, command 8 for 161. All times are relative to command start.",
        "grip_control": "For 161 only, change aperture from 18 to 34 mm from command 3. Preserve joint angles and durations.",
        "public_pad": "Original pad resolution before encoder quantization. next_source_call identifies a subsequent request in the original sequence. Null includes terminal and batched commands.",
        "posthoc_10ms": "Every full 10 ms window at integration rate. spread_n is max absolute difference of pad means, with left/right downward readings at that peak. max_mean_abs_difference_n averages absolute differences before maximizing. Both use only pad forces.",
        "contacts": "Positive non-pad normal loads on the key, summed by part pair at each step.",
        "contact_columns": ["first_ms", "last_ms", "active_ms", "peak_n", "impulse_ns"],
        "invalid_run_indices": invalid,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False).removesuffix("\n}"))
        f.write(',\n  "runs": [\n    ')
        f.write(
            ",\n    ".join(json.dumps(r, separators=(",", ":"), allow_nan=False) for r in results)
        )
        f.write("\n  ]\n}\n")
    for row in results:
        print(
            row["source"],
            row["destination"],
            row["integration_ms"],
            row["grip_control"],
            row["outcome"],
        )
    if invalid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
