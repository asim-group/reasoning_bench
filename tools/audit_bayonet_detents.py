"""Verify the frozen Bayonet control actions and the feedback-matching audit."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from struct import pack

import mujoco as mj
import numpy as np
from lab.bayonet import layout
from lab.experiment import _public_state, run, sense, servo_observation


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


class Trace:
    def __init__(self):
        self.hash = sha256()
        self.obs = []
        self.count = 0
        self.terminal = None
        self.w = np.empty(6)

    def frame(self, t):
        if hasattr(self, "lugs"):
            return
        m = t.model
        self.lugs = {m.geom(f"lug{i}").id for i in (0, 1)}
        self.seats = {i for i in range(m.ngeom) if m.geom(i).name.startswith(("pocket", "decoy"))}
        old = t.act

        def act(a):
            if self.terminal is None:
                self.obs.append(
                    digest(
                        dict(
                            prompt=t.design.prompt,
                            **_public_state(sense(t), True),
                            **servo_observation(t),
                        )
                    )
                )
            return old(a)

        t.act = act

    def step(self, t):
        if self.terminal is not None:
            return
        d = t.data
        self.count += 1
        self.hash.update(d.qpos.tobytes())
        self.hash.update(d.qvel.tobytes())
        self.hash.update(pack("d", t.force))
        self.hash.update(d.efc_force.tobytes())
        if -d.qpos[0] > 0.0055:
            return
        for i, (a, b) in enumerate(d.contact.geom):
            if b in self.lugs:
                a, b = b, a
            if a in self.lugs and b in self.seats:
                mj.mj_contactForce(t.model, d, i, self.w)
                if self.w[0] > 0.05:
                    self.terminal = round(float(self.w[0]), 6)
                    break


def trial(seed, dt, actions):
    s, angle, _k = layout(seed, 3)
    trace = Trace()
    r = run(
        "bayonet",
        seed,
        3,
        interface="servo",
        camera_only=True,
        model="replay",
        actions=actions,
        dt=dt,
        on_frame=trace.frame,
        on_step=trace.step,
    )
    return {
        "seed": seed,
        "step_us": dt * 125000,
        "sign": s,
        "goal_deg": angle,
        "outcome": r["reason"],
        "steps": trace.count,
        "obs_count": len(trace.obs),
        "public_sha256": digest(trace.obs),
        "physical_sha256": trace.hash.hexdigest(),
        "first_seat_n": trace.terminal,
        "peak_hand_n": r["physics"]["peak_hand_force_n"],
        "final_angle": r["final"]["measurements"]["yaw_deg"],
    }


def verify(file, limit):
    report = json.loads(Path(file).read_text())
    for row in report["rows"][:limit]:
        sign = row["sign"]
        actions = [q.copy() for q in report["commands"]["positive" if sign == 1 else "negative"]]
        if row["target"] == "near":
            yaw = report["near_q7_rad"][str(sign * min(row["goal_deg"]))]
            for q, v in zip(actions[4:], yaw, strict=True):
                q[6] = v
        for i, seed in enumerate(row["seeds"]):
            data = trial(seed, row["step_us"] / 125000, actions)
            for key in (
                "sign",
                "steps",
                "first_seat_n",
                "obs_count",
                "public_sha256",
                "physical_sha256",
                "step_us",
                "goal_deg",
                "outcome",
                "peak_hand_n",
            ):
                expected = row[key][i] if isinstance(row[key], list) else row[key]
                if data[key] != expected:
                    raise ValueError((seed, key, expected, data[key]))
            print(seed, row["target"], data["step_us"], data["outcome"], flush=True)


if __name__ == "__main__":
    verify(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
