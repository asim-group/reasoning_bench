"""Audit paired SO-101 Turnstile and Escapement episodes without new scores.

    python -m tools.check_turnstile RUN --out runs/turnstile.json
    python -m tools.check_turnstile RUN --out runs/forces.json --physics-only

The default renders reset and any common-history frames with different visual
poses. Add --swap-images to render all common-history frames and query the
bundled example with matched and exchanged RGB. Its outputs are compared with
the recorded increments without changing the replayed state. No API is used.
"""

import argparse
import hashlib
import json
from collections import deque
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from marble_maze.control import sensor_readings

from reasoning_bench.protocol import MARBLE, make_trial
from reasoning_bench.report import read_run


class Gate:
    """Sample the contact solution before the subsequent forward pass."""

    def __init__(self, t):
        self.trial = t
        self.advance = t._integrate
        m = t.model
        self.ball = m.body("ball").id
        self.pivot = m.body("turnstile").id
        self.vane = m.geom("vane").id
        self.angle = m.joint("check").qposadr[0]
        self.axis = int(np.argmin(m.body_pos[self.pivot, :2]))
        self.first = self.crossing = self.farthest = None
        self.low = self.high = self.impulse = self.peak = self.depth = 0.0
        self.force = np.empty(6)

    def step(self):
        t = self.trial
        self.advance()
        d, m = t.data, t.model
        dt = m.opt.timestep
        # The body transforms and contact forces belong to the beginning of
        # the interval. The angle in qpos has already advanced one step.
        time = round((d.time - dt) * 1000, 4)
        yaw = float(d.qpos[self.angle])
        self.low = min(self.low, yaw)
        self.high = max(self.high, yaw)
        offset = d.xpos[self.ball] - d.xpos[self.pivot]
        local = d.xmat[t.board].reshape(3, 3).T @ offset
        # Restrict travel to the final lane. A parallel corridor may also
        # cross the hinge plane. The ball center clears it at +6 mm.
        forward = 1000 * local[self.axis]
        if abs(local[1 - self.axis]) <= 0.012 and forward >= -30:
            if self.farthest is None or forward > self.farthest:
                self.farthest = float(forward)
            if self.crossing is None and forward >= 6:
                self.crossing = time
        for i, c in enumerate(d.contact):
            if self.vane not in c.geom or t.ball_geom not in c.geom:
                continue
            mj.mj_contactForce(m, d, i, self.force)
            normal = float(self.force[0])
            if normal <= 0:
                continue
            if self.first is None:
                self.first = time
            self.peak = max(self.peak, normal)
            self.impulse += normal * dt
            self.depth = max(self.depth, -c.dist)

    def summary(self):
        t = self.trial
        if t.reason == "invalid_physics" or t.data.warning.number.any():
            raise ValueError("Invalid turnstile dynamics")
        result = t.result()
        return {
            **{k: result[k] for k in ("reason", "steps", "time_s", "goal_error_mm", "dwell_ms")},
            "first_ball_vane_ms": self.first,
            "first_clear_ms": self.crossing,
            "max_forward_mm": None if self.farthest is None else round(self.farthest, 4),
            "angle_range_rad": [round(self.low, 6), round(self.high, 6)],
            "normal_impulse_mns": round(1000 * self.impulse, 6),
            "peak_normal_n": round(self.peak, 6),
            "penetration_mm": round(self.depth * 1000, 6),
        }


def packet(t):
    """Public feedback used by the example, with the same encoder and load bins."""
    robot = t.drive.joint_state(t.data)
    robot["target_rad"] = t.data.ctrl.tolist()
    obs = sensor_readings(
        t, {"robot": robot, "proprio": t.proprio(), "wrist_load_n": t.wrist_loads()}
    )
    obs["robot"].update(t.pad_readings(obs["robot"]["qpos"]))
    return {**obs, "grasped": t.grasped, "grips": t.closed.copy()}


def same_pose(a, b):
    return all(
        np.array_equal(getattr(a.data, name), getattr(b.data, name))
        for name in ("geom_xpos", "geom_xmat", "cam_xpos", "cam_xmat")
    )


def motor_error(prediction, command):
    if isinstance(prediction, str):
        return None
    return round(float(np.max(np.abs(np.asarray(prediction) - command))), 12)


class Timeline:
    """Compare only observations produced by identical preceding motor commands."""

    def __init__(self, actions, images, swap, policy=None, takeover=0):
        self.delta = {"action": None, "robot": None, "pose": None, "rgb": None}
        self.data = {"first_difference_step": self.delta, "rendered_pairs": 0}
        self.images, self.swap = images, swap
        self.actions = actions
        self.takeover = takeover
        self.history = deque(maxlen=2)
        if takeover:
            self.data["takeover_step"] = takeover
        if swap:
            from examples.turnstile_marble import EarlyRetreat, Policy, TimedPolicy

            # Two independent controllers per robot. The second sees the
            # opposite camera history but keeps its own proprioception.
            policies = {
                "turnstile_marble.py:Policy": Policy,
                "turnstile_marble.py:EarlyRetreat": EarlyRetreat,
                "turnstile_marble.py:TimedPolicy": TimedPolicy,
            }
            if policy not in policies:
                raise ValueError("RGB exchange requires a bundled Turnstile example")
            actor = policies[policy]
            self.actors = [[actor(), actor()] for _ in range(2)]
            self.data["image_swap"] = {"first_changed_command": None, "first_unmatched": None}

    def observe(self, a, b):
        step = a.steps
        if step < self.takeover - 2:
            return
        packets = [packet(a), packet(b)]
        if packets[0] != packets[1] and self.delta["robot"] is None:
            self.delta["robot"] = step
        equal = same_pose(a, b)
        if not equal and self.delta["pose"] is None:
            self.delta["pose"] = step
        commands = [trace[step] if step < len(trace) else None for trace in self.actions]
        if commands[0] != commands[1]:
            self.delta["action"] = step
        if not self.images or (equal and step and not self.swap and step > self.takeover):
            return
        frames = [a.image(), b.image()]
        self.data["rendered_pairs"] += 1
        diff = np.abs(frames[0].astype(np.int16) - frames[1]).max(axis=-1)
        if step == 0:
            self.data["reset_rgb_sha256"] = [
                hashlib.sha256(x.tobytes()).hexdigest() for x in frames
            ]
        if self.takeover and step == self.takeover:
            if len(self.history) != 2:
                raise ValueError("Incomplete handoff exposure history")
            self.data["handoff_rgb_sha256"] = [
                [
                    hashlib.sha256(frame[i].tobytes()).hexdigest()
                    for frame in (*self.history, frames)
                ]
                for i in range(2)
            ]
        if diff.any() and self.delta["rgb"] is None:
            self.delta["rgb"] = step
            self.data["first_rgb_change"] = {
                "pixels": int(np.count_nonzero(diff)),
                "over_two_levels": int(np.count_nonzero(diff > 2)),
                "max_delta": int(diff.max()),
            }
        if self.swap and step >= self.takeover and all(command is not None for command in commands):
            self.compare_predictions(step, packets, frames, commands)
        self.history.append(frames)

    def compare_predictions(self, step, packets, frames, commands):
        info = self.data["image_swap"]
        if info["first_changed_command"] is not None:
            return

        # The example receives just the fields it reads. Do not feed recorded
        # actions back as if they were fresh predictions after a divergence.
        def packet_for(robot, camera):
            obs = {**packets[robot], "rgb": frames[camera]}
            if self.takeover:
                obs.update(
                    start_at_gate=True,
                    step=step,
                    rgb_history=[frame[camera] for frame in self.history],
                )
            return obs

        pairs = [
            [actor.act(packet_for(i, i ^ j)) for j, actor in enumerate(actors)]
            for i, actors in enumerate(self.actors)
        ]
        errors = [motor_error(p[0], commands[i]) for i, p in enumerate(pairs)]
        if any(e is None or e > 1e-8 for e in errors) and info["first_unmatched"] is None:
            info["first_unmatched"] = step
        if any(p[0] != p[1] for p in pairs):
            info["first_changed_command"] = step
            info["own_max_error"] = errors
            info["swapped_vs_opposite_max_error"] = [
                motor_error(p[1], commands[1 - i]) for i, p in enumerate(pairs)
            ]


def start(stack, meta, case, row):
    t = make_trial(
        "servo",
        case.layout,
        task=MARBLE,
        robot=meta["robot"],
        arm=meta["arm"],
        camera_only=True,
        occlusion=meta["occlusion"],
        camera=meta.get("camera"),
        lighting=meta.get("lighting"),
        renderer=meta.get("renderer"),
        support=meta.get("support"),
        wrist_sensors=meta.get("wrist_sensors", False),
        union_deck=meta.get("union_deck", False),
    )
    stack.callback(t.close)
    if t.scene_hash != row["scene_sha256"]:
        raise ValueError(f"Changed scene for {case.id}")
    gate = Gate(t)
    stack.enter_context(patch.object(t, "_integrate", gate.step))
    return t, gate


def finish(t, gate, commands, *, hold):
    for command in commands[t.steps :]:
        if t.done:
            break
        t.step(command)
    result = gate.summary()
    if not hold:
        return result
    while not t.done and t.steps < t.step_limit:
        t.step([0.0] * 12)
    return {"crossed": result, "after_hold": gate.summary()}


def compare(meta, entries, *, images, swap):
    cases, rows = zip(*entries, strict=True)
    a, b = [c.layout for c in cases]
    if {a.gate, b.gate} != {-1, 1} or replace(a, gate=b.gate) != b:
        raise ValueError("Expected two physically matched layouts with opposite stops")
    commands = [row["actions"] for row in rows]
    takeover = 0
    if meta.get("start_at_gate"):
        from marble_maze.gate_start import counts

        takeover = counts(union_deck=meta.get("union_deck", False))[cases[0].seed]
        if commands[0][:takeover] != commands[1][:takeover]:
            raise ValueError("Unequal gate approach commands")
    timeline = Timeline(commands, images, swap, meta.get("policy"), takeover)
    results = []
    with ExitStack() as stack:
        pilots = [start(stack, meta, c, r) for c, r in entries]
        left, right = [t for t, _ in pilots]
        for k in range(min(map(len, commands)) + 1):
            if left.done or right.done:
                break
            timeline.observe(left, right)
            if k == min(map(len, commands)) or timeline.delta["action"] is not None:
                break
            for t, _ in pilots:
                t.step(commands[0][k])
        for i, (t, gate) in enumerate(pilots):
            direct = finish(t, gate, commands[i], hold=False)
            if any(direct[k] != rows[i][k] for k in ("steps", "reason", "dwell_ms")):
                raise ValueError(f"Matched replay changed for {cases[i].id}")
            results.append({"target": cases[i].id, "stop": cases[i].layout.gate, "matched": direct})
    for i, (case, row) in enumerate(entries):
        with ExitStack() as stack:
            t, gate = start(stack, meta, case, row)
            results[i]["source"] = cases[1 - i].id
            results[i].update(finish(t, gate, commands[1 - i], hold=True))
    return {"seed": cases[0].seed, **timeline.data, "traces": results}


def audit(folder, *, images=True, swap=False):
    folder = Path(folder)
    meta, rows, cases = read_run(folder)
    if (
        meta["task"] != MARBLE
        or meta.get("maze") not in {"turnstile", "escapement"}
        or meta["track"] != "servo"
        or not meta.get("camera_only")
        or (swap and not images)
    ):
        raise ValueError("Use a camera-only servo Turnstile or Escapement run")
    groups = {}
    for case, row in zip(cases, rows, strict=True):
        groups.setdefault(case.seed, []).append((case, row))
    return {
        "scope": "Offline replay. Crossed traces hold the final motor targets until termination or budget. A crossed failure only rejects that fixed sequence.",
        "frames": (
            "All common policy frames through the first different command, including both prior exposures at takeover."
            if swap
            else "Reset or takeover history, then frames whose visual poses differ."
            if images
            else "No RGB requested."
        ),
        "timeline": "Zero-based control ticks. Compare after identical prior actions. Null means no difference observed in the sampled history.",
        "source_sha256": hashlib.sha256((folder / "episodes.jsonl").read_bytes()).hexdigest(),
        "pairs": [compare(meta, items, images=images, swap=swap) for items in groups.values()],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--physics-only", action="store_true")
    group.add_argument("--swap-images", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    data = audit(args.folder, images=not args.physics_only, swap=args.swap_images)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        print(json.dumps(data, indent=2, allow_nan=False), file=stream)


if __name__ == "__main__":
    main()
