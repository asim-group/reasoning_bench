"""Attribute peak hand loads and test command transfer between concealed latches.

Replay maps each trajectory across the matching triplet, quartet or 3 × 3 matrix.
The comparison keeps the simulator's ordinary failure and hold rules.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.cli import _logs
from lab.experiment import run
from lab.keeper import PAIRED_CAMERAS, cohort, covered


class Loads:
    def __init__(self):
        self.peak = 0.0
        self.record = None
        self.force = np.zeros(6)

    def __call__(self, t):
        if t.force <= self.peak:
            return
        self.peak = t.force
        m, d = t.model, t.data
        by_surface = {}
        for i, c in enumerate(d.contact):
            a, b = c.geom
            if m.geom_contype[b] == 16:
                a, b = b, a
            if m.geom_contype[a] != 16:
                continue
            mj.mj_contactForce(m, d, i, self.force)
            if self.force[0] <= 0:
                continue
            surface = m.body(m.geom_bodyid[b]).name
            material = m.geom_matid[b]
            if material >= 0:
                surface += "/" + m.material(material).name
            by_surface[surface] = by_surface.get(surface, 0.0) + float(self.force[0])
        if not np.isclose(sum(by_surface.values()), self.peak):
            raise ValueError("Contact breakdown does not add up")
        self.record = {
            "tick": t.ticks,
            "command": t.used,
            "surface_n": {k: round(v, 5) for k, v in by_surface.items()},
            "travel_mm": round(float(d.joint("track_A").qpos[0] * 1000), 4),
            "depression_mm": round(float(-d.joint("spring_A").qpos[0] * 1000), 4),
        }


def replay(row, seed, dt):
    loads = Loads()
    actions = [step["action"] for step in row["trajectory"]]
    result = run(
        "spring-latch",
        seed,
        1,
        interface="servo",
        renderer=row.get("renderer", "mujoco"),
        pad_monitor=row.get("pad_monitor"),
        model="replay",
        actions=actions,
        dt=dt,
        rgb=False,
        on_step=loads,
    )
    if row["seed"] == seed and dt == 0.002:
        for field in (
            "trajectory",
            "scene",
            "initial",
            "final",
            "physics",
            "prompt",
            "success",
            "pad_history",
        ):
            if row[field] != result[field]:
                raise ValueError(f"Nominal replay mismatch for {seed} in {field}")
    if (
        result["physics"]["external"]
        or result["physics"]["warnings"]
        or result["reason"] == "invalid_physics"
    ):
        raise ValueError("Physics warning or external force")
    if result["physics"]["peak_hand_force_n"] != round(float(loads.peak), 3):
        raise ValueError("Peak load mismatch")
    return {
        "target": seed,
        "dt_ms": int(dt * 1000),
        "reason": result["reason"],
        "commands": len(result["trajectory"]),
        "peak_n": round(float(loads.peak), 3),
        "peak": loads.record,
    }


def check_frames(folder, rows):
    """Bind the camera exposures to actual decisions, including interrupted batches."""
    root = Path(folder)
    if not (root / "run.json").is_file():
        raise ValueError("Frame verification needs a complete run directory")
    seen = set()
    steps = {}
    exposures = 0
    for case, row in rows.items():
        step = 0
        steps[case] = []
        strokes = row["trajectory"]
        for call in row["calls"]:
            steps[case].append(step)
            hashes = call.get("image_sha256", [])
            if len(hashes) != (2 if row.get("renderer") in PAIRED_CAMERAS else 1):
                raise ValueError(f"Wrong number of camera exposures for {case}")
            exposures += len(hashes)
            for index, expected in enumerate(hashes):
                path = root / case / f"observation-{step}-{index}.png"
                # The compact archive stores only one copy of each unique PNG.
                if path.exists():
                    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                        raise ValueError(f"Changed frame for {case} at step {step}")
                    seen.add(expected)
                elif expected not in seen:
                    raise ValueError(f"Missing frame for {case} at step {step}")
            reply = call["response"]
            if row["model"].startswith("custom/"):
                # The Python interface accepts one action at a time.
                vectors = [] if reply == "stop" else [reply]
            elif isinstance(reply, dict) and not reply.get("skills") and "joints" in reply:
                vectors = reply["joints"]
            else:
                raise ValueError("Expected a direct joint reply")
            for vector in vectors:
                if step >= len(strokes):
                    if row["reason"] in ("success", "overload", "invalid_physics"):
                        break
                    raise ValueError(f"Unexpected extra command for {case}")
                stroke = strokes[step]
                if stroke["action"] != vector:
                    raise ValueError(f"Changed command for {case} at step {step}")
                step += 1
                if stroke["after"].get("pads", {}).get("interruption"):
                    break
        if step != len(strokes):
            raise ValueError(f"Missing decision for {case}")
    return {
        "scope": "Saved request PNG digests and executed joint vectors. No fresh rendering or model authentication.",
        "decision_steps": steps,
        "unique_frames": len(seen),
        "exposures": exposures,
    }


def audit(folder, *, frames=False):
    rows = _logs(Path(folder))
    sizes = {len(cohort(row["seed"], row["level"])) for row in rows.values()}
    if len(sizes) != 1:
        raise ValueError("Check one covered Spring Latch fixture family at a time")
    label = {3: "triplet", 4: "quartet", 6: "six-case comparator set", 9: "3 × 3 matrix"}[
        sizes.pop()
    ]
    camera = check_frames(folder, rows) if frames else None
    traces = []
    for row in rows.values():
        seed = row["seed"]
        if (
            row["task"] != "spring-latch"
            or not covered(seed, row["level"])
            or row["interface"] != "servo"
            or not row["camera_only"]
        ):
            raise ValueError("Use direct servo logs of a covered latch")
        commands = [s["action"] for s in row["trajectory"]]
        group = cohort(seed, row["level"])
        traces.append(
            {
                "source": seed,
                "actions_sha256": hashlib.sha256(json.dumps(commands).encode()).hexdigest(),
                "observed": row["reason"],
                "replays": [replay(row, target, dt) for dt in (0.002, 0.001) for target in group],
            }
        )
    return {
        "scope": f"Frozen servo trajectories. Identical commands are tested on each keeper within a {label} until termination or exhaustion. Peak loads sum all normal contacts on the hand. A new policy could adapt differently.",
        "traces": traces,
        **({"camera": camera} if frames else {}),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--frames", action="store_true", help="Verify saved model images and replies")
    args = cli.parse_args()
    result = audit(args.folder, frames=args.frames)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
