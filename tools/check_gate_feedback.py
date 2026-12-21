"""Check the two Escapement controllers at 1 ms and 0.5 ms.

    python -m tools.check_gate_feedback --evidence runs/continuous/escape-fine-001 --out runs/continuous/escape-fine.json
    python -m tools.check_gate_feedback --generate --evidence runs/fresh-fine --verify runs/continuous/escape-fine.json

The first command validates all saved trajectories without rendering. --generate
requires OpenGL and a new directory. It recomputes half-step commands with fresh
frames and public robot measurements every 50 ms, then audits those files too.
--verify checks the whole report, including both command hashes, against an
independently retained report. Existing scores and evidence are never updated.
"""

import argparse
import json
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from reasoning_bench.protocol import MARBLE, observation
from reasoning_bench.report import read_record, read_run
from tools.check_turnstile import start

ACTORS = {"Policy": "escape", "TimedPolicy": "escape-timed"}
STEPS = (1000, 500)


def digest(commands):
    return sha256(json.dumps(commands, allow_nan=False).encode()).hexdigest()


def sources(trials):
    """Match both policies to exactly the same six nominal fixtures."""
    expected = {(seed, side) for seed in (0, 3, 364) for side in "AB"}
    scenes = {}
    for actor, prefix in ACTORS.items():
        seen = set()
        for suffix in ("001", "002"):
            meta, rows, cases = read_run(trials / f"{prefix}-{suffix}")
            if (
                meta["policy"] != f"turnstile_marble.py:{actor}"
                or meta["task"] != MARBLE
                or meta["track"] != "servo"
                or meta.get("maze") != "escapement"
                or not meta.get("camera_only")
                or meta.get("camera") != "perspective"
                or meta.get("occlusion") != "none"
                or any(meta.get(k) for k in ("wrist_sensors", "renderer", "support", "lighting"))
            ):
                raise ValueError("Unexpected nominal Escapement setup")
            for case, row in zip(cases, rows, strict=True):
                key = (case.seed, case.variant)
                scene = row["scene_sha256"]
                if key in seen or scenes.setdefault(key, scene) != scene:
                    raise ValueError(f"Duplicated or unmatched fixture {case.id}")
                seen.add(key)
                yield actor, meta, case, row
        if seen != expected:
            raise ValueError(f"Incomplete nominal fixtures for {actor}")


def setup(stack, meta, case, row, step_us):
    t, gate = start(stack, meta, case, row)
    if t.model.opt.timestep != 0.001 or step_us not in STEPS or t.wrist_sensors:
        raise ValueError("Unexpected integration or sensor cadence")
    if step_us == 500:
        t.model.opt.timestep = 0.0005

        def mechanics():
            # Hold each interpolated motor target for two solver steps. Servo
            # loads and vane contacts are sampled in both. Scoring, interpolation
            # and proprioceptive finite differences retain their 1 ms cadence.
            gate.step()
            gate.step()

        stack.enter_context(patch.object(t, "_integrate", mechanics))
    return t, gate


def generate(actor, meta, case, row):
    from examples.turnstile_marble import Policy, TimedPolicy

    controller = {"Policy": Policy, "TimedPolicy": TimedPolicy}[actor]()
    with ExitStack() as stack:
        t, _ = setup(stack, meta, case, row, 500)
        commands = []
        while not t.done:
            public = observation(
                t, "servo", meta["prompt"], t.steps, None, True, task=MARBLE, camera_only=True
            )
            if public["time_ms"] != 50 * t.steps or {"marble", "gate", "layout"} & public.keys():
                raise ValueError("Invalid public feedback")
            action = controller.act(public)
            if isinstance(action, str) and action == "stop":
                break
            t.step(action)
            commands.append(list(action))
        return {
            "case": case.id,
            "actor": actor,
            "stop": case.layout.gate,
            "step_us": 500,
            "outcome": t.result(),
            "commands": commands,
        }


def replay(meta, case, row, step_us, commands, expected):
    """Reproduce every recorded trial metric before retaining selected measurements."""
    if not isinstance(commands, list) or len(commands) != expected["steps"]:
        raise ValueError(f"Wrong command count for {case.id}")
    with ExitStack() as stack:
        t, gate = setup(stack, meta, case, row, step_us)
        for command in commands:
            t.step(command)
        measurements = gate.summary()
        for name, value in t.result().items():
            if name not in expected or json.dumps(expected[name]) != json.dumps(value):
                raise ValueError(f"{case.id} at {step_us} us changed {name}")
        final = t.local[gate.axis] - t.model.body_pos[gate.pivot, gate.axis]
        return {
            "commands_sha256": digest(commands),
            "final_forward_mm": round(float(final) * 1000, 4),
            **{
                k: measurements[k]
                for k in (
                    "reason",
                    "steps",
                    "time_s",
                    "dwell_ms",
                    "goal_error_mm",
                    "first_ball_vane_ms",
                    "first_clear_ms",
                    "max_forward_mm",
                    "peak_normal_n",
                    "penetration_mm",
                )
            },
        }


def compare(actor, meta, case, row, fine):
    identity = {"actor": actor, "case": case.id, "stop": case.layout.gate, "step_us": 500}
    if any(type(fine.get(k)) is not type(v) or fine[k] != v for k, v in identity.items()):
        raise ValueError(f"Wrong half-step identity for {actor} {case.id}")
    a, b = row["actions"], fine["commands"]
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if first is None and len(a) != len(b):
        first = min(len(a), len(b))
    return {
        "actor": actor,
        "case": case.id,
        "stop": case.layout.gate,
        "scene_sha256": row["scene_sha256"],
        "first_changed_command": first,
        "nominal": replay(meta, case, row, 1000, a, row),
        "fine": replay(meta, case, row, 500, b, fine["outcome"]),
    }


def audit(trials, evidence, *, fresh=False):
    runs = list(sources(trials))
    if fresh:
        evidence.mkdir(parents=True, exist_ok=False)
    results = []
    for actor, meta, case, row in runs:
        path = evidence / f"{case.id}-{actor}.json"
        if fresh:
            data = generate(actor, meta, case, row)
            with path.open("x") as stream:
                json.dump(data, stream, allow_nan=False)
        result = compare(actor, meta, case, row, read_record(path.read_text()))
        results.append(result)
        print(path.name, result["nominal"]["reason"], result["fine"]["reason"], flush=True)
    return {
        "scope": "Offline physics checks of separately controlled runs. No new benchmark scores. Replay does not authenticate camera pixels or controller provenance.",
        "cadence": "Public feedback 20 Hz. Commands and scoring at 1 ms. Nominal 1000 us and fine 500 us solver steps. First changed command is zero-based.",
        "travel": "Forward from the hinge in the final lane. Clear at +6 mm. Peak force and penetration refer to marble-vane contact only.",
        "successes": {
            actor: {
                key: sum(r[key]["reason"] == "success" for r in results if r["actor"] == actor)
                for key in ("nominal", "fine")
            }
            for actor in ACTORS
        },
        "runs": results,
    }


def verify(data, baseline):
    """Distinguish a changed input tape from changed simulator measurements."""
    for row, expected in zip(data["runs"], baseline["runs"], strict=True):
        for key in ("nominal", "fine"):
            if row[key]["commands_sha256"] != expected[key]["commands_sha256"]:
                raise ValueError(f"{row['case']} {row['actor']} {key} command hash changed")
    if data != baseline:
        raise ValueError("Gate measurements or audit conditions changed")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--trials", type=Path, default=Path("docs/research/trials"))
    parser.add_argument("--evidence", type=Path, required=True, help="Half-step episode directory")
    parser.add_argument("--generate", action="store_true", help="Compute fresh half-step episodes")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, help="Write a new compact JSON report")
    group.add_argument("--verify", type=Path, help="Compare against a saved JSON report")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("Choose a new report path")
    baseline = read_record(args.verify.read_text()) if args.verify else None
    data = audit(args.trials, args.evidence, fresh=args.generate)
    if baseline is not None:
        verify(data, baseline)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as stream:
            print(json.dumps(data, indent=2, allow_nan=False), file=stream)
    print(json.dumps(data["successes"]))


if __name__ == "__main__":
    main()
