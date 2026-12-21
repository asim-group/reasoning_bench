"""Check the sixteen core Panda tasks on both palm profiles and integration steps.

The privileged level 3 reference is expanded once on the stock arm. Each replay
receives the same numeric joint targets, finger opening and stroke duration.
The reset PNG is the default policy view. The scripted reference does not use it.
"""

import argparse
import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import mujoco as mj
from lab import palm
from lab.catalog import TASKS, build
from lab.core import Trial
from lab.experiment import dump, joint_library, picture, run

LEVEL = 3
SEED = 2


def prepare(slug, out):
    """Render the public reset view and freeze a single reference plan."""
    design = build(slug, SEED, LEVEL)
    with closing(Trial(design)) as t:
        png = picture(t, "top")
        (out / f"{slug}.png").write_bytes(png)
        library = joint_library(t, privileged=True)
        actions = [step for key in design.reference for step in library[key]]
        if not actions:
            raise ValueError(f"{slug} has no reference trajectory")
        row = {
            "task": slug,
            "level": LEVEL,
            "seed": SEED,
            "mujoco": mj.__version__,
            "gravity_m_s2": t.model.opt.gravity.tolist(),
            "step_ms": 1000 * t.dt,
            "reset_rgb_sha256": sha256(png).hexdigest(),
            "reference_commands": len(actions),
            "commands_sha256": sha256(json.dumps(actions, allow_nan=False).encode()).hexdigest(),
        }
    return row, actions


def checks(record):
    """Identify physical problems independently of task success, as in lab.audit."""
    p = record["physics"]
    issues = []
    if not record["success"]:
        issues.append(record["reason"])
    if p["warnings"] or p["external"] or not p["contact_ms"]:
        issues.append("invalid dynamics or missing contact")
    if p["final_hand_force_n"] > 0.05:
        issues.append("hand still loaded")
    if p["peak_speed_ratio"] > 1:
        issues.append("velocity above joint rating")
    if p["penetration_mm"] > 2:
        issues.append("penetration above 2 mm")
    if record.get("support_loads", {}).get("max_relative_residual", 0) > 0.01:
        issues.append("vertical load residual above 1 percent")
    return issues


def evaluate(row, actions):
    """Retain every reason and field needed to compare matched replays."""
    notes = ["Privileged joint reference. Reset RGB is saved separately."]
    results = {}
    for profile, prefix in ((None, ""), (palm.PROFILE, "segmented_")):
        for dt, qualifier in ((0.002, ""), (0.001, "half_step_")):
            field = prefix + qualifier
            label = field.rstrip("_") or "stock"
            record = run(
                row["task"],
                SEED,
                LEVEL,
                interface="joints",
                actions=actions,
                dt=dt,
                palm_profile=profile,
            )
            executed = [step["action"] for step in record["trajectory"]]
            if executed != actions[: len(executed)] or record.get("palm_profile") != profile:
                raise ValueError(f"Unexpected control or geometry for {row['task']} {label}")
            if record["integration_ms"] != row["step_ms"] * (0.5 if qualifier else 1):
                raise ValueError(f"Unexpected integration step for {row['task']} {label}")
            row[field + "successes"] = int(record["success"])
            problems = checks(record)
            if problems:
                notes.append(f"{label} failed checks for {', '.join(problems)}.")
            results[label] = {
                "palm_profile": profile or "urdf",
                "step_ms": record["integration_ms"],
                "outcome": record["reason"],
                "commands": len(executed),
                "normal_impulse_ns": record["normal_impulse_ns"],
                "issues": problems,
                **record["physics"],
            }
    row.update(
        episodes=1,
        warnings=results["stock"]["warnings"],
        peak_hand_force_n=results["stock"]["peak_hand_force_n"],
        penetration_mm=results["stock"]["penetration_mm"],
        notes=" ".join(notes),
        runs=results,
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # Capture the images before the longer replay pass so they can be reviewed
    # independently while the dynamics tests are still running.
    prepared = [prepare(slug, args.out) for slug in TASKS]
    rows = []
    failed = False
    for row, actions in prepared:
        rows.append(evaluate(row, actions))
        dump(args.out / "lab.json", rows)
        issues = {k: v["issues"] for k, v in row["runs"].items() if v["issues"]}
        print(row["task"], issues or "passed", flush=True)
        failed |= bool(issues)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
