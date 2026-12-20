"""Audit Blind Brake glide geometry with frozen joint commands.

Run python -m tools.check_brake_glides --out runs/glides.json from the checkout.
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import replace
from functools import partial
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.blind_brake import GLIDES, build, with_glides
from lab.core import Trial
from lab.experiment import joint_library, run

if __package__:
    from . import continuous_lab as study
else:
    import continuous_lab as study

STEPS = ((0.002, 4), (0.001, 4), (0.001, 8), (0.001, 16))
FINE_STEPS = (*STEPS, (0.001, 32), (0.001, 64))
EVENT_S = 8.910


def instrument(design, trace):
    """Observe the table contacts without changing the existing impact rule."""

    def bind(m):
        check = design.contact_rule(m)
        table = m.geom("table").id
        bodies = np.flatnonzero(m.body_jntnum * (m.body_dofnum == 6))
        amber = m.body("front_amber").id
        core = m.body_geomadr[amber]
        counts = np.zeros(m.ngeom, dtype=int)
        cores = m.body_geomadr[bodies]
        feet = [i for i in range(m.ngeom) if "_glide" in m.geom(i).name]
        force = np.zeros(6)
        min_up = 1.0
        peak = 0.0

        def watch(d):
            nonlocal min_up, peak
            accepted = check(d)
            min_up = min(min_up, float(d.xmat[bodies, 8].min()))
            a, b = d.contact.geom.T
            contacts = np.flatnonzero((a == table) | (b == table))
            other = a[contacts] + b[contacts] - table
            np.add.at(counts, other, 1)
            if len(contacts):
                peak = max(peak, -float(d.contact.dist[contacts].min()))
            if abs(d.time - EVENT_S) < m.opt.timestep / 2:
                loads = []
                for i in contacts[m.geom_bodyid[other] == amber]:
                    mj.mj_contactForce(m, d, i, force)
                    loads.append(round(float(force[0]), 8))
                trace["front_amber"] = {
                    "loads_n": loads,
                    "core_signed_overlap_mm": study._plane_cylinder_mm(m, d, (table, core)),
                    "exit_vz_mm_s": round(float(1000 * d.qvel[m.body_dofadr[amber] + 2]), 6),
                }
            return accepted

        def finish():
            trace.update(
                core_points=int(counts[cores].sum()),
                glide_points=int(counts[feet].sum()),
                peak_table_mm=round(1000 * peak, 7),
                max_tilt_deg=round(math.degrees(math.acos(np.clip(min_up, -1, 1))), 6),
            )

        trace["finish"] = finish
        return watch

    return replace(design, contact_rule=bind)


def stress(index, *, steps=STEPS):
    level, seed = study.CONDITIONS[index % len(study.CONDITIONS)]
    original = build("blind-brake", seed, level, original_reference=True)
    with closing(Trial(original)) as trial:
        library = joint_library(trial, privileged=True)
        actions = [v for key in original.reference for v in library[key]]
        target, radius = trial.initial["target_mm"], trial.initial["radius_mm"]
    factors = study.parameters(index)
    base = study.perturb(original, factors)
    row = {
        "index": index,
        "seed": seed,
        "level": level,
        "factors": factors,
        "commands_sha256": sha256(json.dumps(actions).encode()).hexdigest(),
    }
    # Derive the glides' friction and explicit inertia from the perturbed core.
    for name, design in (("original", base), ("glides", with_glides(base))):
        runs, samples = [], []
        for dt, substeps in steps:
            trace = {}
            scene = replace(design, substeps=substeps)
            if index == 208:
                scene = instrument(scene, trace)
            result = study.replay(scene, actions, dt)
            if trace:
                trace.pop("finish")()
            runs.append(result)
            samples.append(
                {
                    "landing_mm": result["landing_mm"],
                    "held": result["held"],
                    "invalid": result["invalid"],
                    "peak_mm": result["physics"]["penetration_mm"],
                    **trace,
                }
            )
        row[name] = {
            "runs": samples,
            "resolution": study._resolution(*runs[-2:], target, radius),
        }
    return row


def nominal(args):
    level, seed = args
    first = run("blind-brake", seed, level, interface="joints", rgb=False)
    actions = [r["action"] for r in first["trajectory"]]
    second = run(
        "blind-brake", seed, level, interface="joints", rgb=False, dt=0.001, actions=actions
    )
    if len(actions) != 12 or actions != [r["action"] for r in second["trajectory"]]:
        raise ValueError(f"Different command streams for level {level}, seed {seed}")
    pair = first, second
    if any(r["physics"]["warnings"] or r["physics"]["external"] for r in pair):
        raise ValueError(f"Invalid physics for level {level}, seed {seed}")
    return {
        "level": level,
        "seed": seed,
        "integration_ms": [r["integration_ms"] for r in pair],
        "reason": [r["reason"] for r in pair],
        "positions": [r["final"]["measurements"]["front_blue_mm"] for r in pair],
        "target": first["initial"]["measurements"]["target_mm"],
        "max_penetration_mm": max(r["physics"]["penetration_mm"] for r in pair),
    }


def audit(workers, indices=None, *, fine=False):
    steps = FINE_STEPS if fine else STEPS
    cases = [(level, seed) for level in (1, 2, 3) for seed in range(GLIDES, GLIDES + 16)]
    with ProcessPoolExecutor(workers) as pool:
        probes = list(
            pool.map(
                partial(stress, steps=steps),
                indices if indices is not None else [208, 13, 28, 30, 155],
            )
        )
        rows = list(pool.map(nominal, cases)) if indices is None else []
    result = {
        "scope": "Reference sensitivity and reachability in simulation. No policy scores.",
        "study": study.VERSION,
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "stress_integration_ms": [1000 * dt / n for dt, n in steps],
        "trace": (
            "Case 208 counts table contact points across four pucks at every contact step. "
            f"Front amber normal loads sampled at step end {EVENT_S:.3f} s."
        ),
        "nominal_units": "Target and final blue centers in mm, rounded to 0.1 mm.",
        "nominal_passed_both": sum(r["reason"] == ["success", "success"] for r in rows),
        "stress": probes,
        "nominal": rows,
    }
    if indices is not None:
        for field in ("nominal_units", "nominal_passed_both", "nominal"):
            del result[field]
        if 208 not in indices:
            del result["trace"]
    return result


def report(result):
    """Keep each case on one line for comparing successive audits."""
    fields = []
    for key, value in result.items():
        if key in ("stress", "nominal"):
            rows = ",\n    ".join(json.dumps(r, allow_nan=False) for r in value)
            text = "[\n    " + rows + "\n  ]"
        else:
            text = json.dumps(value, allow_nan=False)
        fields.append(f"{json.dumps(key)}: {text}")
    return "{\n  " + ",\n  ".join(fields) + "\n}\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--indices", nargs="+", type=int, help="Only repeat these stress cases")
    cli.add_argument(
        "--fine",
        action="store_true",
        help="Add 0.03125 and 0.015625 ms integrations to the stress comparison",
    )
    args = cli.parse_args()
    if args.out.exists() or args.workers < 1:
        cli.error("Choose a new file and a positive worker count")
    if args.indices is not None and (
        min(args.indices) < 0 or len(set(args.indices)) != len(args.indices)
    ):
        cli.error("Use distinct nonnegative sample indices")
    result = audit(args.workers, args.indices, fine=args.fine)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        stream.write(report(result))
    if args.indices is not None:
        unresolved = [
            r["index"] for r in result["stress"] if r["glides"]["resolution"]["unresolved"]
        ]
        print(f"Unresolved samples with glides {unresolved}")
    else:
        print(
            f"{result['nominal_passed_both']}/{len(result['nominal'])} nominal cases passed both steps"
        )
