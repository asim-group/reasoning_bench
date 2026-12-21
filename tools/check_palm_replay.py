"""Replay archived Scale Transfer motor commands on the segmented Panda palm."""

import argparse
import json
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np
from lab import palm
from lab.core import PANDA
from lab.experiment import dump, run

from reasoning_bench.meshes import mesh_assets
from tools.audit_rail_pads import distances_mm

TRIALS = Path(__file__).resolve().parents[1] / "docs/research/trials"
STARTS = {"planar-astra-cycles-001": 208, "planar-probe-002": 208, "planar-fresh-001": 272}


def replay(record, dt, triangles):
    actions = [step["action"] for step in record["trajectory"]]
    hits = []
    segments = {}
    wrench = np.empty(6)

    def capture(t):
        m, d = t.model, t.data
        if not segments:
            ids = np.flatnonzero((m.geom_bodyid == t.arm.hand) & (m.geom_contype == 16))
            segments.update({i: m.mesh(m.geom_dataid[i]).name for i in ids})
            if set(segments.values()) != {f"palm_segment_{i}" for i in range(34)}:
                raise ValueError("Missing segmented palm colliders")
        if hits or t.force < 0.001:
            return
        for i, contact in enumerate(d.contact):
            a, b = contact.geom
            if b in segments:
                a, b = b, a
            if a not in segments:
                continue
            mj.mj_contactForce(m, d, i, wrench)
            if wrench[0] < 0.001:
                continue
            local = (contact.pos - d.xpos[t.arm.hand]) @ d.xmat[t.arm.hand].reshape(3, 3)
            gap = distances_mm(local[None, :], triangles)[0]
            hits.append(
                {
                    "mesh": segments[a],
                    "other_geom": int(b),
                    "normal_n": round(float(wrench[0]), 4),
                    "point_to_visible_hand_mm": round(float(gap), 5),
                }
            )

    result = run(
        "scale-transfer",
        record["seed"],
        3,
        actions=actions,
        interface="servo",
        dt=dt,
        palm_profile=palm.PROFILE,
        on_step=capture,
    )
    executed = [step["action"] for step in result["trajectory"]]
    if (
        not segments
        or not executed
        or executed != actions[: len(executed)]
        or result.get("palm_profile") != palm.PROFILE
        or result["integration_ms"] != 500 * dt
        or result["scene"] == record["scene"]
    ):
        raise ValueError("Invalid segmented replay")
    return result, hits


def report():
    assets = mesh_assets(PANDA)
    triangles = (
        np.concatenate([palm._triangles(assets[name + ".stl"]) for name, _, _ in palm.LAYERS])
        / 1000
    )
    archives, exceptions = {}, []
    for source, start in STARTS.items():
        summary = archives[source] = {
            "seeds": list(range(start, start + 8)),
            "archived": Counter(),
            "1_ms": Counter(),
            "0.5_ms": Counter(),
            "identical_nominal_physics_and_transfer": [],
        }
        for seed in summary["seeds"]:
            path = TRIALS / source / f"scale-transfer-{seed:04d}" / "episode.json"
            record = json.loads(path.read_bytes())
            if (
                record["task"],
                record["level"],
                record["seed"],
                record["interface"],
                record["integration_ms"],
                record.get("palm_profile"),
            ) != ("scale-transfer", 3, seed, "servo", 1, None):
                raise ValueError(f"Unexpected archive at {path}")
            summary["archived"][record["reason"]] += 1
            outcomes = []
            for dt in (0.002, 0.001):
                result, hits = replay(record, dt, triangles)
                ms = result["integration_ms"]
                summary[f"{ms:g}_ms"][result["reason"]] += 1
                outcomes.append(f"{ms:g} ms {result['reason']}")
                same = all(record[k] == result[k] for k in ("physics", "transfer"))
                if ms == 1 and same:
                    summary["identical_nominal_physics_and_transfer"].append(seed)
                if (
                    not record["success"]
                    or not result["success"]
                    or hits
                    or (ms == 1 and not same)
                    or result["physics"]["warnings"]
                    or result["physics"]["external"]
                ):
                    exceptions.append(
                        {
                            "archive": source,
                            "seed": seed,
                            "integration_ms": ms,
                            "archived": record["reason"],
                            "outcome": result["reason"],
                            "seconds": result["physics"]["seconds"],
                            "release_gap_mm": result["transfer"]["release_gap_mm"],
                            "palm_contacts": hits,
                        }
                    )
            print(source, seed, *outcomes, flush=True)
    return summarize(archives, exceptions)


def summarize(archives, exceptions):
    return {
        "scope": "Replay only executed motor commands. No model calls, new actions or changes "
        "to archived scores. Ending while grasping earns no credit.",
        "contacts": "Measure the distance from each contact point to the visible hand triangles "
        "at the first tick with palm normal force of at least 0.001 N. These distances apply "
        "to simulated points. Full surface separation and hardware contact remain unmeasured.",
        "mujoco": mj.__version__,
        "palm_profile": palm.PROFILE,
        "command_lists": sum(len(a["seeds"]) for a in archives.values()),
        "replays": sum(sum(a[k].values()) for a in archives.values() for k in ("1_ms", "0.5_ms")),
        "archives": archives,
        "exceptions": exceptions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = report()
    dump(args.out, data)
    return int(any(row["archived"] == "success" for row in data["exceptions"]))


if __name__ == "__main__":
    raise SystemExit(main())
