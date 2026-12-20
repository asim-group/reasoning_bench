"""Audit the optional Panda linkage on enclosed Keyhole Track.

Run python tools/check_key_coupling.py --out runs/key-coupling.json.
Replay accepted motor commands only. An archived malformed batch is never
executed. The isolated travel test applies a load to a separate fixed wrist.
"""

import argparse
import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
from lab.core import Trial, scene
from lab.experiment import joint_library, run
from lab.keyhole_track import build

TASK = "keyhole-track"
ARCHIVES = {193: "key-feel-servo-003", 129: "key-turn-servo-001"}


def travel_test(seed, dt):
    """Reuse the two slide inertias, actuators, stops and any linkage on a test stand."""
    source = ET.fromstring(scene(build(TASK, seed, 3)))
    stand = ET.Element("mujoco")
    option = source.find("option")
    option.set("timestep", str(dt))
    stand.append(option)
    world = ET.SubElement(stand, "worldbody")
    drives = ET.SubElement(stand, "actuator")
    for name in ("jaw_left", "jaw_right"):
        body = source.find(f".//body[@name='{name}']")
        for part in list(body):
            if part.tag not in ("joint", "inertial"):
                body.remove(part)
        world.append(body)
        drives.append(source.find(f"./actuator/position[@name='{name}']"))
    ET.SubElement(drives, "motor", joint="jaw_left", name="test_load")
    if source.find("equality") is not None:
        stand.append(source.find("equality"))
    m = mj.MjModel.from_xml_string(ET.tostring(stand, encoding="unicode"))
    d = mj.MjData(m)
    d.ctrl[:2] = d.qpos[:] = 0.0395
    maximum = 0.0
    for _ in range(round(2 / dt)):
        d.ctrl[2] = 10 * min(d.time, 1)
        mj.mj_step(m, d)
        maximum = max(maximum, max(d.qpos - m.jnt_range[:, 1]))
    if d.warning.number.any() or max(abs(d.qvel)) > 1e-5:
        raise ValueError("Invalid or unsettled travel test")
    return {
        "seed": seed,
        "integration_ms": dt * 1000,
        "static_jaws_mm": (1000 * d.qpos).round(6).tolist(),
        "max_overtravel_mm": round(float(maximum * 1000), 6),
    }


def reference():
    with closing(Trial(build(TASK, 193, 3))) as t:
        paths = joint_library(t, privileged=True)
        return [v for k in t.design.reference for v in paths[k]]


def replay(seed, dt, actions):
    """Freeze the joint commands and keep the usual servo and safety checks."""
    skew = over = 0.0

    def observe(t):
        nonlocal skew, over
        left, right = t.data.qpos[-2:]
        limits = t.model.jnt_range[-2:]
        skew = max(skew, abs(left - right))
        over = max(
            over,
            left - limits[0, 1],
            right - limits[1, 1],
            limits[0, 0] - left,
            limits[1, 0] - right,
        )

    r = run(
        TASK,
        seed,
        3,
        actions=actions,
        model="replay",
        interface="servo",
        rgb=False,
        dt=2 * dt,
        on_step=observe,
    )
    n = len(r["trajectory"])
    if [v["action"] for v in r["trajectory"]] != actions[:n] or r["integration_ms"] != 1000 * dt:
        raise ValueError("Replay changed commands or timestep")
    return {
        "seed": seed,
        "scene": r["scene"],
        "integration_ms": r["integration_ms"],
        "executed": n,
        "outcome": r["reason"],
        "max_jaw_difference_mm": round(float(skew * 1000), 6),
        "max_overtravel_mm": round(float(over * 1000), 6),
        "physics": r["physics"],
        "passage": r["passage"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=Path("docs/research/trials"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new file")
    streams = {"reference": reference()}
    sources = {}
    for seed, tag in ARCHIVES.items():
        raw = (args.trials / tag / f"keyhole-track-{seed:04d}" / "episode.json").read_bytes()
        e = json.loads(raw)
        if (e["task"], e["seed"], e["level"], e["interface"]) != (TASK, seed, 3, "servo"):
            raise ValueError("Unexpected archive")
        sources[tag] = {"seed": seed, "sha256": sha256(raw).hexdigest(), "outcome": e["reason"]}
        streams[tag] = [v["action"] for v in e["trajectory"]]
    clocks = (0.001, 0.0005)
    cases = [(seed, dt) for seed in (193, 225) for dt in clocks]
    report = {
        "scope": "Offline comparison of independent (193) and linked (225) fingers. Both use the same enclosed jig. Source 129 used an open jig. Only accepted commands replay, so plan_ended can replace invalid_action. No new scores.",
        "mujoco": mj.__version__,
        "archives": sources,
        "fixed_wrist": "79 mm target aperture. Ramp an independent outward load on the left slide to 10 N over 1 s, then hold for 1 s.",
        "travel_tests": [travel_test(*case) for case in cases],
        "commands_sha256": {
            name: sha256(json.dumps(a).encode()).hexdigest() for name, a in streams.items()
        },
    }
    rows = []
    for name, actions in streams.items():
        for seed, dt in cases:
            row = replay(seed, dt, actions)
            rows.append({"source": name, **row})
            print(name, seed, dt * 1000, row["outcome"], row["max_overtravel_mm"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False).removesuffix("\n}"))
        f.write(',\n  "runs": [\n    ')
        f.write(",\n    ".join(json.dumps(r, separators=(",", ":"), allow_nan=False) for r in rows))
        f.write("\n  ]\n}\n")
    if any(
        r["physics"]["warnings"] or r["physics"]["external"] or r["outcome"] == "invalid_physics"
        for r in rows
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
