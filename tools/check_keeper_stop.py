"""Audit the optional damped Spring Latch on the archived servo commands.

    python -m tools.check_keeper_stop --out runs/keeper-stop.json

No rendering, new agent calls, or change to the original scores. The measured
plunger excursion includes compliant joint overtravel, which is not included in
MuJoCo's geometric contact penetration. A separate control retains the stock
return damper on the revised end stop to isolate upper-stop rebound.
"""

import argparse
import json
from collections import deque
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import mujoco as mj
from lab import experiment, keeper
from lab.cli import _logs

from examples.keeper import Policy
from tools.check_keeper import measure
from tools.check_keeper_trials import Loads


class Trace:
    def __init__(self, dt):
        self.loads = Loads()
        self.window = deque(maxlen=round(0.010 / dt))
        self.peak_mean = self.deepest = self.highest = self.return_speed = 0.0
        self.previous = self.before_peak = None

    def __call__(self, t):
        joint = t.data.joint("spring_A")
        z, speed = 1000 * joint.qpos[0], 1000 * joint.qvel[0]
        self.deepest = max(self.deepest, -z)
        self.highest = max(self.highest, z)
        self.return_speed = max(self.return_speed, speed)
        self.window.append(t.force)
        if len(self.window) == self.window.maxlen:
            self.peak_mean = max(self.peak_mean, sum(self.window) / len(self.window))
        if t.force > self.loads.peak:
            self.before_peak = self.previous
            self.loads(t)
        self.previous = (t.force, speed)


def replay(row, target, dt, *, stop_only=False):
    """Keep the seven joint targets, aperture and duration of every accepted action."""
    source = row["seed"]
    if keeper.DAMPED_SOURCES.get(target, target) != source:
        raise ValueError("The target must preserve the channel depth")
    design = keeper.build(target, 1)
    if stop_only:
        if target == source:
            raise ValueError("The stop-only control needs the revised end stop")
        root = ET.fromstring(f"<world>{design.world}</world>")
        root.find(".//joint[@name='spring_A']").set("damping", "5")
        design.world = "".join(ET.tostring(child, encoding="unicode") for child in root)
    trace = Trace(dt)
    commands = [s["action"] for s in row["trajectory"]]
    # The Lab runner accepts 1 or 2 ms and an integer scene refinement.
    outer = max(dt, 0.001)
    design.substeps = round(outer / dt)
    with patch.object(experiment, "build", return_value=design):
        run = experiment.run(
            "spring-latch",
            target,
            1,
            interface="servo",
            model="replay",
            actions=commands,
            rgb=False,
            dt=outer,
            on_step=trace,
        )
    n = len(run["trajectory"])
    if (
        run["integration_ms"] != 1000 * dt
        or [s["action"] for s in run["trajectory"]] != commands[:n]
    ):
        raise ValueError("Changed integration step or motor commands")
    if target == source and dt == 0.002:
        for key in ("trajectory", "scene", "physics", "reason", "pad_history"):
            if row[key] != run[key]:
                raise ValueError(f"Nominal replay changed {key} for {source}")
    physics = run["physics"]
    if physics["warnings"] or physics["external"] or run["reason"] == "invalid_physics":
        raise ValueError("Invalid dynamics")
    if physics["peak_hand_force_n"] != round(float(trace.loads.peak), 3):
        raise ValueError("Inconsistent peak load")
    return {
        "source": source,
        "target": target,
        "variant": "stop-only" if stop_only else "stock" if source == target else "damped",
        "dt_ms": dt * 1000,
        "executed": n,
        "outcome": run["reason"],
        "peak_n": physics["peak_hand_force_n"],
        "peak_10ms_mean_n": round(float(trace.peak_mean), 4),
        "peak": trace.loads.record,
        "preceding_load_n_and_upward_mm_s": (
            [round(float(x), 4) for x in trace.before_peak] if trace.before_peak else None
        ),
        "max_depression_mm": round(float(trace.deepest), 5),
        "max_rise_mm": round(float(trace.highest), 5),
        "max_return_mm_s": round(float(trace.return_speed), 3),
        "max_contact_overlap_mm": physics["penetration_mm"],
    }


def audit(folder):
    archive = _logs(folder)
    hashes, runs = {}, []
    for target, source in keeper.DAMPED_SOURCES.items():
        key = f"spring-latch-{source:04}"
        if key not in archive:
            continue
        row = archive[key]
        if (row["interface"], row["level"], row["camera_only"]) != ("servo", 1, True):
            raise ValueError("Use direct servo recordings of the original covered latch")
        commands = [s["action"] for s in row["trajectory"]]
        hashes[str(source)] = sha256(json.dumps(commands).encode()).hexdigest()
        for dt in (0.002, 0.001, 0.0005, 0.00025):
            runs.append(replay(row, source, dt))
            if source == 128:
                runs.append(replay(row, target, dt, stop_only=True))
            runs.append(replay(row, target, dt))
            print(source, dt * 1000, runs[-1]["outcome"], flush=True)
    if len(hashes) != len(archive) or not hashes:
        raise ValueError("Expected seeds 128–133 only")
    controls = [
        measure((seed, dt, Policy, 0.0)) for seed in keeper.DAMPED_SOURCES for dt in (0.002, 0.001)
    ]
    return {
        "scope": "Offline commands with unchanged overload and task checks. No new scores. Stop-only is a diagnostic control on the damped seed with its original 5 N s/m damper.",
        "limits": "27 mm down and 1 mm up. Rise and depression sample the plunger after integration. The 10 ms mean includes only completed windows before termination.",
        "mujoco": mj.__version__,
        "commands_sha256": hashes,
        "runs": runs,
        "pad_only_policy": controls,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path("docs/research/trials/keeper-astra-001"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a new report")
    result = audit(args.folder)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        print(json.dumps(result, indent=2, allow_nan=False), file=stream)
