"""Reproduce the Inertial Trim calibration checks without a model or renderer."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

from lab.experiment import run
from lab.inertial_trim import build, result

from examples.inertial_trim import Policy
from examples.trim_fixed import Policy as Fixed


class SwapMoment(Policy):
    """Intervene on one reading only, immediately before the diagnostic decision."""

    def __init__(self, own, twin):
        super().__init__()
        self.own = own
        self.twin = twin

    def act(self, obs):
        if self.paths is not None and not self.queue and self.duration is None:
            samples = list(obs["pad_history"])
            if samples[-2]["moment_y_nm"] != self.own:
                raise ValueError("The original diagnostic reading did not reproduce")
            samples[-2] = {**samples[-2], "moment_y_nm": self.twin}
            obs = {**obs, "pad_history": samples}
        return super().act(obs)


def measure(case):
    seed, dt, method, substeps, *readings = case
    args = {}
    design = build("inertial-trim", seed, 3)
    design.substeps = substeps
    if method == "friction":
        # Offline sensitivity test on a fresh XML copy. Leave reference commands
        # and the nominal benchmark seed definition unchanged.
        root = ET.fromstring(f"<world>{design.world}</world>")
        rail = root.find(".//joint[@name='rail']")
        friction = float(rail.attrib["frictionloss"]) * readings[0]
        rail.set("frictionloss", str(friction))
        design.world = "".join(ET.tostring(item, encoding="unicode") for item in root)
    elif method != "reference":
        if method == "swap":
            policy = SwapMoment(*readings)
        else:
            policy = Policy() if method == "diagnostic" else Fixed()
        args.update(policy=policy, model=method, calls=20)
    with patch("lab.experiment.build", return_value=design):
        row = run("inertial-trim", seed, 3, dt=dt, interface="joints", rgb=False, **args)
    loads = row["support_loads"]
    rail = row["rail_trace"]
    metrics = result(row)
    # Independent static check from the rounded final carrier pose, the two
    # equal masses, and the 120 mm distance between bearing centerlines.
    x = row["final"]["measurements"]["carrier"][0]
    predicted = 50 + 100 * (x + rail["final_mm"] / 2) / 120
    if row["physics"]["warnings"] or row["physics"]["external"]:
        raise ValueError(f"Unexpected physics intervention on {case}")
    if row["success"] and (
        abs(loads["weight_n"] - 2.5506) > 1e-5
        or loads["max_relative_residual"] >= 0.01
        or abs(predicted - metrics["load_percent"]) > 0.1
    ):
        raise ValueError(f"Inconsistent equilibrium on {case}")
    if method in ("diagnostic", "swap"):
        metrics.update(moment_nm=policy.moment, duration_ms=policy.duration)
    if method == "swap":
        metrics.update(original_moment_nm=policy.own)
    if method == "friction":
        metrics.update(friction_multiplier=readings[0], friction_n=round(friction, 6))
    if "peak_tilt_deg" in rail:
        metrics.update(peak_tilt_deg=rail["peak_tilt_deg"])
    return {
        "method": method,
        "integration_ms": row["integration_ms"],
        **metrics,
        "peak_speed_m_s": rail["peak_speed_m_s"],
        "compression_mm": rail["peak_compression_mm"],
        "outcome": row["reason"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--legacy", action="store_true", help="Reproduce the original 0.5 and 0.25 ms checks"
    )
    parser.add_argument("--level-transport", action="store_true", help="Run seeds 24–47")
    parser.add_argument(
        "--friction-stress", action="store_true", help="Replay two calibration boundary cases"
    )
    parser.add_argument(
        "--swap-from",
        type=Path,
        help="Replace the measured moment with its twin's from a prior JSONL check",
    )
    args = parser.parse_args()
    substeps = 4 if args.legacy else build("inertial-trim", 0, 3).substeps
    start = 24 if args.level_transport else 0
    cases = [
        (seed, dt, name, substeps)
        for name, count in (("diagnostic", 24), ("fixed", 8), ("reference", 24))
        for dt in (0.002, 0.001)
        for seed in range(start, start + count)
    ]
    if args.friction_stress:
        if args.swap_from or args.level_transport:
            parser.error("Use --friction-stress alone with --out")
        cases = [
            (seed, dt, "friction", substeps, factor)
            for seed, change in ((12, 0.98), (6, 1.02))
            for dt in (0.002, 0.001)
            for factor in (1.0, change)
        ]
    elif args.swap_from:
        rows = [json.loads(line) for line in args.swap_from.read_text().splitlines()]
        moments = {
            (r["seed"], r["integration_ms"]): r["moment_nm"]
            for r in rows
            if r["method"] == "diagnostic"
        }
        cases = [
            (i, dt, "swap", n, moments[i, dt * 1000 / n], moments[i ^ 1, dt * 1000 / n])
            for i, dt, method, n in cases
            if method == "diagnostic"
        ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream, ProcessPoolExecutor(3) as pool:
        for row in pool.map(measure, cases):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
