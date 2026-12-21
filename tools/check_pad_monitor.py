"""Replay saved Spring Latch motor commands with the optional pad monitor.

    python -m tools.check_pad_monitor --out runs/monitor.json

The first interruption ends an approach. No new commands are inferred after it.
The cross-depth tests freeze the successful 005/144 and 005/145 actions.
These trials assess neither successful retries nor live model adaptation.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from lab.experiment import run

APPROACHES = [
    (f"keeper-astra-{i:03d}", seed)
    for i, start in enumerate((128, 131, 128), 1)
    for seed in range(start, start + 3)
]
DAMPED = range(144, 150)
TRANSFER = ("keeper-astra-005", 144)
CORRECTION = ("keeper-astra-005", 145)


def replay(seed, ms, actions, mode):
    """Use the benchmark's real joint drives, settle, withdrawal and overload rules."""
    record = run(
        "spring-latch",
        seed,
        1,
        model="custom",
        interface="servo",
        rgb=False,
        pad_monitor=mode,
        actions=actions,
        dt=ms / 1000,
    )
    if record["calls"] or record["physics"]["external"] or record["physics"]["warnings"]:
        raise ValueError(f"Unverified replay for {seed}, {ms} ms, {mode}")
    return record


def paired(seed, ms, actions):
    """Reconstruct a guarded prefix independently of the unguarded execution."""
    report = replay(seed, ms, actions, "report")
    guard = replay(seed, ms, actions, "guard")
    # Replay normally consumes a list of *executed* actions, including any
    # after a guard. Retain only the first interruption and its physical settle.
    for i, step in enumerate(guard["trajectory"], 1):
        if step["after"]["pads"]["interruption"]:
            if i < len(guard["trajectory"]):
                guard = replay(seed, ms, actions[:i], "guard")
            break
    return report, guard


def signature(record, count):
    """Compare every public numeric reading through a particular command."""
    values = [record["initial"], record["trajectory"][:count], record["pad_history"][:count]]
    return sha256(json.dumps(values, sort_keys=True, allow_nan=False).encode()).hexdigest()


def summary(record):
    trajectory = record["trajectory"]
    return {
        "reason": record["reason"],
        "steps": len(trajectory),
        "peak_n": record["physics"]["peak_hand_force_n"],
        "interruption": trajectory[-1]["after"]["pads"]["interruption"],
    }


def measure(case):
    path, seed, ms, group = case
    source = json.loads(path.read_text())
    actions = [step["action"] for step in source["trajectory"]]
    report, guard = paired(seed, ms, actions)
    if (
        ms == source["integration_ms"]
        and seed == source["seed"]
        and any(report[k] != source[k] for k in ("scene", "reason", "physics"))
    ):
        raise ValueError(f"Report changed recorded dynamics for {path}")
    row = {
        "source": f"{path.parents[1].name}/{source['seed']}",
        "seed": seed,
        "ms": ms,
        "report": summary(report),
        "guard": summary(guard),
    }
    if group == "transfer":
        row["through_press_sha256"] = signature(report, 2)
        row["press_pad_z_mm"] = report["trajectory"][1]["after"]["pads"]["min_xyz_mm"][2]
        row["push_opposition_y_n"] = round(sum(report["pad_history"][2]["opposition_y_n"]), 1)
    if group == "correction":
        # Move 6 probes the lip. Move 7 presses deeper after a new observation.
        row["through_probe_sha256"] = signature(report, 6)
        for k, stage in ((6, "probe"), (7, "correction")):
            row[f"{stage}_pad_z_mm"] = report["trajectory"][k - 1]["after"]["pads"]["min_xyz_mm"][2]
            row[f"{stage}_opposition_y_n"] = round(
                sum(report["pad_history"][k - 1]["opposition_y_n"]), 1
            )
    if group == "positive":
        row["unchanged"] = (
            report["trajectory"] == guard["trajectory"]
            and report["pad_history"] == guard["pad_history"]
            and report["physics"] == guard["physics"]
        )
    return group, row


def check(trials, out):
    cases = []

    def add(ms, group, source, seed):
        name, original = source
        path = trials / name / f"spring-latch-{original:04d}" / "episode.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        cases.append((path, seed, ms, group))

    for ms in (2, 1):
        for source in APPROACHES:
            add(ms, "original", source, source[1])
            add(ms, "damped", source, source[1] + 16)
        for seed in DAMPED:
            add(ms, "positive", ("keeper-damped-001", seed), seed)
            add(ms, "transfer", TRANSFER, seed)
            add(ms, "correction", CORRECTION, seed)

    data = {}
    with ProcessPoolExecutor(2) as pool:
        for group, row in pool.map(measure, cases):
            data.setdefault(group, []).append(row)
    for group, rows in data.items():
        for ms in (2, 1):
            subset = [row for row in rows if row["ms"] == ms]
            stopped = sum(r["guard"]["interruption"] is not None for r in subset)
            counts = []
            for mode in ("report", "guard"):
                reasons = [r[mode]["reason"] for r in subset]
                counts.append(
                    f"{mode} {reasons.count('success')} solved, {reasons.count('overload')} overloads"
                )
            print(group, ms, "ms", *counts, stopped, "interrupted")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(data, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=Path("docs/research/trials"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(args.trials, args.out)
