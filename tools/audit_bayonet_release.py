"""Replay a failed Astra release and reverse part of its own compression stroke."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from lab.experiment import run


def spring_return(commands):
    """Keep the original wrist target, then let the shaft rise before opening."""
    grasp = next(i for i, a in enumerate(commands) if a[7] < 28)
    closed, down = commands[grasp : grasp + 2]
    opening = commands[-1]
    if opening[7] < 45 or down[7] > 28:
        raise ValueError("Expected a compression stroke followed by a failed release")
    # Keep the arm motion including any final yaw correction, with the jaw
    # command held. Reverse 65% of the compression in joint space.
    delta = np.subtract(closed[:7], down[:7])
    seat = (np.array(opening[:7]) + delta * 0.65).tolist()
    lift = (np.array(opening[:7]) + delta * 4.5).tolist()
    return commands[:-1] + [
        [*opening[:7], down[7], opening[8]],
        [*seat, down[7], 450],
        [*seat, opening[7], 450],
        [*lift, opening[7], 850],
    ]


def check(seed, commands, dt, *, joint_profile=None):
    contacts = []

    def trace(t):
        if t.error != "fixture_contact":
            return
        m, d = t.model, t.data
        for i, (a, b) in enumerate(d.contact.geom):
            if m.geom_contype[b] == 16:
                a, b = b, a
            if m.geom_contype[a] == 16 and m.geom(b).name != "handle":
                force = np.zeros(6)
                mj.mj_contactForce(m, d, i, force)
                contacts.append(
                    [m.body(m.geom_bodyid[a]).name, m.geom(b).name, round(float(force[0]), 5)]
                )

    result = run(
        "bayonet",
        seed,
        3,
        interface="servo",
        actions=commands,
        dt=dt,
        on_step=trace,
        joint_profile=joint_profile,
    )
    if result["physics"]["warnings"] or result["physics"]["external"]:
        raise ValueError("Invalid physics during release replay")
    return {
        "step_ms": result["integration_ms"],
        "outcome": result["reason"],
        "terminal_contacts": contacts,
        "peak_n": result["physics"]["peak_hand_force_n"],
        "final": result["final"]["measurements"],
        "lock": result["lock"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for seed in (32, 33):
        episode = json.loads((args.folder / f"bayonet-{seed:04d}" / "episode.json").read_bytes())
        if (
            episode["reason"] != "fixture_contact"
            or episode["level"] != 3
            or episode["seed"] != seed
        ):
            raise ValueError("Expected the original failed Bayonet attempts")
        original = [r["action"] for r in episode["trajectory"]]
        for label, commands in [("original", original), ("spring_return", spring_return(original))]:
            for dt in (0.002, 0.001):
                row = {
                    "seed": seed,
                    "control": label,
                    **check(seed, commands, dt, joint_profile=episode.get("joint_profile")),
                }
                rows.append(row)
                print(
                    seed,
                    label,
                    row["step_ms"],
                    row["outcome"],
                    row["terminal_contacts"],
                    flush=True,
                )
    args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
