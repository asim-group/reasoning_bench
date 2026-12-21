"""Extract pre-contact commands common to both members of each published pair."""

import argparse
import hashlib
import json
from pathlib import Path

from reasoning_bench.report import read_run

# Cut near the centre of the approach cell, before the scripted probe.
CUTS = {0: 268, 3: 308, 364: 304}
# Preserve the original handoff clocks for the three matched layouts. On
# the six additional layouts, cut 22 ticks before the actions first diverge.
UNION_CUTS = {**CUTS, 17: 306, 18: 302, 19: 264, 20: 264, 21: 308, 22: 267}


def build(*, union_deck=False):
    source = Path(__file__).resolve().parents[1] / "docs/research/trials"
    shared = {}
    cuts = UNION_CUTS if union_deck else CUTS
    sources = (
        ("union-early-001", "union-early-002", "union-early-003")
        if union_deck
        else ("escape-001", "escape-002")
    )
    for folder in sources:
        meta, rows, _ = read_run(source / folder)
        if (
            meta["maze"] != "escapement"
            or meta.get("start_at_gate")
            or meta.get("union_deck", False) != union_deck
        ):
            raise ValueError("Expected complete Escapement trials")
        for r in rows:
            seed = r["seed"]
            key = str(seed)
            commands = r["actions"][: cuts[seed]]
            if not r["success"] or len(commands) != cuts[seed] or r["contact_steps"] == 0:
                raise ValueError("Expected a complete gate crossing")
            entry = shared.setdefault(key, {"scenes": {}, "commands": commands})
            if entry["commands"] != commands:
                raise ValueError(f"Different controls before takeover on {seed}")
            entry["scenes"][r["id"]] = r["scene_sha256"]
    if set(shared) != set(map(str, cuts)) or any(len(e["scenes"]) != 2 for e in shared.values()):
        raise ValueError("Missing physical twin")
    return (
        json.dumps(shared, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    ).encode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--union-deck", action="store_true")
    args = cli.parse_args()
    data = build(union_deck=args.union_deck)
    with args.out.open("xb") as stream:
        stream.write(data)
    print(hashlib.sha256(data).hexdigest())
