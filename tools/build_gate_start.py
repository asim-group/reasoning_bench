"""Extract pre-contact commands common to both members of each published pair."""

import argparse
import hashlib
import json
from pathlib import Path

from reasoning_bench.report import read_run

# Cut near the centre of the approach cell, before the scripted probe.
CUTS = {0: 268, 3: 308, 364: 304}


def build():
    source = Path(__file__).resolve().parents[1] / "docs/research/trials"
    shared = {}
    for folder in ("escape-001", "escape-002"):
        meta, rows, _ = read_run(source / folder)
        if meta["maze"] != "escapement" or meta.get("start_at_gate"):
            raise ValueError("Expected complete Escapement trials")
        for r in rows:
            seed = r["seed"]
            key = str(seed)
            commands = r["actions"][: CUTS[seed]]
            if not r["success"] or len(commands) != CUTS[seed] or r["contact_steps"] == 0:
                raise ValueError("Expected a complete gate crossing")
            entry = shared.setdefault(key, {"scenes": {}, "commands": commands})
            if entry["commands"] != commands:
                raise ValueError(f"Different controls before takeover on {seed}")
            entry["scenes"][r["id"]] = r["scene_sha256"]
    if set(shared) != set(map(str, CUTS)) or any(len(e["scenes"]) != 2 for e in shared.values()):
        raise ValueError("Missing physical twin")
    return (
        json.dumps(shared, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    ).encode()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    data = build()
    with cli.parse_args().out.open("xb") as stream:
        stream.write(data)
    print(hashlib.sha256(data).hexdigest())
