"""Check whether the external Keyhole Track hardware changes a physical trajectory."""

import argparse
import json
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from lab import keyhole_finish
from lab.core import Trial
from lab.experiment import joint_library
from lab.keyhole_track import Passage, build


def measure(seed, level, design):
    with closing(Trial(design)) as t:
        digest = sha256()
        start = t.ticks

        def record(trial):
            for state in (trial.data.qpos, trial.data.qvel):
                digest.update(state.tobytes())

        t.on_step = Passage(t, seed, level, record)
        t.budget *= max(map(len, design.skills.values()))
        library = joint_library(t, privileged=True)
        actions = [a for name in design.reference for a in library[name]]
        for a in actions:
            t.act(a)
        trace = t.on_step.result()
        if t.error or not t.success() or len(trace["crossings"]) != 2:
            raise ValueError(f"Trial failed at seed {seed} level {level}")
        return {
            "commands_sha256": sha256(json.dumps(actions).encode()).hexdigest(),
            "state_sha256": digest.hexdigest(),
            "ticks": t.ticks - start,
            "passage": trace,
        }


def compare(seed, level):
    with (
        patch.object(keyhole_finish, "fixture", return_value=""),
        patch.object(keyhole_finish, "grip", return_value=""),
    ):
        bare = build("keyhole-track", seed, level)
    assembled = build("keyhole-track", seed, level)
    if bare.world == assembled.world or bare.prompt != assembled.prompt:
        raise ValueError("Expected the same task with and without exterior details")
    before = measure(seed, level, bare)
    after = measure(seed, level, assembled)
    if before != after:
        raise ValueError(f"Changed motion at seed {seed} level {level}")
    return {"seed": seed, "level": level, **after}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        for seed in range(64, 68):
            for level in (1, 2, 3):
                print(json.dumps(compare(seed, level), allow_nan=False), file=stream, flush=True)
