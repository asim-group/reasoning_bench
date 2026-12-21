"""Reproducible takeover of a moving tray before the passive gate is touched."""

import hashlib
import json
from pathlib import Path

PROTOCOL = "escapement-continuation-v1"
DIGEST = "b1f1b4b7b3f7ec16d12c489e3eaad7cfe7b2b65b6cc545403ba95d6b651490a4"


def _read():
    raw = Path(__file__).with_suffix(".json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Changed gate approach data")
    return json.loads(raw)


def counts():
    return {int(seed): len(entry["commands"]) for seed, entry in _read().items()}


def commands(case, scene=None):
    """The two sides of each pair share one immutable list of motor commands."""
    entry = _read().get(str(case.seed))
    if not entry or case.id not in entry["scenes"]:
        raise ValueError("--start-at-gate supports Escapement seeds 0, 3 and 364")
    if scene is not None and entry["scenes"][case.id] != scene:
        raise ValueError("Gate approach scene differs from its reference")
    return entry["commands"]


def approach(trial, case, viewer=None):
    """Simulate the complete approach and retain the last two RGB exposures."""
    sequence = commands(case, trial.scene_hash)
    trial.check_approach = True
    try:
        for i, command in enumerate(sequence):
            if i >= len(sequence) - 2:
                trial.capture()
            if viewer is not None:
                viewer.action(i + 1, command)
            trial.step(command)
            if trial.done:
                raise ValueError(f"Gate approach ended early at tick {i + 1}")
    finally:
        trial.check_approach = False
    if not (trial.grasped and trial.lifted and trial.steps == len(sequence)):
        raise ValueError("Expected a raised, gripped tray at takeover")
    trial.start_at_gate = True
    return sequence
