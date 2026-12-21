"""Reproducible takeover of a moving tray before the passive gate is touched."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .layout import PITCH

PROTOCOL = "escapement-continuation-v1"
DIGEST = "b1f1b4b7b3f7ec16d12c489e3eaad7cfe7b2b65b6cc545403ba95d6b651490a4"
UNION_PROTOCOL = "escapement-union-continuation-v1"
UNION_DIGEST = "ad401641b5936b88322c23da7f6567f905b1bffd9bdf418ccf424a02c9e7c4c9"


def protocol(union_deck=False):
    return UNION_PROTOCOL if union_deck else PROTOCOL


def _read(union_deck):
    name = "gate_start_union.json" if union_deck else "gate_start.json"
    raw = Path(__file__).with_name(name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != (UNION_DIGEST if union_deck else DIGEST):
        raise ValueError("Changed gate approach data")
    return json.loads(raw)


def counts(*, union_deck=False):
    return {int(seed): len(entry["commands"]) for seed, entry in _read(union_deck).items()}


def commands(case, scene=None, *, union_deck=False):
    """The two sides of each pair share one immutable list of motor commands."""
    entry = _read(union_deck).get(str(case.seed))
    if not entry or case.id not in entry["scenes"]:
        if union_deck:
            raise ValueError(
                "--start-at-gate with --union-deck supports Escapement seeds 0, 3, 17–22 and 364"
            )
        raise ValueError("--start-at-gate supports Escapement seeds 0, 3 and 364")
    if scene is not None and entry["scenes"][case.id] != scene:
        raise ValueError("Gate approach scene differs from its reference")
    return entry["commands"]


def check_handoff(trial):
    """Require a rolling marble in the approach cell at each of the three camera times."""
    pivot = trial.model.body("turnstile").pos[:2].copy()
    pivot[np.argmin(pivot)] -= PITCH / 2
    radius = trial.model.geom_size[trial.ball_geom, 0]
    if not (
        trial.grasped
        and trial.lifted
        and trial.data.qpos[2] >= 0.04
        and np.linalg.norm(trial.local[:2] - pivot) <= 0.003
        and abs(trial.local[2] - radius) < 0.0001
        and np.linalg.norm(trial.velocity) < 0.021
    ):
        raise ValueError(f"Gate handoff outside the calibrated approach at tick {trial.steps}")


def approach(trial, case, viewer=None):
    """Simulate the complete approach and retain the last two RGB exposures."""
    sequence = commands(case, trial.scene_hash, union_deck=trial.union_deck is not None)
    trial.check_approach = True
    try:
        for i, command in enumerate(sequence):
            if i >= len(sequence) - 2:
                if trial.union_deck is not None:
                    check_handoff(trial)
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
    if trial.union_deck is not None:
        check_handoff(trial)
    trial.start_at_gate = True
    return sequence
