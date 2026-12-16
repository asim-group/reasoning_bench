"""Blind Keys skill interface. Only the selected sensor traces inform decisions."""

import json
import os
import sys

HORIZON = 6
MOVES = [f"{verb} {key}" for verb in ("tap", "play") for key in range(6)]
SCHEMA = {
    "type": "object",
    "properties": {
        "moves": {
            "type": "array",
            "items": {"type": "string", "enum": MOVES},
            "maxItems": HORIZON,
        }
    },
    "required": ["moves"],
    "additionalProperties": False,
}


def decode_plan(data):
    if not isinstance(data, dict) or set(data) != {"moves"}:
        raise ValueError("Expected one moves array")
    moves = data["moves"]
    if not isinstance(moves, list) or len(moves) > HORIZON or any(m not in MOVES for m in moves):
        raise ValueError(f"Expected up to {HORIZON} named key actions")
    return moves


def channels(obs):
    enabled = [name for name in ("touch", "audio") if name in obs]
    if not enabled:
        raise ValueError("Blind Keys needs --sensors touch, audio or both")
    return enabled


def measurements(obs):
    """Compress one press on fixed time/frequency grids without comparing keys."""
    import numpy as np

    values = {}
    for channel in channels(obs):
        signal = np.asarray(obs[channel], dtype=float)
        expected = 400 if channel == "touch" else 1600
        if signal.shape != (expected,) or not np.isfinite(signal).all():
            raise ValueError(f"Expected {expected} finite {channel} samples")
        if channel == "touch":
            # 400 ms at 1 kHz. Keep the entire stroke in 20 ms windows.
            values["touch_n"] = signal.reshape(20, 20).mean(axis=1).round(4).tolist()
        else:
            # 200 ms at 8 kHz gives 5 Hz FFT spacing. Omit the Nyquist endpoint.
            power = abs(np.fft.rfft(signal)[:-1]) ** 2
            bands = power.reshape(80, 10).sum(axis=1)
            if bands.sum() > 0:
                bands *= 100 / bands.sum()
            values["audio_pct"] = bands.round(2).tolist()
    return values


def instructions(obs, history):
    senses = channels(obs)
    units = []
    if "touch" in senses:
        units.append("touch_n: 20 consecutive mean contact forces in newtons, 20 ms each.")
    if "audio" in senses:
        units.append(
            "audio_pct: percent of audio power in 80 consecutive 50 Hz bands. "
            "Index 0 covers 0-50 Hz, index 1 covers 50-100 Hz and so on up to 4000 Hz."
        )
    return f"""You operate a simulated robot pressing six identical-looking keys.
Use only the goal, interface and recorded measurements in this message. Do not use
tools, files, code, web, or external knowledge of a benchmark. Return only the moves object.

Goal: {obs["prompt"]}
Robot interface: {obs["instructions"]}
Available sensors: {", ".join(senses)}
{" ".join(units)}
Steps taken: {obs["step"]}. Actions remaining: {obs["remaining"]}.
Executed actions and measurements in order: {json.dumps(history, separators=(",", ":"))}

Choose the next 1 to {min(HORIZON, obs["remaining"])} actions as a JSON moves array.
Each action is "tap N" or "play N" for N from 0 to 5. All actions in the batch
execute before you get another observation. You may send a shorter batch to get
feedback sooner. Each play is irreversible. Return an empty array only to end the attempt."""


class KeyAgent:
    def __init__(self, decide):
        self.decide = decide
        self.reset()

    def reset(self):
        self.pending = []
        self.history = []
        self.last = None
        self.senses = None

    def act(self, obs):
        if obs["task"] != "blind-keys" or obs["track"] != "discrete" or "rgb" in obs:
            raise ValueError("Use --task blind-keys --track discrete without --rgb")
        if self.senses is None:
            self.senses = channels(obs)
        elif self.senses != channels(obs):
            raise ValueError("Sensor selection changed within an episode")
        if self.last is not None:
            self.history.append({"action": self.last, **measurements(obs)})
        if not self.pending:
            self.pending = list(self.decide(obs, self.history))
            if not self.pending:
                return "stop"
        self.last = self.pending.pop(0)
        if os.environ.get("ASTRA_TRACE") != "1":
            print(f"Step {obs['step']}  /  {self.last}", file=sys.stderr, flush=True)
        return self.last
