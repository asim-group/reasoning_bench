"""Diagnostic matched-response rigs. All masses, damping and trim remain in v5 level 4 ranges."""

import json
from contextlib import closing

import numpy as np
from balance.control import BalanceOracle, BalanceTrial
from balance.layout import PROMPT, Layout

from examples.see_balance import Dynamic
from reasoning_bench.presets import PRESETS
from reasoning_bench.protocol import observation


def episode(p, photos, use_oracle):
    m, x, pendulum, damping, medium = p
    layout = Layout(
        level=4,
        masses=(0.085, float(medium), float(m)),
        final_reference_mm=200,
        counterweight=float(pendulum),
        trim_x=float(x),
        damping=float(damping),
    )
    with closing(BalanceTrial(layout, arm=PRESETS["panda"], camera="scale")) as trial:
        trial.robot = "panda"
        policy = Dynamic()
        measurements = []
        for i in range(7):
            obs = observation(
                trial, "discrete", PROMPT, i, False, True, task="balance", camera_only=True
            )
            assert not {"needle_deg", "robot", "proprio"}.intersection(obs)
            photos.append(obs["rgb"].copy())
            cmd = policy.act(obs)
            if cmd.startswith("place"):
                trial.step(BalanceOracle(layout).act({}) if use_oracle else cmd)
                return {
                    "parameters": list(p),
                    "measurements": measurements,
                    "estimate": policy.angles,
                    "command": BalanceOracle(layout).act({}) if use_oracle else cmd,
                    "nominal": BalanceOracle(layout).act({}),
                    "reason": trial.reason,
                    "final": trial.angle,
                }
            trial.step(cmd)
            measurements.append([trial.trace[3], trial.angle])
            if trial.reason:
                raise ValueError(trial.reason)


RIGS = (
    (0.266, 0.0451, 0.496032830605504, 0.06533162949540677, 0.177),
    (0.269, 0.0739, 0.42980920164589, 0.07273550602264978, 0.179),
)


def audit():
    photos = [[], []]
    policy = [episode(p, frames, False) for p, frames in zip(RIGS, photos, strict=True)]
    oracle = [episode(p, [], True) for p in RIGS]
    delta = np.abs(np.array(photos[0], dtype=np.int16) - np.array(photos[1], dtype=np.int16))
    diff = [
        {"count": int(np.count_nonzero(a.max(-1))), "max": int(a.max()), "mae": float(a.mean())}
        for a in delta
    ]
    return {
        "parameters": ["heavy_kg", "trim_m", "pendulum_kg", "damping", "medium_kg"],
        "measurement_ms": [160, 320],
        "policy": policy,
        "oracle": oracle,
        "rgb_difference": diff,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
