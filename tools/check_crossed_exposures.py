"""Check which camera exposures disambiguate paired Moving Catch releases."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from lab.catch_transfer import CROSSED, STOP
from lab.experiment import run

from examples.port_catch import Policy
from tools.check_moving_catch import TASK, image_difference, replay
from tools.check_port_transfer import command_plan


def capture(seed, renderer):
    """Record the complete model requests for the standard six-command probe."""
    requests, frames = [], []

    def observe(model, role, prompt, schema, images, **kwargs):
        requests.append((role, prompt, schema))
        frames.append(images)
        paths = json.loads(requests[0][1])["waypoint_library"]
        if len(frames) == 1:
            commands = paths["lift"]
        elif len(frames) == 2:
            commands = [[*paths["lift"][-1][:-1], Policy.hold_ms]]
        else:
            commands = []
        return {"skills": [], "joints": commands}, model

    # Exercise the normal model path with a local recorder at the transport boundary.
    with patch("lab.experiment.agents.ask", observe):
        row = run(
            TASK,
            seed,
            3,
            model="probe",
            interface="joints",
            renderer=renderer,
            rgb=True,
            camera_only=True,
            calls=3,
        )
    if list(map(len, frames)) != [3, 5, 5] or len(row["trajectory"]) != 6:
        raise ValueError(f"Probe did not complete on {seed}")
    for i in (1, 2):
        if frames[i][3:] != frames[i - 1][1:3]:
            raise ValueError("Missing or stale image history")
    return requests, [f[:3] for f in frames], [s["action"] for s in row["trajectory"]]


def cases(base, renderer):
    scenes = {i: capture(i, renderer) for i in range(base, base + 4)}
    for seed, (requests, frames, probe) in scenes.items():
        if any(r != requests or p != probe or f[0] != frames[0] for r, f, p in scenes.values()):
            raise ValueError("Different text, sensors, reset views or probe")
        for idx, bit in ((1, 2), (2, 1)):
            for a, b in zip(frames[idx], scenes[seed ^ bit][1][idx]):
                if a != b:
                    raise ValueError(
                        f"Unexpected visual cue on {seed} exposure {idx}: {image_difference(a, b)}"
                    )
            if frames[idx][2] == scenes[seed ^ (3 - bit)][1][idx][2]:
                raise ValueError("No visible motion difference")
        for mode, donor in (("matched", seed), ("swap-first", seed ^ 1), ("swap-last", seed ^ 2)):
            initial, early, late = scenes[donor][1]
            actions, actor = command_plan(
                requests[0][1], [initial[0], initial[2], early[2], late[2]]
            )
            if actions[:6] != probe:
                raise ValueError("Probe mismatch")
            info = {
                "seed": seed,
                "mode": mode,
                "renderer": renderer,
                "donor": donor,
                "estimated_port_mm": round(actor.port, 4),
                "transfer_ms": actions[6][-1],
                "requests_sha256": sha256(
                    json.dumps(requests, sort_keys=True).encode()
                ).hexdigest(),
                "frames_sha256": [
                    [sha256(v).hexdigest() for v in group] for group in (initial, early, late)
                ],
                "actions_sha256": sha256(json.dumps(actions).encode()).hexdigest(),
            }
            for dt in (0.002, 0.001):
                yield seed, dt, actions, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--start", type=int, choices=range(STOP, STOP + len(CROSSED), 4), default=STOP
    )
    parser.add_argument("--renderer", choices=("mujoco", "cycles"), default="mujoco")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream, ProcessPoolExecutor(2) as pool:
        for row in pool.map(replay, cases(args.start, args.renderer)):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
