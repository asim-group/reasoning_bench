"""Compare the Four Marbles controller with two changes, one at a time.

All three runs receive the public observations at 20 Hz. The no_velocity
condition zeros the measured marble velocities while preserving occupancy.
The max_tilt condition rescales each nonzero steering command to 0.14 rad
in its chosen direction. Neither change alters the pickup or scoring.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import mujoco
import numpy as np
from four_marbles.layout import BUDGET, SUITES, cases
from four_marbles.predict import FourMarblesPolicy
from marble_maze.control import LIFT, MAX_TILT, handles
from marble_maze.scene import HALF_SPAN

from reasoning_bench.protocol import FOUR_MARBLES, TASKS
from reasoning_bench.robots import robot_config, select_robot
from reasoning_bench.runner import episode

MODES = ("precision", "no_velocity", "max_tilt")


def max_tilt(action):
    """Invert the public handle commands before changing only the tilt magnitude."""
    _, _, left, right, tilt = action
    roll = tilt * MAX_TILT
    pitch = np.arcsin((right - left) * 0.045 / (2 * HALF_SPAN * np.cos(roll)))
    direction = np.array([roll, pitch])
    magnitude = np.linalg.norm(direction)
    if magnitude == 0:
        return action
    direction *= MAX_TILT / magnitude
    return np.clip(handles(LIFT, *direction), -1, 1).tolist()


def evaluate(job):
    mode, case = job
    robot, arm = select_robot("so101", task=FOUR_MARBLES)
    controller = FourMarblesPolicy()

    def act(obs):
        if mode == "no_velocity":
            obs = {**obs, "marbles": [[x, y, 0, 0] for x, y, _, _ in obs["marbles"]]}
        action = controller.act(obs)
        return max_tilt(action) if mode == "max_tilt" else action

    row = episode(
        case,
        "continuous",
        TASKS[FOUR_MARBLES].prompt,
        False,
        act,
        task=FOUR_MARBLES,
        robot=robot,
        arm=arm,
    )
    keys = (
        "id",
        "success",
        "reason",
        "steps",
        "time_s",
        "best_seated",
        "seated",
        "dwell_ms",
        "scene_sha256",
    )
    return mode, {key: row[key] for key in keys}


def check(split, jobs):
    suite = sorted(cases(split), key=lambda case: case.id)
    conditions = {name: {"successes": 0, "episodes": []} for name in MODES}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for mode, row in pool.map(evaluate, product(MODES, suite)):
            conditions[mode]["successes"] += int(row["success"])
            conditions[mode]["episodes"].append(row)
    robot, arm = select_robot("so101", task=FOUR_MARBLES)
    return {
        "task": FOUR_MARBLES,
        "protocol": TASKS[FOUR_MARBLES].protocol,
        "split": split,
        "mujoco": mujoco.__version__,
        "robot": "so101",
        "robot_sha256": robot_config(robot, arm, task=FOUR_MARBLES)["robot_sha256"],
        "privileged": False,
        "budget": BUDGET,
        "max_tilt_rad": MAX_TILT,
        "conditions": conditions,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SUITES, default="smoke")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    print(json.dumps(check(args.split, args.jobs), indent=2, allow_nan=False))
