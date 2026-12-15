"""Public observation and action contract for task 01."""

import numpy as np

from linked_mazes.control import CONTROL_BUDGET, ContinuousTrial
from linked_mazes.layout import MOVES, solve
from linked_mazes.sim import BUDGET, Trial

TASK = "linked-mazes"
PROTOCOL = "linked-mazes-v1"
BUDGETS = {"discrete": BUDGET, "continuous": CONTROL_BUDGET}
PROMPT = (
    "Guide the orange and blue pins through their separate mazes to the two green goals. "
    "The pins are joined by a rigid bar. Keep both pins inside the walls and hold them "
    "still on their goals together."
)
INSTRUCTIONS = {
    "discrete": (
        "Each grid has 7 columns and 5 rows, numbered from the bottom left starting at 0. "
        "State is [shared column, left row, right row]. The target is [6, 2, 2]. "
        "Return one action. > and < move both pins right and left. "
        "U and D move the left pin up and down. u and d move the right pin up and down. "
        "A blocked move costs one action and returns to the previous cell. "
        "Return stop to end the attempt."
    ),
    "continuous": (
        "Return three normalized velocities [x, y, yaw] in [-1, 1] at 20 Hz. Full scales are 0.08 m/s, 0.08 m/s and 0.65 rad/s. "
        "Positive x points right, positive y points up and positive yaw rotates counterclockwise. "
        "Proprioception gives [x, y, yaw, vx, vy, yaw_rate] in metres, radians and seconds. "
        "The target pose is [0.048, 0, 0]. Return stop to end the attempt."
    ),
}


def make_trial(track, layout, on_frame=None):
    trial = {"discrete": Trial, "continuous": ContinuousTrial}[track]
    return trial(layout, on_frame=on_frame)


def observation(trial, track, prompt, step, moved, rgb):
    """Build fresh containers. The policy never receives a layout, simulator or case ID."""
    obs = {
        "task": TASK,
        "track": track,
        "prompt": prompt,
        "instructions": INSTRUCTIONS[track],
        "step": step,
        "remaining": BUDGETS[track] - step,
        "proprio": trial.data.qpos.tolist() + trial.data.qvel.tolist(),
    }
    if track == "discrete":
        obs.update(state=list(trial.state), moved=moved)
    if rgb:
        obs["rgb"] = trial.image()
    return obs


def apply(trial, track, action):
    """Validate a policy return and record the precise action sent to physics."""
    if track == "discrete":
        if not isinstance(action, str) or action not in tuple(MOVES):
            raise ValueError(f"Expected one character from {MOVES} or stop")
        return str(action), trial.move(action)
    trial.step(action)
    return np.asarray(action).tolist(), None


def finish(case, trial, track, actions):
    result = trial.result()
    row = {
        "id": case.id,
        "seed": case.seed,
        "variant": case.variant,
        "family": case.family,
        **result,
        "actions": actions,
        "steps": len(actions),
    }
    if track == "discrete":
        path = solve(case.layout)
        first = next(
            (a for i, a in enumerate(actions, 1) if a in "UD" and i not in result["blocked_at"]),
            None,
        )
        optimal = next(a for a in path if a in "UD")
        row.update(
            state=list(result["state"]),
            optimal_steps=len(path),
            first_left=first,
            first_left_optimal=None if first is None else first == optimal,
            efficiency=len(path) / len(actions) if row["success"] else 0.0,
        )
    return row
