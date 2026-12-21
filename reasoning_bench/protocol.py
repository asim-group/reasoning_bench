"""Public observation and action contracts shared by evaluation and replay."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from balance import layout as balance
from four_marbles import layout as four_marbles
from linked_mazes.control import CONTROL_BUDGET, ContinuousTrial
from linked_mazes.layout import MOVES, solve
from linked_mazes.sim import BUDGET, Trial
from linked_mazes.suites import SUITES, cases
from marble_maze import layout as marble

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


@dataclass(frozen=True)
class Task:
    title: str
    protocol: str
    prompt: str
    instructions: dict[str, str]
    budgets: dict[str, int]
    default_track: str
    cases: Callable
    suites: dict[str, tuple[int, ...]]


MARBLE = "marble-maze"
BALANCE = "balance"
FOUR_MARBLES = "four-marbles"
FOUR_SERVO = "four-marbles-servo-v1"
TRAY_TASKS = (MARBLE, FOUR_MARBLES)
_TRAY_ACTIONS = (
    "Return [left_grip, right_grip, left_lift, right_lift, roll] in [-1, 1] at 20 Hz. "
    "Lower both hands with lift=-1 and grasp with positive grip. Negative grip releases. "
    "Lift targets range from 0 to 90 mm. Both handles must be held to lift. "
    "The robot faces you. Lower its left hand relative to its right to pitch right. "
    "Roll and pitch are limited to 0.14 rad. "
    "Positive pitch rolls right, positive roll rolls down. "
    "Proprioception gives [left_height, right_height, tray_height, roll, pitch, roll_rate, pitch_rate] "
    "in metres, radians and seconds. "
)
_SERVO_ACTIONS = (
    "The two SO-101 arms start at home, aligned with the handles with the couplings disengaged. "
    "Return [left_grip, right_grip, *left_deltas, *right_deltas] every 50 ms. "
    "Positive grip latches, zero holds, negative releases. Both must latch before moving. "
    "Give five joint target increments per arm in robot.joint_names order, each within "
    "±0.05 rad added to robot.target_rad. The motors interpolate linearly over 50 ms. "
    "Proprioception gives [left_height, right_height, tray_height, roll, pitch, roll_rate, pitch_rate] "
    "in metres, radians and seconds. Positive pitch rolls right, positive roll rolls down. "
    "Raise the tray 40–72 mm. Keep it clear of the stand. "
    "Each pad_jacobian maps five encoder increments to [x,y,z,rx,ry,rz] in mm and radians. "
)
_MARBLE_CAMERA = (
    "Estimate marble motion from overhead images. rgb_history contains up to two "
    "preceding frames, oldest first. frame_times_ms covers those frames followed by rgb. "
    "Each cell spans 36 mm. Dark plates can hide the ball. "
    "Hold within 8 mm of [0.09, 0.09] below 15 mm/s for 0.4 s. Return stop to finish."
)
TASKS = {
    TASK: Task("Linked Mazes", PROTOCOL, PROMPT, INSTRUCTIONS, BUDGETS, "discrete", cases, SUITES),
    MARBLE: Task(
        "Marble Maze",
        "marble-maze-v3",
        "Grasp both side handles, lift the tray and tilt it to roll the orange marble through "
        "the maze to the green target. Avoid the hole and hold the marble still with both hands raised.",
        {
            "continuous": _TRAY_ACTIONS
            + (
                "Marble gives tray-relative [x, y, vx, vy]. "
                "Hold within 8 mm of [0.09, 0.09] below 15 mm/s for 0.4 s. Return stop to finish."
            ),
            "servo": _SERVO_ACTIONS + _MARBLE_CAMERA,
        },
        {"continuous": 600, "servo": 600},
        "continuous",
        marble.cases,
        marble.SUITES,
    ),
    BALANCE: Task(
        "Balance",
        "balance-v5",
        balance.PROMPT,
        {"discrete": balance.INSTRUCTIONS},
        {"discrete": balance.BUDGET},
        "discrete",
        balance.cases,
        balance.SUITES,
    ),
    FOUR_MARBLES: Task(
        "Four Marbles",
        "four-marbles-v2",
        "Grasp both handles, lift the tray and tilt it to settle one marble in each of the "
        "four corner pockets. Keep all four marbles still at the same time with the tray raised.",
        {
            "continuous": _TRAY_ACTIONS
            + (
                "The marbles array contains four tray-relative [x, y, vx, vy] measurements. "
                "The pockets array lists [x, y] centres clockwise from the lower left. "
                "The occupied flags indicate which pockets contain a settled marble. "
                "Any marble can enter any pocket. Hold all four simultaneously within "
                f"{four_marbles.SEAT_RADIUS * 1000:g} mm of their respective centres and below "
                f"{four_marbles.SPEED_LIMIT * 1000:g} mm/s for {four_marbles.DWELL_MS} ms. "
                "Return stop to finish."
            ),
            "servo": _SERVO_ACTIONS
            + (
                "Follow the four orange marbles and recessed seats in the overhead RGB view. "
                "The tray interior is 216 mm across. rgb_history contains up to two "
                "preceding frames, oldest first. frame_times_ms includes the current rgb. "
                "Hold one marble in each seat within 4.5 mm of center and below 15 mm/s "
                "simultaneously for 400 ms. Return stop to finish."
            ),
        },
        {"continuous": four_marbles.BUDGET, "servo": four_marbles.BUDGET},
        "continuous",
        four_marbles.cases,
        four_marbles.SUITES,
    ),
}


def default_prompt(task, maze, *, start_at_gate=False):
    if task == FOUR_MARBLES and maze == "deflect":
        return (
            "Grasp both handles, lift the tray and settle one orange marble in each teal pocket. "
            "Two pockets have raised guards. The other two are shallow. "
            "Keep all four still at the same time with the tray raised."
        )
    if task == FOUR_MARBLES and maze == "shallow":
        return (
            "Grasp both handles, lift the tray and settle one orange marble in each teal pocket. "
            "Two of the four pockets are shallower and release a marble more easily. "
            "Keep all four still at the same time with the tray raised."
        )
    if task == FOUR_MARBLES and maze == "stagger":
        return (
            "Grasp both handles, lift the tray and settle one orange marble in each of the "
            "four shallow teal pockets inside the tray. Keep all four still at the same time "
            "with the tray raised."
        )
    if start_at_gate:
        return (
            "You take over with both hands already carrying the tray. Roll the orange marble "
            "through the purple spring-loaded gate to the green target. The gate opens in one "
            "unknown direction. There are shallow traps in front of it. Avoid red-bordered "
            "openings and hold the marble still on the target with the tray raised."
        )
    if task == MARBLE and maze in ("turnstile", "escapement"):
        return (
            "Grasp both handles, raise the tray and roll the orange marble through the "
            "purple spring-loaded gate to the green target. The gate opens in one "
            "unknown direction. Avoid red-bordered openings and hold the marble still "
            "on the target with the tray raised."
            + (" There are shallow traps in front of the gate." if maze == "escapement" else "")
        )
    if task == MARBLE and maze == "runoff":
        return (
            "Grasp both side handles, lift the tray and tilt it to roll the orange marble "
            "through the maze to the green target. Avoid the red-bordered openings and "
            "hold the marble still with both hands raised."
        )
    return TASKS[task].prompt


def policy_instructions(task, track, camera_only, camera=None, *, start_at_gate=False):
    """Keep the saved contract consistent with the channels sent to a policy."""
    if task == FOUR_MARBLES and track == "servo" and camera == "perspective":
        return (
            TASKS[task]
            .instructions[track]
            .replace(
                "overhead RGB view",
                "fixed perspective RGB view (32.5 degree vertical field of view)",
            )
        )
    if task == MARBLE and camera in ("perspective", "inspection", "skylight") and track == "servo":
        servo = _SERVO_ACTIONS
        if start_at_gate:
            servo = (
                "Both SO-101 arms are already carrying the tray. Keep the couplings engaged. "
                "The first step number includes the completed approach. " + servo.split(". ", 1)[1]
            )
        return servo + _MARBLE_CAMERA.replace(
            "overhead images", "fixed perspective images (32.5 degree vertical field of view)"
        )
    if task == MARBLE and camera_only and track == "continuous":
        return _TRAY_ACTIONS + _MARBLE_CAMERA
    return TASKS[task].instructions[track]


def action_budget(task, track, level=None):
    """Reserve one final placement after the level-specific probe allowance."""
    if task == BALANCE:
        if type(level) is not int or level not in range(1, len(balance.PROBES) + 1):
            raise ValueError("Choose a Balance level from 1 to 5")
        return balance.PROBES[level - 1] + 1
    return TASKS[task].budgets[track]


def task_cases(task, split, seeds, *, maze="classic", level=None, ball=None):
    """Resolve the same layout suite for new evaluations and saved runs."""
    spec = TASKS[task]
    if level is not None and task != BALANCE:
        raise ValueError("--level requires --task balance")
    if task == MARBLE:
        return spec.cases(split, seeds, maze=maze, ball=ball)
    if task == FOUR_MARBLES and ball in (None, "paired"):
        return spec.cases(split, seeds, paired=ball == "paired", maze=maze)
    if ball is not None:
        raise ValueError("--ball requires --task marble-maze --maze runoff")
    if maze != "classic":
        raise ValueError(f"--maze {maze} requires --task marble-maze")
    if task == BALANCE:
        return spec.cases(split, seeds, level=1 if level is None else level)
    return spec.cases(split, seeds)


def make_trial(
    track,
    layout,
    on_frame=None,
    *,
    task=TASK,
    robot="carriage",
    arm=None,
    palm_profile=None,
    occlusion="none",
    camera_only=False,
    lighting=None,
    camera=None,
    renderer=None,
    wrist_sensors=False,
    union_deck=False,
    refine_impacts=False,
    support=None,
    ball=None,
):
    if palm_profile is not None and (task != BALANCE or robot != "panda"):
        raise ValueError("Balance palm profile requires the bundled Panda")
    if refine_impacts and (task != FOUR_MARBLES or track != "servo"):
        raise ValueError("Impact refinement requires Four Marbles servo")
    if task == FOUR_MARBLES and track == "servo":
        from four_marbles.servo import FourServoTrial

        if occlusion != "none" or any(v is not None for v in (support, lighting)):
            raise ValueError("Four Marbles servo requires the uncovered SO-101 fixture")
        trial = FourServoTrial(
            layout,
            arm=arm,
            on_frame=on_frame,
            camera_only=camera_only,
            camera=camera,
            renderer=renderer,
            wrist_sensors=wrist_sensors,
            union_deck=union_deck,
            refine_impacts=refine_impacts,
            pattern=ball,
        )
        trial.robot = robot
        return trial
    if type(union_deck) is not bool or (
        union_deck and (task != MARBLE or track != "servo" or not getattr(layout, "runoff", ()))
    ):
        raise ValueError("Union deck requires a Runoff, Turnstile or Escapement servo layout")
    if support not in (None, "contact") or (
        (support or wrist_sensors) and (task != MARBLE or track != "servo")
    ):
        raise ValueError("Wrist sensors and contact support require Marble Maze servo")
    if task == BALANCE and (camera is not None or renderer is not None) and not camera_only:
        raise ValueError("Balance camera options require --camera-only")
    if (
        task != BALANCE
        and (camera is not None or renderer is not None)
        and (task != MARBLE or track != "servo")
    ):
        raise ValueError("Perspective camera requires Marble Maze servo")
    if task == BALANCE:
        from balance.control import BalanceTrial

        trial = BalanceTrial(
            layout,
            arm=arm,
            on_frame=on_frame,
            camera=camera,
            renderer=renderer,
            palm_profile=palm_profile,
        )
    elif task == FOUR_MARBLES:
        from four_marbles.control import FourMarblesTrial

        trial = FourMarblesTrial(layout, arm=arm, on_frame=on_frame)
    elif task == MARBLE:
        from marble_maze.control import MarbleTrial
        from marble_maze.servo import ServoTrial

        factory = {"continuous": MarbleTrial, "servo": ServoTrial}[track]
        if support == "contact":
            from marble_maze.support import ContactStandTrial

            factory = ContactStandTrial
        trial = factory(
            layout,
            arm=arm,
            on_frame=on_frame,
            occlusion=occlusion,
            camera_only=camera_only,
            lighting=lighting,
            **(
                {
                    "camera": camera,
                    "wrist_sensors": wrist_sensors,
                    "union_deck": union_deck,
                    "renderer": renderer,
                }
                if track == "servo"
                else {}
            ),
            ball=ball if ball is not None else "solid",
        )
    else:
        factory = {"discrete": Trial, "continuous": ContinuousTrial}[track]
        trial = factory(layout, on_frame=on_frame, arm=arm, occlusion=occlusion)
    trial.robot = robot
    return trial


def observation(trial, track, prompt, step, moved, rgb, *, task=TASK, camera_only=False):
    """Build fresh containers. The policy never receives a layout, simulator or case ID."""
    readings = trial.readings() if task == BALANCE else {}
    obs = {
        "task": task,
        "track": track,
        "prompt": prompt,
        "instructions": policy_instructions(
            task,
            track,
            camera_only,
            getattr(trial, "camera", None),
            start_at_gate=getattr(trial, "start_at_gate", False),
        ),
        "step": step,
        "remaining": action_budget(task, track, readings.get("level")) - step,
        "proprio": trial.proprio(),
    }
    if trial.drive:
        obs["robot"] = {"name": trial.robot, **trial.drive.joint_state(trial.data)}
        if task in TRAY_TASKS and track == "servo":
            obs["robot"]["target_rad"] = trial.data.ctrl.tolist()
    if task == BALANCE:
        obs.update(readings)
        if camera_only:
            obs.pop("needle_deg", None)
            if trial.camera == "scale":
                # First contact starts the exposure timer. The moving wrist
                # otherwise reveals the weight through its withdrawal phase.
                obs.pop("proprio")
                obs.pop("robot", None)
                obs["camera"] = trial.camera
            if trial.renderer:
                obs["renderer"] = trial.renderer
    if task in TRAY_TASKS:
        if task == MARBLE:
            if trial.turnstile:
                obs["maze"] = "escapement" if trial.grooves else "turnstile"
            elif trial.runoff:
                obs["maze"] = "runoff"
            if not camera_only:
                obs["marble"] = trial.marble()
        elif getattr(trial, "guarded", False):
            obs["maze"] = "deflect"
        elif getattr(trial, "staggered", False):
            obs["maze"] = "shallow" if trial.shallow else "stagger"
        elif not camera_only:
            obs.update(marbles=trial.marbles(), pockets=trial.pockets(), occupied=trial.occupied())
        obs.update(
            grasped=trial.grasped,
            grips=trial.closed.copy(),
            wrist_load_n=trial.wrist_loads(),
        )
    if task == TASK and track == "discrete":
        obs.update(state=list(trial.state), moved=moved)
    if task in TRAY_TASKS and camera_only:
        from marble_maze.control import camera_readings

        obs.update(camera_readings(trial, obs))
        if track == "servo":
            obs["robot"].update(trial.pad_readings(obs["robot"]["qpos"]))
            if trial.camera:
                obs["camera"] = trial.camera
            if trial.renderer:
                obs["renderer"] = trial.renderer
            if trial.start_at_gate:
                obs["start_at_gate"] = True
    elif rgb or camera_only:
        obs["rgb"] = trial.image()
    return obs


def apply(trial, track, action, *, task=TASK):
    """Validate a policy return and record the precise action sent to physics."""
    if task == TASK and track == "discrete":
        if not isinstance(action, str) or action not in tuple(MOVES):
            raise ValueError(f"Expected one character from {MOVES} or stop")
        return str(action), trial.move(action)
    trial.step(action)
    if task == BALANCE:
        return action, None
    return np.asarray(action).tolist(), None


def finish(case, trial, track, actions, *, task=TASK):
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
    if task == TASK and track == "discrete":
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
    if task in TRAY_TASKS and case.paired_ball:
        row["construction"] = case.paired_ball
    return row
