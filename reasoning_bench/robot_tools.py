"""One bounded robot operation per model decision, based on public observations only."""

from math import cos, radians, sin

import numpy as np
from marble_maze.control import LIFT, handles

from .protocol import BALANCE, FOUR_MARBLES, MARBLE, TASK, TASKS, TRAY_TASKS

_MOVES = {
    "both_left": "<",
    "both_right": ">",
    "left_up": "U",
    "left_down": "D",
    "right_up": "u",
    "right_down": "d",
}

# The YAM needs up to 14 steps to reach the handles. Use the same approach
# across arms, then allow 12 steps to raise the tray 64 mm at 110 mm/s.
_LOWER = 14
_LIFT = 12
_SETTLE = 10
_FIELDS = {
    TASK: ("state", "moved"),
    BALANCE: (
        "level",
        "rules",
        "distances_mm",
        "final_reference_mm",
        "probe_window_ms",
        "probes_left",
        "needle_deg",
        "camera",
        "renderer",
    ),
    MARBLE: ("grasped", "grips", "wrist_load_n", "marble", "time_ms", "camera", "renderer"),
    FOUR_MARBLES: (
        "grasped",
        "grips",
        "wrist_load_n",
        "marbles",
        "pockets",
        "occupied",
        "time_ms",
        "camera",
        "renderer",
    ),
}


def _task(obs):
    task = obs["task"]
    if task in TRAY_TASKS and obs["track"] == "servo":
        return task
    if task not in _FIELDS or obs["track"] != TASKS[task].default_track:
        raise ValueError("Robot tools require a supported task on its default track")
    return task


def _tool(name, description, **properties):
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


def _lift_ticks(obs):
    # Allow the paired arms to settle before the first post-pickup sensor
    # reading. The 500 ms hold counts against the 600-action budget.
    return _LIFT + (_SETTLE if obs["task"] == MARBLE and "marble" not in obs else 0)


def _actions(task, obs):
    remaining = obs["remaining"]
    if remaining <= 0:
        return
    if task in TRAY_TASKS and obs["track"] == "servo":
        grip = {"type": "integer", "enum": [-1, 0, 1]}
        deltas = {
            "type": "array",
            "minItems": 5,
            "maxItems": 5,
            "items": {"type": "number", "minimum": -50, "maximum": 50},
        }
        yield _tool(
            "servo",
            "Increment ten motor targets every tick. Each five-element list uses milliradians per 50 ms tick.",
            left_grip=grip,
            right_grip=grip,
            left_mrad=deltas,
            right_mrad=deltas,
            ticks={"type": "integer", "minimum": 1, "maximum": min(remaining, 10)},
        )
    elif task == TASK:
        yield _tool(
            "move",
            "Attempt a one-cell move on the linked boards.",
            direction={"type": "string", "enum": list(_MOVES)},
        )
    elif task == BALANCE:
        distances = obs["distances_mm"]
        bounds = (
            {"enum": list(distances)}
            if obs["level"] == 1
            else {"minimum": distances[0], "maximum": distances[1]}
        )
        fields = {
            "cube": {"type": "integer", "enum": [0, 1, 2]},
            "distance_mm": {"type": "integer", **bounds},
        }
        if obs["probes_left"] > 0 and remaining > 1:
            yield _tool("probe", "Test one weight temporarily and observe the swing.", **fields)
        yield _tool("place", "Commit one weight and lever arm. This ends the episode.", **fields)
    elif not obs["grasped"]:
        duration = _LOWER + _lift_ticks(obs)
        if remaining >= duration:
            yield _tool(
                "pick_up", f"Close both grips and lift the tray level for {duration} ticks."
            )
    else:
        yield _tool(
            "tilt",
            "Hold absolute roll and pitch targets in degrees. One tick is 50 ms.",
            roll_deg={"type": "number", "minimum": -8, "maximum": 8},
            pitch_deg={"type": "number", "minimum": -8, "maximum": 8},
            ticks={"type": "integer", "minimum": 1, "maximum": min(remaining, 10)},
        )


def tools_for(obs):
    """Offer only operations the current task, grip state and budget permit."""
    return [
        *_actions(_task(obs), obs),
        _tool("stop", "End the attempt without another robot action."),
    ]


def _validate(obs, name, arguments):
    # Rebuild the legal choices from the observation. Do not rely on a remote
    # provider enforcing the same subset of JSON Schema as the local runner.
    tool = next((t for t in tools_for(obs) if t["name"] == name), None)
    if tool is None:
        raise ValueError("Tool unavailable for this task, state or budget")
    fields = tool["parameters"]["properties"]
    if type(arguments) is not dict or arguments.keys() != fields.keys():
        raise ValueError(f"{name} requires exactly these fields: {list(fields)}")
    for key, rule in fields.items():
        value = arguments[key]
        if rule["type"] == "array":
            element = rule["items"]
            if (
                type(value) is not list
                or not rule["minItems"] <= len(value) <= rule["maxItems"]
                or any(
                    type(v) not in (int, float) or not element["minimum"] <= v <= element["maximum"]
                    for v in value
                )
            ):
                raise ValueError(f"{key} requires five increments in [-50,50] mrad")
            continue
        types = {"number": (int, float), "integer": (int,), "string": (str,)}
        if type(value) not in types[rule["type"]]:
            raise ValueError(f"{key} must have type {rule['type']}")
        if "enum" in rule:
            if value not in rule["enum"]:
                raise ValueError(f"{key} must be one of {rule['enum']}")
        elif not rule["minimum"] <= value <= rule["maximum"]:
            raise ValueError(f"{key} must be between {rule['minimum']} and {rule['maximum']}")


def commands(obs, name, arguments):
    """Translate a validated call into native actions without consulting the world model."""
    _validate(obs, name, arguments)
    if name == "stop":
        return ["stop"]
    if name == "move":
        return [_MOVES[arguments["direction"]]]
    if name == "servo":
        deltas = arguments["left_mrad"] + arguments["right_mrad"]
        command = [arguments["left_grip"], arguments["right_grip"], *(v / 1000 for v in deltas)]
        return [command.copy() for _ in range(arguments["ticks"])]
    if name in ("probe", "place"):
        return [f"{name} {arguments['cube']} {arguments['distance_mm']}"]
    if name == "pick_up":
        return [handles(0) for _ in range(_LOWER)] + [
            handles(LIFT) for _ in range(_lift_ticks(obs))
        ]
    roll, pitch = radians(arguments["roll_deg"]), radians(arguments["pitch_deg"])
    return [handles(LIFT, roll, pitch) for _ in range(arguments["ticks"])]


def _compact(value):
    if isinstance(value, (tuple, list)):
        return [_compact(item) for item in value]
    return round(value, 6) if isinstance(value, float) else value


def _validate_tray_estimate(obs, enabled):
    if enabled is False:
        return
    if (
        enabled is not True
        or obs.get("task") not in TRAY_TASKS
        or obs.get("track") != "servo"
        or not {"midpoint_mm", "handle_wrenches"} <= obs.get("robot", {}).keys()
    ):
        raise ValueError("Tray estimate requires tray servo control with wrist sensors")


def estimate_tray(measurements):
    """Estimate tray-center travel using only the values in a public agent request.

    The pad midpoint lies 30 mm above the deck along its local normal. Use
    roll and pitch for that offset, neglecting small yaw and treating measured
    angular velocities as angle rates. This approximation excludes grip flex.
    """
    _validate_tray_estimate(measurements, True)
    if not measurements["grasped"]:
        return None
    robot = measurements["robot"]
    roll, pitch, wx, wy = measurements["proprio"][3:7]
    midpoint = np.asarray(robot["midpoint_mm"][:2])
    jacobian = np.asarray(robot["pad_jacobian"])[:, :2, :]
    rates = np.asarray(robot["qvel"]).reshape(2, 5)
    velocity = np.einsum("ijk,ik->ij", jacobian, rates).mean(axis=0)
    normal = np.array([sin(pitch) * cos(roll), -sin(roll)])
    rate = np.array(
        [
            wy * cos(pitch) * cos(roll) - wx * sin(pitch) * sin(roll),
            -wx * cos(roll),
        ]
    )
    return {
        "xy_mm": (np.round(midpoint - 30 * normal, 1) + 0.0).tolist(),
        "vxy_mm_s": (np.round(velocity - 30 * rate, 1) + 0.0).tolist(),
    }


def servo_warning(measurements, action):
    """Check one proposed repetition using only the rounded robot packet.

    The Jacobian projects motor target changes. It cannot predict contact,
    motor lag or overshoot. This monitor never proposes replacement actions.
    """
    if not measurements["grasped"]:
        return None
    robot = measurements["robot"]
    jacobian = np.asarray(robot["pad_jacobian"])
    dq = np.asarray(action[2:]).reshape(2, 5)
    next_z = measurements["proprio"][2] * 1000 + np.einsum("ij,ij->i", jacobian[:, 2, :], dq).mean()
    moment = np.linalg.norm(np.asarray(robot["handle_wrenches"])[:, 3:], axis=1).max()
    # The norm of two quantized components can round one ulp below
    # the threshold, e.g. 0.081 and 0.108 N m.
    if next_z <= 72.0 and moment < np.nextafter(0.135, 0.0):
        return None
    return {
        "reason": "height" if next_z > 72.0 else "moment",
        "next_z_mm": round(float(next_z), 3),
        "peak_nm": round(float(moment), 5),
    }


def describe(obs, *, tray_estimate=False):
    """Copy the measured state. Image and goal travel separately in the model request."""
    keys = ("task", "track", "step", "remaining", "proprio", *_FIELDS[_task(obs)])
    state = {key: _compact(obs[key]) for key in keys if key in obs}
    if "robot" in obs:
        robot = obs["robot"]
        state["robot"] = {
            k: _compact(robot[k])
            for k in (
                "name",
                "joint_names",
                "qpos",
                "qvel",
                "target_rad",
                "pad_jacobian",
                "midpoint_mm",
                "handle_wrenches",
            )
            if k in robot
        }
    if tray_estimate is not False:
        _validate_tray_estimate(state, tray_estimate)
        state["tray_estimate"] = estimate_tray(state)
    return state


def instructions(obs, *, tray_estimate=False):
    """Explain coordinates, time and win conditions in terms of the available tools."""
    _validate_tray_estimate(obs, tray_estimate)
    task = _task(obs)
    common = (
        "Each call returns fresh measurements unless the episode ends. "
        "Use stop only to give up. Joint positions and velocities use radians and rad/s "
        "for hinges, metres and m/s for slides. "
    )
    if task == TASK:
        return common + (
            "Each maze has 7 columns and 5 rows, indexed from zero at bottom left. "
            "State is [shared column, left row, right row]. Reach [6, 2, 2]. "
            "Horizontal moves require both paths to be clear. Vertical moves change "
            "one pin by one row. Up increases its row. A blocked move costs a step "
            "and gives moved=false. Proprio is [x_m, y_m, yaw_rad, vx_m/s, vy_m/s, yaw_rate_rad/s]."
        )
    if task == BALANCE:
        sense = "Proprio is [x, y, z, jaw opening] in metres. "
        if obs.get("camera") == "scale":
            common = "Choose one operation at a time. Use stop only to give up. "
            sense = "Only the camera shows the physical response. Arm telemetry is withheld. "
        readout = (
            "needle_deg samples the last probe every 40 ms from first loaded contact. "
            "Positive means right side down."
            if "needle_deg" in obs
            else "Read the needle from the image after each probe."
        )
        return (
            common
            + (
                "Weights 0, 1, 2 start left to right. Choose a weight and its distance in mm "
                "to the right of the pivot. The arm returns each tested weight before the "
                "next operation. The 100 g reference is 240 mm left during probes and moves "
                "to final_reference_mm for the final placement. The beam is always free. "
                "It starts at the left stop (-18 degrees) and a light load may leave it there. "
                "Distances follow the tilted deck. Place the heaviest weight and let the beam "
                "settle within 1.5 degrees at under "
                "1 degree/s for 600 ms. "
            )
            + sense
            + readout
        )
    sensing = (
        "Estimate orange ball motion from overhead images in chronological order. "
        "image_times_ms gives exposure times in simulated milliseconds. "
        "Opaque covers can hide the ball. Dark narrow rails are walls. "
        if task == MARBLE and "marble" not in obs
        else "Measurements use tray-centred [x, y, vx, vy] in metres and m/s. "
    )
    tray = (
        "Use pick_up once to grasp both handles and lift. Tilt keeps both grips closed. "
        "Target absolute angles in degrees. Positive pitch accelerates right (+x), positive "
        "roll accelerates down (-y). Zero levels the tray while marbles can still coast. "
        "The target slews at up to 1.2 rad/s. Each tick consumes one of the remaining "
        f"50 ms steps. {sensing}"
        "Proprio gives left, right and tray heights in metres, roll and pitch in radians, "
        "then their rates in rad/s. Wrist loads use newtons. "
    )
    holes = (
        "red-bordered openings"
        if obs.get("maze") in ("runoff", "turnstile", "escapement")
        else "red hole"
    )
    if obs["track"] == "servo":
        if task == FOUR_MARBLES:
            recesses = {
                "stagger": "shallow interior",
                "shallow": "wide interior",
                "deflect": "wide interior",
            }.get(obs.get("maze"), "corner")
            sensing = (
                f"Track all four orange marbles and {recesses} recesses in the overhead images. "
                "image_times_ms gives exposure times in simulated milliseconds. "
                "The flat tray interior is 216 mm across. Each ball is 12 mm in diameter. "
            )
            if obs.get("camera") == "perspective":
                sensing = sensing.replace(
                    "overhead images.",
                    "fixed perspective images (32.5 degrees vertical field of view). "
                    "The apparent scale changes while lifting.",
                )
        elif obs.get("camera") in ("perspective", "inspection", "skylight"):
            sensing = (
                "Images show the two arms and tray from a fixed perspective camera, 32.5 degrees "
                "vertical field of view. Scale changes as you lift. Use image_times_ms to estimate "
                "motion. Dark plates can hide the ball. "
            )
        pickup = (
            "Both SO-101 arms are already carrying the raised tray. Keep both grips at 0 "
            "to maintain their current engagement. The completed approach counts toward "
            "the 600 ticks. You control all motion from here. "
            if obs.get("start_at_gate")
            else "Two SO-101 arms start aligned on opposite handles. Grip 1 engages the coupling, "
            "0 maintains it and -1 releases. Engage both before or with the first motion. "
        )
        tray = pickup + (
            "Each servo call adds the supplied milliradians to target_rad EVERY 50 ms tick. "
            "For each arm use joint_names order. Zero increments hold motor targets. "
            "Each pad_jacobian gives six rows of local derivatives for the five joints, "
            "world x,y,z in mm and rx,ry,rz in radians per radian. Handles are 290 mm apart. "
            "The robot faces you with its left hand at +x. Handle pitch is passive. "
            "Proprio gives left and right handle heights relative to rest, tray height in metres, "
            "roll, pitch in radians then their rates. Positive roll accelerates down, pitch right. "
            "Raise the tray 40 to 72 mm and keep it clear of the stand. Stay within 15 mm lateral "
            "travel, 0.15 rad slope, 0.05 rad yaw, 0.15 m/s vertical, 0.20 m/s lateral and 1.5 rad/s "
            "rotation. Each handle is limited to 4 N and 0.18 N m. Wrist readings give vertical "
            "load in N. Each motor is limited to 1.5 N m. " + sensing
        )
        if "handle_wrenches" in obs.get("robot", {}):
            tray += (
                "midpoint_mm estimates the displacement of the midpoint between pads from home "
                "in world [x,y,z] using quantized encoders. Lateral travel is the horizontal "
                "distance from home. handle_wrenches gives left then right [Fx,Fy,Fz,Mx,My,Mz] "
                "on the tray in world axes, N and N m, averaged over the last 10 ms. "
                "The simulator checks instantaneous loads and travel every millisecond. "
            )
        if tray_estimate:
            tray += (
                "The 15 mm lateral travel limit applies at the tray center, 30 mm below the "
                "handle midpoint along the tray normal. While grasped, tray_estimate gives "
                "its approximate world [x,y] displacement from home in xy_mm and velocity "
                "in vxy_mm_s. Both use the public encoders, pad Jacobians and tilt readings. "
                "Velocity can change during a tick and holding targets does not stop motion "
                "instantly. The estimate is null before grasping. "
            )
    if task == FOUR_MARBLES and obs["track"] == "servo":
        return (
            common
            + tray
            + (
                "All four marbles share the tilt. Hold one marble in each pocket within "
                "4.5 mm of its center, below 15 mm/s, for 400 ms simultaneously."
            )
        )
    goal = (
        "The 6 by 6 maze has 36 mm cells. The bottom-left centre is [-0.09, -0.09]. "
        f"Avoid the {holes}. Stay within 8 mm of [0.09, 0.09] below 15 mm/s for 400 ms."
        if task == MARBLE
        else "All four marbles share the tilt. Pockets give [x, y] in metres. "
        "Each occupied flag indicates a settled marble in that pocket. Hold one marble "
        "in each pocket within 4.5 mm of its centre and below 15 mm/s for 400 ms together."
    )
    return common + tray + goal
