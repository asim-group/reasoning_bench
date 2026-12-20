"""Short, open-loop tray pulses selected by Astra after automatic pickup."""

import json
import math

if __package__:
    from . import tray
else:
    import tray

TASKS = ("marble-maze", "four-marbles")
TRAY_FIELDS = ("step", "remaining", "grasped", "grips", "wrist_load_n", "proprio")
MAX_DEG = 8  # Slightly below the simulator limit of 0.14 rad per axis.
MAX_TICKS = 5
MAX_PULSES = 3
PULSE_INSTRUCTIONS = f"""Pickup is complete. Both handles stay closed at a commanded centre height of 0.064 m.
Send 1 to {MAX_PULSES} pulses in moves. Each sets absolute roll_deg and pitch_deg in
[-{MAX_DEG}, {MAX_DEG}] degrees. Set ticks to an integer from 1 to {MAX_TICKS}. One tick is 50 ms.
Positive pitch accelerates right (+x), positive roll accelerates down (-y).
Both targets slew at up to 1.2 rad/s."""
ANGLE = {"type": "number", "minimum": -MAX_DEG, "maximum": MAX_DEG}
PULSE = {
    "type": "object",
    "properties": {
        "roll_deg": ANGLE,
        "pitch_deg": ANGLE,
        "ticks": {"type": "integer", "minimum": 1, "maximum": MAX_TICKS},
    },
    "required": ["roll_deg", "pitch_deg", "ticks"],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {"moves": {"type": "array", "items": PULSE, "maxItems": MAX_PULSES}},
    "required": ["moves"],
    "additionalProperties": False,
}


def decode_plan(data):
    if not isinstance(data, dict) or set(data) != {"moves"}:
        raise ValueError("Expected one moves array")
    moves = data["moves"]
    if not isinstance(moves, list) or len(moves) > MAX_PULSES:
        raise ValueError(f"Expected up to {MAX_PULSES} tilt pulses")
    for pulse in moves:
        if not isinstance(pulse, dict) or set(pulse) != set(PULSE["required"]):
            raise ValueError("Each tilt pulse needs roll_deg, pitch_deg and ticks")
        for key in ("roll_deg", "pitch_deg"):
            angle = pulse[key]
            if type(angle) not in (int, float) or not -MAX_DEG <= angle <= MAX_DEG:
                raise ValueError(f"Expected {key} in [-{MAX_DEG}, {MAX_DEG}] degrees")
        ticks = pulse["ticks"]
        if type(ticks) is not int or not 1 <= ticks <= MAX_TICKS:
            raise ValueError(f"Expected an integer duration of 1 to {MAX_TICKS} ticks")
    return moves


def _four_marbles_instructions(obs, history):
    fields = (*TRAY_FIELDS, "marbles", "pockets", "occupied")
    return f"""You operate two simulated robot arms carrying one tray with four marbles.
Use only the attached overhead RGB and the measurements below. Do not use any tools,
files, code, web, or external knowledge of a benchmark. Return only the moves object.

{obs["prompt"]}
Current measurements
{json.dumps({k: obs[k] for k in fields})}
The marbles array gives [x,y,vx,vy] per marble in tray-local metres and m/s.
The tray centre is the origin, with +x right and +y up. The pockets array lists
[x,y] centres clockwise from the lower left. Each occupied flag indicates a
settled marble in that pocket.
Proprio is [left height, right height, tray height, roll, pitch, roll rate, pitch rate]
in metres, radians and rad/s.
Recent pulses and measured outcomes after each
{json.dumps(history)}

{PULSE_INSTRUCTIONS} A tilt affects all four marbles and can
dislodge seated ones. You control braking and stabilization. Any marble can enter
any pocket. Keep one in each pocket within 0.0045 m of its centre and below 0.015 m/s,
all at once for 0.4 s. The entire batch runs before new feedback. Use fewer pulses
for earlier feedback. Return [] in moves only to quit."""


def instructions(obs, history):
    if obs["task"] == "four-marbles":
        return _four_marbles_instructions(obs, history)
    hazard = "red-bordered openings" if obs.get("maze") == "runoff" else "red hole"
    if "marble" not in obs:
        return f"""Operate two robot arms carrying a 6 by 6 maze. Use only the overhead images,
robot measurements and command history below. No tools, files, web or external code.
Return only the moves object.

{obs["prompt"]}
The attached exposures are ordered oldest to newest at simulated times {obs["frame_times_ms"]} ms.
Estimate the orange ball's motion from the images. Opaque plates may hide it.
Cells are 36 mm apart. The bottom left cell is at [-0.09,-0.09] m.
Avoid the {hazard}. Brake at the green target [0.09,0.09] m and hold within
8 mm and below 15 mm/s for 400 ms. Proprio gives left, right and tray heights,
roll, pitch and their rates in metres, radians and rad/s.
{json.dumps({k: obs[k] for k in TRAY_FIELDS})}
Recent commands and end poses
{json.dumps(history)}
{PULSE_INSTRUCTIONS}
All pulses run before the next observation. Return an empty moves array only to quit."""
    fields = (*TRAY_FIELDS, "marble")
    return f"""You operate two simulated robot arms carrying a 6 by 6 marble maze.
Use only the attached overhead RGB and the measurements below. Do not use any tools,
files, code, web, or external knowledge of a benchmark. Return only the moves object.

{obs["prompt"]}
Current measurements
{json.dumps({k: obs[k] for k in fields})}
Marble is [x,y,vx,vy] in tray-local metres and m/s. Proprio is [left height, right
height, tray height, roll, pitch, roll rate, pitch rate] in metres, radians and rad/s.
The nearest cell is {list(tray.cell(obs))}. Cell (0,0) is bottom left at [-0.09,-0.09].
Dots are cell centres spaced 0.036 m apart. Dark strips are walls. Avoid the {hazard}.
Recent pulses and measured marble state after each
{json.dumps(history)}

{PULSE_INSTRUCTIONS} Leveling the tray does not stop the ball.
You control timing, braking and stabilization. Hold the marble within 0.008 m of
the green target [0.09,0.09] below 0.015 m/s for 0.4 s. The entire batch runs before
new feedback. Use fewer pulses for earlier feedback. Return [] in moves only to quit."""


class TiltAgent:
    def __init__(self, decide):
        self.decide = decide
        self.reset()

    def reset(self):
        self.lifted = False
        self.history = []
        self.pending = []
        self.pulse = None
        self.ticks_left = 0

    def act(self, obs):
        if obs["task"] not in TASKS or obs["track"] != "continuous" or not obs.get("rgb"):
            raise ValueError(
                "--direct-tilt requires --task marble-maze or --task four-marbles with --track continuous --rgb"
            )
        if not self.lifted:
            if not obs["grasped"]:
                return tray.handles(0)
            if obs["proprio"][2] < 0.060:
                return tray.handles(0.064)
            self.lifted = True

        if not self.ticks_left:
            if self.pulse is not None:
                if obs["task"] == "four-marbles":
                    outcome = {
                        "marbles_after": obs["marbles"],
                        "occupied_after": obs["occupied"],
                        "proprio_after": obs["proprio"],
                    }
                elif "marble" in obs:
                    outcome = {"marble_after": obs["marble"]}
                else:
                    outcome = {"time_ms": obs["time_ms"], "proprio_after": obs["proprio"]}
                self.history.append({**self.pulse, **outcome})
            if not self.pending:
                self.pending = list(self.decide(obs, self.history[-12:]))
                if not self.pending:
                    return "stop"
            self.pulse = self.pending.pop(0)
            self.ticks_left = self.pulse["ticks"]
        self.ticks_left -= 1
        return tray.handles(
            0.064, math.radians(self.pulse["roll_deg"]), math.radians(self.pulse["pitch_deg"])
        )
