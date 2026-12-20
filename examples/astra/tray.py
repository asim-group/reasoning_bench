"""Translate Astra's tray skills into 20 Hz actions using the public observation."""

import json
import math
import os
import sys

DELTAS = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}
SKILLS = ["pick_up", *DELTAS]
HORIZON = 5
SPACING = 0.036
GOAL = (5, 5)
SCHEMA = {
    "type": "object",
    "properties": {
        "moves": {
            "type": "array",
            "items": {"type": "string", "enum": SKILLS},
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
    if not isinstance(moves, list) or len(moves) > HORIZON or any(m not in SKILLS for m in moves):
        raise ValueError(f"Expected up to {HORIZON} named tray skills")
    return moves


def cell(obs):
    return tuple(min(5, max(0, round(p / SPACING + 2.5))) for p in obs["marble"][:2])


def instructions(obs, history):
    hazard = "red-bordered openings" if obs.get("maze") == "runoff" else "red outlined hole"
    fields = ("step", "remaining", "grasped", "grips", "wrist_load_n", "proprio", "marble")
    return f"""You operate two simulated robot arms carrying a 6 by 6 marble maze.
Use only the attached overhead RGB and the measurements below. Do not use any tools,
files, code, web, or external knowledge of a benchmark. Return only the moves object.

Goal: {obs["prompt"]}
Observation: {json.dumps({k: obs[k] for k in fields})}
Marble is [x,y,vx,vy] in tray-local SI units. Proprio is [left height, right height,
tray height, roll, pitch, roll rate, pitch rate]. Nearest cell [x,y]: {list(cell(obs))}
Executed skills and measured outcomes this episode: {json.dumps(history)}

Begin with pick_up if not grasped. This closes both grips and raises the tray.
Once grasped use only up, down, left, right. Each rolls the orange marble exactly
ONE cell in the image using tilt and braking feedback. Dots mark cell centres.
Cells run from (0,0) at bottom left to (5,5) at top right. Right increases x,
up increases y. Dark strips are walls. Avoid the {hazard}. The controller
holds the ball automatically on the green goal at (5,5).
Trace the entire route before acting, checking each edge for a wall. Backtracking
is allowed. A stalled move cancels the rest of the plan. Use feedback to revise
the route. Send only the next 1 to {HORIZON} skills in order including any pickup.
Return an empty moves array only to end this attempt."""


def handles(height, roll=0.0, pitch=0.0):
    """Convert desired tray pose to two closed grips, two heights and common roll."""
    offset = 0.145 * math.sin(pitch) * math.cos(roll)
    return [1.0, 1.0, (height - offset) / 0.045 - 1, (height + offset) / 0.045 - 1, roll / 0.14]


class TrayAgent:
    def __init__(self, decide):
        self.decide = decide
        self.reset()

    def reset(self):
        self.history = []
        self.pending = []
        self.skill = None

    def _begin(self, obs, skill):
        self.skill = skill
        self.start = obs["step"]
        self.origin = cell(obs)
        dx, dy = DELTAS.get(skill, (0, 0))
        self.target = self.origin[0] + dx, self.origin[1] + dy
        self.still = 0
        event = {"step": self.start, "skill": skill, "from": self.origin, "target": self.target}
        if os.environ.get("ASTRA_TRACE") == "1":
            print(json.dumps(event), file=sys.stderr, flush=True)
        else:
            print(
                f"Step {self.start}  /  {skill}  /  {self.origin} → {self.target}",
                file=sys.stderr,
                flush=True,
            )

    def _finish(self, obs, outcome):
        self.history.append(
            {"skill": self.skill, "from": self.origin, "to": cell(obs), "outcome": outcome}
        )
        self.skill = None

    def act(self, obs):
        if obs["task"] != "marble-maze" or obs["track"] != "continuous" or not obs.get("rgb"):
            raise ValueError("Use --task marble-maze --track continuous --rgb")
        while True:
            if self.skill is None:
                if not self.pending:
                    self.pending = list(self.decide(obs, self.history))
                    if not self.pending:
                        return "stop"
                skill = self.pending.pop(0)
                if (skill == "pick_up") == obs["grasped"]:
                    raise ValueError("Use pick_up exactly once at the start of the episode")
                self._begin(obs, skill)

            if self.skill == "pick_up":
                if not obs["grasped"]:
                    return handles(0)
                if obs["proprio"][2] < 0.060:
                    return handles(0.064)
                self._finish(obs, "lifted")
                continue

            x, y, vx, vy = obs["marble"]
            ex = (self.target[0] - 2.5) * SPACING - x
            ey = (self.target[1] - 2.5) * SPACING - y
            error, speed = math.hypot(ex, ey), math.hypot(vx, vy)
            goal = self.target == GOAL
            if not goal and error < 0.004 and speed < 0.033:
                self._finish(obs, "reached")
                continue

            # Detect a physical stall from measured motion without reading the map.
            elapsed = obs["step"] - self.start
            self.still = self.still + 1 if speed < 0.005 else 0
            stalled = elapsed >= 12 and self.still >= 4 and error > 0.018
            if stalled or (elapsed >= 28 and not (goal and error < 0.008)):
                recenter = self.skill != "recenter"
                self._finish(obs, "stalled")
                self.pending.clear()
                if recenter:
                    self._begin(obs, "recenter")
                continue

            # Hold the last target until the simulator confirms its dwell time.
            kp, kd = (15, 5) if goal else (32, 8.5)
            pitch = 0.14 * max(-0.60, min(0.60, kp * ex - kd * vx))
            roll = -0.14 * max(-0.60, min(0.60, kp * ey - kd * vy))
            return handles(0.064, roll, pitch)
