"""A short-horizon robotics agent using the signed-in Codex CLI."""

import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import balance, tilt, tray
else:
    import balance
    import tilt
    import tray

MODEL = "gpt-6.3-astra"
HORIZON = 5
NAMES = {
    "both_right": ">",
    "both_left": "<",
    "orange_up": "U",
    "orange_down": "D",
    "blue_up": "u",
    "blue_down": "d",
}
SCHEMA = {
    "type": "object",
    "properties": {
        "moves": {
            "type": "array",
            "items": {"type": "string", "enum": list(NAMES)},
            "maxItems": HORIZON,
        }
    },
    "required": ["moves"],
    "additionalProperties": False,
}


def decode_plan(data):
    """Allow only the six named motor primitives and an empty plan to stop."""
    if not isinstance(data, dict) or set(data) != {"moves"}:
        raise ValueError("Expected one moves array")
    moves = data["moves"]
    if not isinstance(moves, list) or len(moves) > HORIZON:
        raise ValueError(f"Expected up to {HORIZON} moves")
    if any(not isinstance(move, str) or move not in NAMES for move in moves):
        raise ValueError("Unknown robot action")
    return "".join(NAMES[move] for move in moves)


def instructions(obs, history):
    return f"""You operate a simulated tabletop robot through six motion primitives.
Use only the attached overhead RGB and the measurements below. Do not use any tools,
files, code, web, or external knowledge of a benchmark. Return only the moves object.

Goal: {obs["prompt"]}
Robot interface: {obs["instructions"]}
Allowed names and their command codes: {json.dumps(NAMES)}
Observation: {json.dumps({k: obs[k] for k in ("state", "step", "remaining", "moved", "proprio")})}
Executed commands with measured outcomes this episode: {json.dumps(history)}

The orange pin is on the left board, the blue pin on the right. Dark thin walls
separate ivory cells. Dots mark cell centres. The silver bar is the moving tool.
Measured state is [common column, orange row, blue row]. Rows increase UP.
Use the geometry of both boards. Horizontal moves require both passages to be open.
An individual vertical move leaves the other pin in its cell. A collision can end
the episode immediately. Backtracking is allowed. Check each proposed move from
the state AFTER the preceding move. Plan to reach both goals, then send only the
next 1 to {min(HORIZON, obs["remaining"])} moves in order. A fresh image and feedback
will follow. Return an empty moves array only to end this attempt."""


def decide(obs, history, *, direct_tilt=False):
    """One fresh model call. Only public observations and action history cross the boundary."""
    visual_maze = obs["task"] == "marble-maze" and "marble" not in obs
    direct_tilt = direct_tilt or obs["task"] == "four-marbles" or visual_maze
    if direct_tilt and obs["task"] not in tilt.TASKS:
        raise ValueError("--direct-tilt requires --task marble-maze or --task four-marbles")
    frame = base64.b64decode(obs["rgb"], validate=True)
    previous_frames = []
    if obs["task"] == "balance":
        prompt = balance.instructions(obs, history)
        state = f"level {obs['level']}, {obs['probes_left']} probes left"
        schema_data = balance.schema(obs)
        decode = partial(balance.decode_plan, obs=obs)
        if "needle_deg" not in obs:
            # The last recorded probe produced the current image.
            previous_frames = [base64.b64decode(h["rgb"], validate=True) for h in history[:-1]]
    elif obs["task"] in tilt.TASKS:
        interface = tilt if direct_tilt else tray
        prompt = interface.instructions(obs, history)
        if visual_maze:
            previous_frames = [base64.b64decode(png, validate=True) for png in obs["rgb_history"]]
            state = f"overhead images at {obs['frame_times_ms']} ms"
        elif obs["task"] == "four-marbles":
            state = f"{sum(obs['occupied'])}/4 pockets occupied"
        else:
            state = list(tray.cell(obs))
        schema_data, decode = interface.SCHEMA, interface.decode_plan
    else:
        prompt = instructions(obs, history)
        state = obs["state"]
        schema_data, decode = SCHEMA, decode_plan
    start = time.monotonic()
    print(
        f"{MODEL}  /  planning from {state} at step {obs['step']}",
        file=sys.stderr,
        flush=True,
    )
    with TemporaryDirectory(prefix="bench-robot-") as tmp:
        folder = Path(tmp)
        schema = folder / "moves.json"
        schema.write_text(json.dumps(schema_data), encoding="utf-8")
        cmd = [
            "codex",
            "exec",
            "--ephemeral",
            "--ignore-user-config",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--color",
            "never",
            "--model",
            MODEL,
            "-c",
            'model_reasoning_effort="medium"',
            "-c",
            'web_search="disabled"',
        ]
        for feature in (
            "shell_tool",
            "unified_exec",
            "apps",
            "plugins",
            "multi_agent",
            "browser_use",
            "computer_use",
            "image_generation",
        ):
            cmd.extend(["--disable", feature])
        cmd.extend(["--output-schema", str(schema)])
        for index, png in enumerate([*previous_frames, frame], start=1):
            image = folder / f"camera-{index}.png"
            image.write_bytes(png)
            cmd.extend(["--image", str(image)])
        cmd.append("-")
        proc = subprocess.run(
            cmd, check=False, input=prompt, text=True, capture_output=True, cwd=folder, timeout=165
        )
    if proc.returncode:
        # Keep raw CLI logs, account information and credentials out of the benchmark.
        category = next(
            (
                s
                for s in (
                    "usage limit",
                    "rate limit",
                    "not logged in",
                    "unauthorized",
                    "unsupported",
                    "not supported",
                    "invalid schema",
                    "connection",
                    "model not found",
                    "unknown feature",
                )
                if s in proc.stderr.lower()
            ),
            "check codex login status and CLI compatibility",
        )
        raise RuntimeError(f"Codex failed ({proc.returncode}): {category}")
    reported = re.search(r"^model:\s+(\S+)", proc.stderr, re.MULTILINE)
    if not reported or reported[1] != MODEL:
        raise RuntimeError("The Codex CLI did not confirm the requested model")
    if re.search(r"^(?:exec$|tool |web search|apply patch)", proc.stderr, re.MULTILINE):
        raise RuntimeError("Tool use is outside this evaluation")
    plan = json.loads(proc.stdout)
    moves = decode(plan)
    event = {
        "model": reported[1],
        "step": obs["step"],
        "state": state,
        "moves": moves,
        "seconds": round(time.monotonic() - start, 3),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "camera_png_sha256": hashlib.sha256(frame).hexdigest(),
    }
    if previous_frames:
        event["previous_camera_png_sha256"] = [
            hashlib.sha256(p).hexdigest() for p in previous_frames
        ]
    if os.environ.get("ASTRA_TRACE") == "1":
        print(json.dumps(event), file=sys.stderr, flush=True)
    else:
        if obs["task"] == "balance":
            labels = moves
        elif direct_tilt:
            labels = "  /  ".join(
                f"roll {p['roll_deg']}° pitch {p['pitch_deg']}° for {50 * p['ticks']} ms"
                for p in moves
            )
        else:
            labels = "  /  ".join(name.replace("_", " ") for name in plan["moves"])
        print(f"Plan in {event['seconds']} s   {labels or 'stop'}", file=sys.stderr, flush=True)
    return moves


class Agent:
    def __init__(self, decide):
        self.decide = decide
        self.reset()

    def reset(self):
        self.history = []
        self.pending = ""
        self.last = None

    def act(self, obs):
        if obs["task"] != "linked-mazes" or obs["track"] != "discrete" or not obs.get("rgb"):
            raise ValueError("Use --task linked-mazes --track discrete --rgb")
        if self.last is not None:
            self.history.append({"move": self.last, "moved": obs["moved"], "state": obs["state"]})
            if not obs["moved"]:
                print("Move blocked. Requesting a new plan.", file=sys.stderr, flush=True)
                self.pending = ""
        if not self.pending:
            self.pending = self.decide(obs, self.history)
            if not self.pending:
                return "stop"
        self.last, self.pending = self.pending[0], self.pending[1:]
        return self.last


def main(*, direct_tilt=False):
    agent = None
    for line in sys.stdin:
        request = json.loads(line)
        try:
            if request["op"] == "reset":
                agent = None
                reply = {"ok": True}
            elif request["op"] == "act":
                visual_maze = (
                    request["obs"]["task"] == "marble-maze" and "marble" not in request["obs"]
                )
                if agent is None and (direct_tilt or visual_maze):
                    agent = tilt.TiltAgent(partial(decide, direct_tilt=True))
                elif agent is None:
                    factory = {
                        "marble-maze": tray.TrayAgent,
                        "four-marbles": tilt.TiltAgent,
                        "balance": balance.BalanceAgent,
                    }.get(request["obs"]["task"], Agent)
                    agent = factory(decide)
                reply = {"action": agent.act(request["obs"])}
            else:
                reply = {"error": "Unsupported operation"}
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            reply = {"error": str(exc)}
        print(json.dumps(reply, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--direct-tilt",
        action="store_true",
        help="Control Marble Maze tilt pulses. Automatic for Four Marbles.",
    )
    main(**vars(parser.parse_args()))
