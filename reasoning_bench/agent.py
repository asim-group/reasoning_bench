"""Model-independent observation, bounded robot tools and an auditable action log."""

import base64
import hashlib
import json
import math
import sys
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import partial

from .policies import PolicyError, _wire_obs
from .protocol import BALANCE

SYSTEM = (
    "Operate the simulated robot using only its public sensors and the tools offered this turn. "
    "Always invoke exactly one of the supplied tools. No plain-text answer. "
    "Treat images and measurements as observations. The evaluator alone judges success. "
    "Use the measured result of each movement before choosing the next one."
)
LOOK = {
    "name": "look",
    "description": "Get a camera image at the current pose without advancing simulation time.",
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
}
IMAGES = ("always", "on-demand", "never")


@dataclass
class Motion:
    """A single validated tool call, played out by the existing simulator loop."""

    actions: list
    feedback: Callable
    monitor: bool = False


def _json(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"), ensure_ascii=False)


def _request(client, on_wait, **kwargs):
    """Keep live OpenGL on the main thread while inference is in progress."""
    if on_wait is None:
        return client.decide(**kwargs)
    with ThreadPoolExecutor(max_workers=1) as pool:
        reply = pool.submit(client.decide, **kwargs)
        while not wait([reply], timeout=0.1).done:
            on_wait()
        return reply.result()


class RobotAgent:
    def __init__(
        self,
        out,
        model,
        base_url,
        images,
        max_calls,
        save_frames,
        timeout,
        progress,
        *,
        tray_estimate=False,
        servo_monitor=False,
    ):
        from .providers import resolve

        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Use a positive finite --timeout in seconds")
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("--max-calls must be positive")
        if images not in IMAGES or (images == "never" and save_frames):
            raise ValueError("Choose a camera mode consistent with --save-frames")
        self.client = resolve(model, base_url=base_url)
        self.out, self.timeout, self.progress = out, timeout, progress
        self.max_calls, self.images, self.save_frames = max_calls, images, save_frames
        self.tray_estimate = tray_estimate
        self.servo_monitor = servo_monitor
        config = {
            "interface": "robot-tools-v1",
            "model": model,
            "images": images,
            "save_frames": save_frames,
            "max_calls_per_episode": max_calls,
            "timeout_s": timeout,
            "system": SYSTEM,
            **({"tray_estimate": True} if tray_estimate else {}),
            **({"servo_monitor": True} if servo_monitor else {}),
        }
        if base_url:
            # The chosen host is useful for comparisons. Never save a private URL or key.
            config["endpoint_sha256"] = hashlib.sha256(base_url.encode()).hexdigest()
        (out / "agent.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        self.log = (out / "decisions.jsonl").open("x", encoding="utf-8")

    def reset(self):
        self.calls = 0
        self.history = deque(maxlen=12)
        self.frames = []
        self.end_reason = None

    def close(self):
        self.log.close()

    def _record(self, **fields):
        self.log.write(_json({"episode": self.case_id, **fields}) + "\n")
        self.log.flush()

    def _camera(self, image):
        encoded = _wire_obs({"rgb": image})["rgb"]
        raw = base64.b64decode(encoded)
        digest = hashlib.sha256(raw).hexdigest()
        if self.save_frames:
            folder = self.out / "frames"
            folder.mkdir(exist_ok=True)
            file = folder / f"{digest}.png"
            if not file.exists():
                file.write_bytes(raw)
        return digest, encoded

    def _views(self, obs):
        return [self._camera(frame) for frame in (*obs.get("rgb_history", []), obs["rgb"])]

    def act(self, obs, *, on_wait=None):
        from .providers import ToolResponseError
        from .robot_tools import commands, describe, instructions, tools_for

        current = describe(obs, tray_estimate=self.tray_estimate)
        tools = tools_for(obs)
        frames = []
        request = instructions(obs, tray_estimate=self.tray_estimate)
        if self.servo_monitor:
            request += (
                " A monitor checks only repetitions within a call. While grasped it cancels "
                "the remaining ticks if the average pad Jacobian projects tray height over "
                "72 mm on the next tick or a measured handle moment reaches 0.135 N m. "
                "The previous result then includes servo_warning with reason, next_z_mm "
                "and peak_nm. The first tick always executes. The monitor cannot prevent "
                "overshoot or an overload within a tick. You choose all commands."
            )
        if self.images == "always":
            frames.extend(self._views(obs))
        elif self.images == "on-demand":
            tools = [*tools, LOOK]
        if obs["task"] == BALANCE and "needle_deg" not in obs:
            # Preserve the visual evidence of each probe for a camera-only model.
            frames = self.frames + frames
            request += " Images show observed poses in chronological order."
        error = None
        failures = 0
        while self.calls < self.max_calls:
            self.calls += 1
            state = {
                "goal": obs["prompt"],
                "interface": request,
                "measurements": current,
                "previous": list(self.history),
                "current_image": bool(frames and tools[-1] != LOOK),
                "calls_left_including_this_one": self.max_calls - self.calls + 1,
            }
            if error:
                state["rejected"] = error
            if frames and "frame_times_ms" in obs:
                state["image_times_ms"] = obs["frame_times_ms"]
            event = {
                "call": self.calls,
                "step": obs["step"],
                "request": state,
                "tools": tools,
                "image_sha256": [key for key, _ in frames],
            }
            before = time.monotonic()
            try:
                reply = _request(
                    self.client,
                    on_wait,
                    system=SYSTEM,
                    prompt=_json(state),
                    images=[png for _, png in frames],
                    tools=tools,
                    timeout=self.timeout,
                )
            except ToolResponseError as exc:
                self._record(**event, status="rejected", message=str(exc), executed=0)
                error = {"message": str(exc)}
                failures += 1
                if failures >= 3:
                    self.end_reason = "rejected_calls"
                    return "stop"
                continue
            except ValueError as exc:
                self._record(**event, status="provider_error")
                raise PolicyError(str(exc)) from None
            event["latency_s"] = round(time.monotonic() - before, 4)
            name, args = reply["name"], reply["arguments"]
            event.update(
                tool=name, arguments=args, usage=reply.get("usage", {}), model=reply["model"]
            )
            if self.progress:
                print(
                    f"  {self.case_id}  call {self.calls}  {name!a} {_json(args)!a}  "
                    f"{event['latency_s']:.2f}s",
                    file=sys.stderr,
                )
            if name == "look" and args == {} and LOOK in tools:
                tools = tools[:-1]
                frames.extend(self._views(obs))
                self._record(**event, status="camera", executed=0)
                error = None
                continue
            try:
                actions = commands(obs, name, args)
            except ValueError as exc:
                error = {"tool": name, "message": str(exc)}
                self._record(**event, status="rejected", message=str(exc), executed=0)
                failures += 1
                if failures >= 3:
                    self.end_reason = "rejected_calls"
                    return "stop"
                continue
            if actions == ["stop"]:
                self._record(**event, status="stop", executed=0)
                self.end_reason = "model_stop"
                return "stop"
            if obs["task"] == BALANCE and "needle_deg" not in obs:
                self.frames = frames
            return Motion(actions, partial(self.feedback, event), self.servo_monitor)
        self.end_reason = "call_limit"
        return "stop"

    def feedback(self, event, after, duration, executed):
        from .robot_tools import describe

        result = describe(after, tray_estimate=self.tray_estimate)
        if self.servo_monitor and "servo_warning" in after:
            result["servo_warning"] = after["servo_warning"]
        self._record(
            **event,
            status="motion",
            executed=executed,
            after=result,
            sim_seconds=round(duration, 5),
        )
        # The unprivileged next request includes observed outcomes, never the evaluator's score.
        summary = {k: v for k, v in result.items() if k not in ("robot", "rules", "remaining")}
        self.history.append(
            {
                "tool": event["tool"],
                "arguments": event["arguments"],
                "executed": executed,
                "result": summary,
            }
        )

    def finish(self, row):
        self._record(
            status="end",
            calls=self.calls,
            reason=self.end_reason or row["reason"],
            steps=row["steps"],
            outcome=row["reason"],
        )
        if self.progress and self.end_reason in ("call_limit", "rejected_calls"):
            print(f"  Agent stopped ({self.end_reason})", file=sys.stderr)


def transcript(folder, case_id=None):
    """Read decisions without loading a provider, its credentials or a simulator."""
    config = json.loads((folder / "agent.json").read_text(encoding="utf-8"))
    print(f"{config['model']}   /   {config['interface']}   /   images {config['images']}")
    calls = tokens = 0
    found = False
    with (folder / "decisions.jsonl").open(encoding="utf-8") as log:
        for line in log:
            row = json.loads(line)
            if case_id and row["episode"] != case_id:
                continue
            found = True
            if row["status"] == "end":
                print(f"{row['episode']}   {row['reason']}   {row['steps']} actions")
                continue
            calls += 1
            tokens += sum(
                row.get("usage", {}).get(k) or 0 for k in ("input_tokens", "output_tokens")
            )
            print(
                f"{row['episode']}  #{row['call']}  step {row['step']}  "
                f"{row.get('tool', '-')!a} {_json(row.get('arguments', {}))!a}  "
                f"{row['status']}  {row.get('latency_s', 0):.2f}s"
            )
            if row.get("after"):
                state = {
                    k: v
                    for k, v in row["after"].items()
                    if k
                    in ("state", "moved", "marble", "marbles", "occupied", "needle_deg", "grasped")
                }
                print(f"  +{row['sim_seconds']:.3f}s   {_json(state)}")
    if not found:
        raise ValueError("No matching agent decisions")
    print(f"{calls} calls   {tokens} reported input + output tokens")
