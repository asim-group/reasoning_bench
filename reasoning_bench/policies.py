"""Adapters for trusted in-process Python policies and persistent JSON Lines workers."""

from __future__ import annotations

import base64
import importlib
import importlib.util
import inspect
import io
import json
import math
import queue
import shlex
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path


class PolicyError(RuntimeError):
    """A policy could not be loaded or did not complete a request."""


class _PythonPolicy:
    def __init__(self, spec: str):
        source, sep, name = spec.rpartition(":")
        if not sep or not source or not name:
            raise PolicyError("Expected module:name, path.py:name or exec:command")
        self.module_name = None
        self.closed = False
        try:
            if source.endswith(".py"):
                self.module_name = "_reasoning_policy_" + uuid.uuid4().hex
                location = importlib.util.spec_from_file_location(self.module_name, Path(source))
                if location is None or location.loader is None:
                    raise ImportError(f"Cannot import {source}")
                module = importlib.util.module_from_spec(location)
                sys.modules[self.module_name] = module
                location.loader.exec_module(module)
            else:
                module = importlib.import_module(source)
            entry = getattr(module, name)
            instance = entry() if inspect.isclass(entry) else entry
            self._act = getattr(instance, "act", instance)
            self._reset = getattr(instance, "reset", None)
            self._close = getattr(instance, "close", None)
            if not callable(self._act):
                raise TypeError("Expected a callable or an object with act(obs)")
            for hook in (self._reset, self._close):
                if hook is not None and not callable(hook):
                    raise TypeError("reset and close must be callable when defined")
        except Exception as exc:
            if self.module_name is not None:
                sys.modules.pop(self.module_name, None)
            raise PolicyError(f"Cannot load {spec!r}: {exc}") from exc

    def _invoke(self, fn, *args):
        if self.closed:
            raise PolicyError("Policy is closed")
        if fn is not None:
            try:
                return fn(*args)
            except Exception as exc:
                raise PolicyError(f"Python policy failed: {exc}") from exc

    def reset(self):
        self._invoke(self._reset)

    def act(self, obs: dict):
        return self._invoke(self._act, obs)

    def close(self):
        if not self.closed:
            try:
                self._invoke(self._close)
            finally:
                self.closed = True
                if self.module_name is not None:
                    sys.modules.pop(self.module_name, None)


def _wire_obs(obs):
    if "rgb" not in obs:
        return obs
    from PIL import Image

    def encode(frame):
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    wire = dict(obs)
    for name in ("rgb", "rgb_side", "rgb_detail", "rgb_side_earlier"):
        if name in obs:
            wire[name] = encode(obs[name])
    if "rgb_history" in obs:
        wire["rgb_history"] = [encode(frame) for frame in obs["rgb_history"]]
    return wire


class _Worker:
    """One synchronous request at a time. The deadline covers blocked writes too."""

    def __init__(self, command: str, timeout: float):
        if not math.isfinite(timeout) or timeout <= 0:
            raise PolicyError("Worker timeout must be a positive finite number of seconds")
        self.timeout = timeout
        self.requests = queue.Queue()
        self.responses = queue.Queue()
        self.closed = False
        try:
            argv = shlex.split(command)
            if not argv:
                raise ValueError("Missing executable after exec:")
            self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        except (ValueError, OSError) as exc:
            raise PolicyError(f"Cannot start worker: {exc}") from exc
        self.thread = threading.Thread(target=self._exchange, daemon=True)
        self.thread.start()

    def _exchange(self):
        try:
            with self.proc.stdout as reader, self.proc.stdin as writer:
                while (data := self.requests.get()) is not None:
                    writer.write(data)
                    writer.flush()
                    line = reader.readline(65537)
                    if not line:
                        raise PolicyError("Worker exited or closed stdout before replying")
                    if len(line) > 65536 or not line.endswith(b"\n"):
                        raise PolicyError("Expected a newline-terminated reply of at most 64 KiB")
                    self.responses.put((time.monotonic(), line))
        except (OSError, PolicyError) as exc:
            self.responses.put((time.monotonic(), exc))

    def _reply(self, on_wait):
        if on_wait is None:
            return self.responses.get(timeout=self.timeout)[1]
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = max(0, deadline - time.monotonic())
            try:
                received, line = self.responses.get(timeout=min(0.1, remaining))
            except queue.Empty:
                if time.monotonic() >= deadline:
                    raise
                on_wait()
                continue
            # A redraw may span the deadline. Judge the arrival, not the redraw.
            if received > deadline:
                raise queue.Empty
            return line

    def _request(self, op, *, on_wait=None, **fields):
        if self.closed:
            raise PolicyError("Policy is closed")
        data = json.dumps({"op": op, **fields}, allow_nan=False).encode() + b"\n"
        self.requests.put(data)
        try:
            line = self._reply(on_wait)
        except queue.Empty:
            self.proc.kill()
            self.close()
            raise PolicyError(f"Worker {op} timed out after {self.timeout:g} seconds") from None
        if isinstance(line, Exception):
            self.close()
            raise PolicyError(f"Worker {op} failed: {line}") from line
        try:
            reply = json.loads(line.decode("utf-8"))
        except ValueError as exc:
            raise PolicyError(f"Invalid JSON reply to {op}: {exc}") from exc
        if not isinstance(reply, dict):
            raise PolicyError(f"Expected a JSON object in reply to {op}")
        if "error" in reply:
            raise PolicyError(f"Worker {op} failed: {reply['error']}")
        return reply

    def reset(self):
        if self._request("reset").get("ok") is not True:
            raise PolicyError('Expected {"ok": true} in reply to reset')

    def act(self, obs: dict, *, on_wait=None):
        reply = self._request("act", obs=_wire_obs(obs), on_wait=on_wait)
        if "action" not in reply:
            raise PolicyError('Expected an "action" in reply to act')
        return reply["action"]

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.requests.put(None)
        try:
            self.proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.thread.join(timeout=1)


def load_policy(spec: str, *, timeout: float = 60) -> _PythonPolicy | _Worker:
    """Load a policy once. Call reset() for each episode, then close() at the end."""
    if spec.startswith("exec:"):
        return _Worker(spec[5:], timeout)
    return _PythonPolicy(spec)
