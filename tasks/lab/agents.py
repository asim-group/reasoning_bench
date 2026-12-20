"""Isolated policy, designer and reviewer calls. Model replies are data only."""

import base64
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from reasoning_bench.providers import resolve

ASTRA = "codex/gpt-6.3-astra"


def record(**fields):
    return {
        "type": "object",
        "properties": fields,
        "additionalProperties": False,
        "required": list(fields),
    }


def choice(options):
    return {"type": "string", "enum": list(options)}


def ask(model, system, prompt, schema, images=(), *, timeout=175, base_url=None):
    """Use a fresh read-only Codex invocation or the benchmark's tool-only API client."""
    if not model.startswith("codex/"):
        client = resolve(model, base_url=base_url)
        result = client.decide(
            system=system,
            prompt=prompt,
            timeout=timeout,
            images=[base64.b64encode(i).decode() for i in images],
            tools=[{"name": "submit", "description": "Submit the decision", "parameters": schema}],
        )
        return result["arguments"], result["model"]
    requested = model.split("/", 1)[1]
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", requested):
        raise ValueError("Invalid Codex model identifier")
    with TemporaryDirectory(prefix="lab-policy-") as tmp:
        folder = Path(tmp)
        spec = folder / "reply.json"
        spec.write_text(json.dumps(schema))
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
            requested,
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
            cmd += ["--disable", feature]
        cmd += ["--output-schema", str(spec)]
        for idx, image in enumerate(images):
            path = folder / f"camera-{idx}.png"
            path.write_bytes(image)
            cmd += ["--image", str(path)]
        try:
            proc = subprocess.run(
                [*cmd, "-"],
                input=system + "\n" + prompt,
                text=True,
                capture_output=True,
                cwd=folder,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("Model request timed out") from None
        actual = re.search(r"^model:\s+(\S+)", proc.stderr, re.MULTILINE)
        if proc.returncode or not actual or actual[1] != requested:
            cause = next(
                (
                    x
                    for x in [
                        "usage limit",
                        "rate limit",
                        "not logged in",
                        "invalid schema",
                        "unsupported",
                        "not supported",
                        "model not found",
                        "unauthorized",
                        "connection",
                    ]
                    if x in proc.stderr.lower()
                ),
                "unconfirmed model or CLI error",
            )
            raise RuntimeError(f"Codex request failed ({cause})")
        if re.search(r"^(?:exec$|tool |web search|apply patch)", proc.stderr, re.MULTILINE):
            raise RuntimeError("Disallowed tools in benchmark call")
        return json.loads(proc.stdout), actual[1]
