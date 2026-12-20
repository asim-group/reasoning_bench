"""One simulation decision via a provider's native function-calling API.

The caller supplies only public observations and validates the tool arguments
against the current robot state. Each request is independent and has no access to
provider-side tools, a previous session or a simulator.
"""

import base64
import http.client
import json
import math
import os
import re
from urllib.parse import urlsplit

# Custom, OpenAI-compatible servers receive only their own explicitly named key.
_CHAT = {
    "openrouter": "https://openrouter.ai/api/v1",
    "xai": "https://api.x.ai/v1",
    "mistral": "https://api.mistral.ai/v1",
    "groq": "https://api.groq.com/openai/v1",
    "deepseek": "https://api.deepseek.com",
    "together": "https://api.together.ai/v1",
}
KEYS = {
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    **{name: (name.upper() + "_API_KEY",) for name in (*_CHAT, "compatible")},
}
KEYS["gemini"] = KEYS["google"]
_MAX_BYTES = 4 * 1024 * 1024


class ToolResponseError(ValueError):
    """The model did not return one complete, recognizable tool invocation."""


def _compatible_url(base_url):
    error = "Use --base-url with an HTTPS API root, or HTTP on localhost, without credentials"
    if not isinstance(base_url, str) or not re.fullmatch(r"[!-~]+", base_url):
        raise ValueError(error)
    try:
        url = urlsplit(base_url)
        host = url.hostname
        port = url.port
    except ValueError:
        raise ValueError(error) from None
    local = host in ("localhost", "127.0.0.1", "::1")
    if (
        not host
        or url.username is not None
        or any(c in base_url for c in "?#\\")
        or url.netloc.endswith(":")
        or port == 0
        or not (url.scheme == "https" or (url.scheme == "http" and local))
    ):
        raise ValueError(error)
    return base_url.rstrip("/") + "/chat/completions"


def _key(provider):
    for name in KEYS[provider]:
        value = os.getenv(name, "").strip()
        if value:
            if not re.fullmatch(r"[!-~]+", value):
                raise ValueError(f"Invalid API key in {name}")
            return value
    raise ValueError(f"Set {' or '.join(KEYS[provider])} for {provider}")


def _route(model, base_url):
    if not isinstance(model, str) or not model:
        raise ValueError("Expected provider/model")
    provider, _, name = model.partition("/")
    if provider not in KEYS or not all(
        re.fullmatch(r"[a-zA-Z0-9_~][a-zA-Z0-9_~.+:-]*", part) for part in name.split("/")
    ):
        raise ValueError("Expected provider/model with a supported provider and a plain model ID")
    if provider == "gemini":
        provider = "google"
    if base_url is not None and provider != "compatible":
        raise ValueError("--base-url is only available with compatible/<model>")
    if provider == "compatible":
        url = _compatible_url(base_url)
    elif provider == "openai":
        url = "https://api.openai.com/v1/responses"
    elif provider == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
    elif provider == "google":
        name = name.removeprefix("models/")
        if "/" in name or ":" in name:
            raise ValueError("Use google/<model> with a Gemini model ID")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{name}:generateContent"
    else:
        url = _CHAT[provider] + "/chat/completions"
    return provider, name, url


def _body(provider, model, system, prompt, images, tools):
    if provider == "anthropic":
        parts = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}}
            for img in images
        ]
        return {
            "model": model,
            "system": system,
            "messages": [{"role": "user", "content": [*parts, {"type": "text", "text": prompt}]}],
            "max_tokens": 8192,
            "tools": [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "input_schema": t["parameters"],
                }
                for t in tools
            ],
            # Some Claude models reject forced tools. The decoder still requires exactly one.
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
        }
    if provider == "google":
        parts = [{"inlineData": {"mimeType": "image/png", "data": img}} for img in images]
        declarations = [
            {
                "name": t["name"],
                "description": t["description"],
                "parametersJsonSchema": t["parameters"],
            }
            for t in tools
        ]
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [*parts, {"text": prompt}]}],
            "tools": [{"functionDeclarations": declarations}],
            "toolConfig": {"functionCallingConfig": {"mode": "ANY"}},
        }
    urls = ["data:image/png;base64," + img for img in images]
    if provider == "openai":
        parts = [{"type": "input_image", "image_url": url} for url in urls]
        return {
            "model": model,
            "store": False,
            "instructions": system,
            "input": [
                {"role": "user", "content": [*parts, {"type": "input_text", "text": prompt}]}
            ],
            "tools": [{"type": "function", **t, "strict": False} for t in tools],
            "tool_choice": "required",
            "parallel_tool_calls": False,
        }
    parts = [{"type": "image_url", "image_url": {"url": url}} for url in urls]
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [*parts, {"type": "text", "text": prompt}] if parts else prompt,
            },
        ],
        "tools": [{"type": "function", "function": t} for t in tools],
        "tool_choice": "auto",
    }


def _post(provider, url, body, timeout):
    key = _key(provider)
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if provider == "google":
        headers["x-goog-api-key"] = key
    elif provider == "anthropic":
        headers.update({"x-api-key": key, "anthropic-version": "2026-10-21"})
    else:
        headers["Authorization"] = "Bearer " + key
    dst = urlsplit(url)
    # A direct connection cannot follow redirects or pick up .netrc credentials.
    connect = http.client.HTTPSConnection if dst.scheme == "https" else http.client.HTTPConnection
    try:
        payload = json.dumps(body, allow_nan=False).encode()
        conn = connect(dst.hostname, dst.port, timeout=timeout)
        try:
            conn.request("POST", dst.path, body=payload, headers=headers)
            response = conn.getresponse()
            status = response.status
            data = response.read(_MAX_BYTES + 1) if status == 200 else b""
        finally:
            conn.close()
    except TimeoutError:
        raise ValueError(f"{provider} request timed out") from None
    except (OSError, http.client.HTTPException, TypeError, ValueError, OverflowError):
        raise ValueError(f"{provider} request failed. Check the endpoint and network") from None
    if status != 200:
        raise ValueError(f"{provider} returned HTTP {status}. Check the model, key and quota")
    if len(data) > _MAX_BYTES:
        raise ValueError(f"{provider} response exceeded 4 MiB")
    try:
        reply = json.loads(data, object_pairs_hook=_unique)
        echoed_key = len(key) >= 8 and key in json.dumps(reply, ensure_ascii=False)
    except (ValueError, RecursionError):
        raise ValueError(f"{provider} returned invalid JSON") from None
    if not isinstance(reply, dict) or reply.get("error"):
        raise ValueError(f"{provider} returned an API error. Check model and tool support")
    # A misconfigured service can echo authentication headers in a response.
    # Do not let these reach a trace, even if the response looks like a tool call.
    if echoed_key:
        raise ValueError(f"{provider} returned credentials in its response")
    return reply


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON field")
    return result


def _decode(provider, model, reply, tools):
    """Accept a single call, omit private reasoning and normalize public token counts."""
    usage = reply.get("usage") or {}
    fields = ("input_tokens", "output_tokens")
    text = []
    actual = reply.get("model")
    if provider == "openai":
        if reply.get("status", "completed") != "completed":
            raise ValueError("Incomplete response")
        items = reply["output"]
        (call,) = [item for item in items if item["type"] == "function_call"]
        name, args = call["name"], call["arguments"]
        text = [
            part["text"]
            for item in items
            if item["type"] == "message"
            for part in item["content"]
            if part["type"] == "output_text"
        ]
    elif provider == "anthropic":
        if reply.get("stop_reason", "tool_use") != "tool_use":
            raise ValueError("Incomplete response")
        items = reply["content"]
        (call,) = [item for item in items if item["type"] == "tool_use"]
        name, args = call["name"], call["input"]
        text = [part["text"] for part in items if part["type"] == "text"]
    elif provider == "google":
        (candidate,) = reply["candidates"]
        if candidate.get("finishReason", "STOP") != "STOP":
            raise ValueError("Incomplete response")
        parts = candidate["content"]["parts"]
        (call,) = [part["functionCall"] for part in parts if "functionCall" in part]
        name, args = call["name"], call.get("args", {})
        text = [part["text"] for part in parts if not part.get("thought") and "text" in part]
        actual = reply.get("modelVersion")
        usage = reply.get("usageMetadata") or {}
        fields = ("promptTokenCount", "candidatesTokenCount")
    else:
        (choice,) = reply["choices"]
        if choice.get("finish_reason") not in (None, "tool_calls", "stop"):
            raise ValueError("Incomplete response")
        message = choice["message"]
        (call,) = message["tool_calls"]
        name, args = call["function"]["name"], call["function"]["arguments"]
        if isinstance(message.get("content"), str):
            text = [message["content"]]
        fields = ("prompt_tokens", "completion_tokens")
    if isinstance(args, str):
        args = json.loads(args, object_pairs_hook=_unique)
    if name not in {t["name"] for t in tools} or not isinstance(args, dict):
        raise ValueError("Invalid tool or arguments")
    json.dumps(args, allow_nan=False)
    counts = {
        label: usage[key]
        for label, key in zip(("input_tokens", "output_tokens"), fields)
        if type(usage.get(key)) is int and usage[key] >= 0
    }
    thoughts = usage.get("thoughtsTokenCount")
    if provider == "google" and type(thoughts) is int and thoughts > 0:
        counts["output_tokens"] = counts.get("output_tokens", 0) + thoughts
    result = {"name": name, "arguments": args, "usage": counts, "model": actual or model}
    if not isinstance(result["model"], str):
        raise TypeError("Invalid model")
    if any(text):
        result["text"] = "\n".join(text)
    return result


class Client:
    """A fixed API route. The key stays in the environment between calls."""

    def __init__(self, model: str, *, base_url=None):
        self.provider, self.model, self._url = _route(model, base_url)
        key = _key(self.provider)
        if len(key) >= 8 and key in self.model:
            raise ValueError("Do not put the API key in the model ID")

    def decide(
        self, *, system: str, prompt: str, images: list[str], tools: list[dict], timeout: float
    ) -> dict:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Use a positive finite request timeout")
        if not tools:
            raise ValueError("At least one robot tool is required")
        body = _body(self.provider, self.model, system, prompt, images, tools)
        data = _post(self.provider, self._url, body, timeout)
        try:
            return _decode(self.provider, self.model, data, tools)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError):
            raise ToolResponseError(
                f"{self.provider} must return exactly one available tool call with JSON arguments"
            ) from None


class CodexClient:
    """Translate the same per-turn robot schemas to one isolated CLI decision."""

    def __init__(self, model, base_url):
        if base_url is not None or not re.fullmatch(r"codex/[a-zA-Z0-9][a-zA-Z0-9._-]*", model):
            raise ValueError("Use codex/MODEL with the signed-in CLI and no --base-url")
        self.model = model

    def decide(self, *, system, prompt, images, tools, timeout):
        from lab.agents import ask, choice, record

        if not math.isfinite(timeout) or timeout <= 0 or not tools:
            raise ValueError("Provide robot tools and a positive finite timeout")
        alternatives = [
            record(name=choice([tool["name"]]), arguments=tool["parameters"]) for tool in tools
        ]
        descriptions = {tool["name"]: tool["description"] for tool in tools}
        system += (
            " Return the selected robot operation in the JSON call field. "
            "Use no external tools, files, shell or web. Available operations follow. "
            + json.dumps(descriptions)
        )
        try:
            answer, actual = ask(
                self.model,
                system,
                prompt,
                record(call={"anyOf": alternatives}),
                [base64.b64decode(image, validate=True) for image in images],
                timeout=timeout,
            )
        except OSError:
            raise ValueError("Unable to run the signed-in Codex CLI") from None
        except RuntimeError as exc:
            raise ValueError(str(exc)) from None
        except json.JSONDecodeError:
            raise ToolResponseError("Expected a JSON robot command from Codex") from None
        call = answer.get("call") if isinstance(answer, dict) else None
        if (
            not isinstance(call, dict)
            or set(answer) != {"call"}
            or set(call) != {"name", "arguments"}
            or not isinstance(call["name"], str)
            or call["name"] not in descriptions
            or not isinstance(call["arguments"], dict)
        ):
            raise ToolResponseError("Expected one available robot command from Codex")
        return {**call, "model": actual, "usage": {}}


def resolve(model: str, *, base_url=None) -> Client | CodexClient:
    """Resolve the route and check credentials before the simulation starts."""
    if isinstance(model, str) and model.startswith("codex/"):
        return CodexClient(model, base_url)
    return Client(model, base_url=base_url)
