"""Offline native API wire checks. Never open a socket or read real credentials."""

import json
import os
import unittest
from unittest.mock import patch

from reasoning_bench.providers import KEYS, ToolResponseError, resolve

KEY = "test-only-private-key"
SCHEMA = {
    "type": "object",
    "properties": {"cube": {"type": "integer", "enum": [0, 1, 2]}},
    "required": ["cube"],
    "additionalProperties": False,
}
TOOL = {"name": "probe", "description": "Test a weight", "parameters": SCHEMA}
ARGS = {"cube": 1}
FUNCTION = {"name": "probe", "arguments": json.dumps(ARGS)}
CHAT_CALL = {"type": "function", "function": FUNCTION}
CHAT_REPLY = {
    "choices": [{"message": {"tool_calls": [CHAT_CALL]}, "finish_reason": "tool_calls"}],
    "usage": {"prompt_tokens": 15, "completion_tokens": 7},
}


def ask(client, *, images=("AA==", "BB=="), timeout=42):
    return client.decide(
        system="One tool", prompt="Goal", images=list(images), tools=[TOOL], timeout=timeout
    )


class ProviderTests(unittest.TestCase):
    def setUp(self):
        env = {keys[0]: KEY for keys in KEYS.values()}
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.https = self.enterContext(patch("http.client.HTTPSConnection"))
        self.http = self.enterContext(patch("http.client.HTTPConnection"))
        self.response = self.https.return_value.getresponse.return_value
        self.response.status = 200
        self.http.return_value.getresponse.return_value = self.response

    def send(self, model, reply, *, images=("AA==", "BB=="), url=None, connection=None):
        self.response.read.return_value = json.dumps(reply).encode()
        result = ask(resolve(model, base_url=url), images=images)
        self.assertEqual(result["name"], "probe")
        self.assertEqual(result["arguments"], ARGS)
        self.assertEqual(result["usage"], {"input_tokens": 15, "output_tokens": 7})
        self.assertNotIn("hidden", json.dumps(result))
        call = (connection or self.https).return_value.request.call_args
        self.assertEqual(call.args[0], "POST")
        self.assertNotIn(KEY, call.args[1])
        self.assertNotIn(KEY.encode(), call.kwargs["body"])
        return result, call.args[1], call.kwargs["headers"], json.loads(call.kwargs["body"])

    def test_openai_responses(self):
        reply = {
            "output": [
                {"type": "reasoning", "summary": "hidden"},
                {"type": "function_call", **FUNCTION},
            ],
            "model": "reported-snapshot",
            "usage": {"input_tokens": 15, "output_tokens": 7},
        }
        result, path, headers, body = self.send("openai/sample", reply)
        self.https.assert_called_once_with("api.openai.com", None, timeout=42)
        self.assertEqual(result["model"], "reported-snapshot")
        self.assertEqual(path, "/v1/responses")
        self.assertEqual(headers["Authorization"], "Bearer " + KEY)
        self.assertFalse(body["store"])
        self.assertFalse(body["parallel_tool_calls"])
        self.assertEqual(body["tools"][0]["parameters"], SCHEMA)
        self.assertEqual(body["instructions"], "One tool")
        images = body["input"][0]["content"][:-1]
        self.assertEqual(
            [i["image_url"] for i in images],
            ["data:image/png;base64,AA==", "data:image/png;base64,BB=="],
        )

    def test_anthropic_messages(self):
        reply = {
            "content": [
                {"type": "thinking", "thinking": "hidden"},
                {"type": "text", "text": "Visible"},
                {"type": "tool_use", "name": "probe", "input": ARGS},
            ],
            "usage": {"input_tokens": 15, "output_tokens": 7},
        }
        result, path, headers, body = self.send("anthropic/sample", reply)
        self.assertEqual(path, "/v1/messages")
        self.assertEqual(headers["x-api-key"], KEY)
        self.assertNotIn("Authorization", headers)
        self.assertIn("anthropic-version", headers)
        self.assertEqual(result["text"], "Visible")
        self.assertEqual(body["messages"][0]["content"][0]["source"]["data"], "AA==")
        self.assertEqual(body["tools"][0]["input_schema"], SCHEMA)
        self.assertTrue(body["tool_choice"]["disable_parallel_tool_use"])

    def test_gemini_native_schema_and_environment_alias(self):
        parts = [
            {"text": "hidden", "thought": True},
            {"functionCall": {"name": "probe", "args": ARGS}, "thoughtSignature": "hidden"},
        ]
        reply = {
            "candidates": [{"content": {"parts": parts}}],
            "usageMetadata": {
                "promptTokenCount": 15,
                "candidatesTokenCount": 5,
                "thoughtsTokenCount": 2,
            },
            "modelVersion": "sample-version",
        }
        del os.environ["GEMINI_API_KEY"]
        os.environ["GOOGLE_API_KEY"] = KEY
        for model in ("google/sample", "gemini/models/sample"):
            result, path, headers, body = self.send(model, reply)
            self.assertEqual(path, "/v1beta/models/sample:generateContent")
            self.assertEqual(headers["x-goog-api-key"], KEY)
            self.assertEqual(result["model"], "sample-version")
            self.assertEqual(body["contents"][0]["parts"][1]["inlineData"]["data"], "BB==")
            self.assertEqual(
                body["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"], SCHEMA
            )
            self.assertEqual(body["toolConfig"]["functionCallingConfig"]["mode"], "ANY")

    def test_compatible_hosts_and_model_names(self):
        for provider in ("xai", "groq", "deepseek", "mistral", "together", "openrouter"):
            with self.subTest(provider=provider):
                result, path, headers, body = self.send(provider + "/vendor/model:free", CHAT_REPLY)
                self.assertTrue(path.endswith("/chat/completions"))
                self.assertEqual(result["model"], "vendor/model:free")
                self.assertEqual(body["model"], "vendor/model:free")
                self.assertEqual(body["tools"][0]["function"], TOOL)
                self.assertEqual(headers["Authorization"], "Bearer " + KEY)
                image = body["messages"][1]["content"][0]["image_url"]
                self.assertEqual(image, {"url": "data:image/png;base64,AA=="})

    def test_local_text_model_uses_only_its_own_key(self):
        os.environ["COMPATIBLE_API_KEY"] = "local-key"
        _, path, headers, body = self.send(
            "compatible/demo",
            CHAT_REPLY,
            images=[],
            url="http://127.0.0.1:8080/v1/",
            connection=self.http,
        )
        self.http.assert_called_once_with("127.0.0.1", 8080, timeout=42)
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(body["messages"][1]["content"], "Goal")
        self.assertEqual(headers["Authorization"], "Bearer local-key")
        del os.environ["COMPATIBLE_API_KEY"]
        with self.assertRaisesRegex(ValueError, "COMPATIBLE_API_KEY"):
            resolve("compatible/demo", base_url="https://models.example/v1")
        self.https.assert_not_called()

    def test_reject_unsafe_configuration_before_network_access(self):
        for model in (
            "bad",
            "notreal/m",
            "openai/",
            "openai/bad model",
            "openai/https://a/b",
            "openai/a?key=x",
            "openai/" + KEY,
            "google/../bad",
            "compatible/a@b",
            "openai/a\nb",
        ):
            with self.subTest(model=model), self.assertRaises(ValueError):
                resolve(model)
        with self.assertRaises(ValueError):
            resolve("openai/test", base_url="https://models.example/v1")
        for url in (
            None,
            "file:///etc",
            "http://example.org",
            "https://a:bad",
            "https://user@a",
            "https://a#b",
            "http://localhost.example",
            "https://a?key=x",
            "https://a\nb",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                resolve("compatible/test", base_url=url)
        os.environ["OPENAI_API_KEY"] = "api\nkey"
        with self.assertRaises(ValueError):
            resolve("openai/test")
        for timeout in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                ask(resolve("openrouter/demo"), timeout=timeout)
        self.https.assert_not_called()
        self.http.assert_not_called()

    def test_reject_invalid_tools_and_incomplete_decisions(self):
        client = resolve("openrouter/demo")
        for calls in (
            [],
            [CHAT_CALL] * 2,
            [{"function": dict(FUNCTION, name="other")}],
            *[
                [{"function": dict(FUNCTION, arguments=a)}]
                for a in (
                    "not-json",
                    "null",
                    "[]",
                    '{"cube":1,"cube":2}',
                    '{"cube":NaN}',
                    '{"cube":1e999}',
                )
            ],
        ):
            self.response.read.return_value = json.dumps(
                {"choices": [{"message": {"tool_calls": calls}}]}
            ).encode()
            with self.subTest(calls=calls), self.assertRaises(ToolResponseError):
                ask(client)
        self.response.read.return_value = json.dumps(
            {"status": "incomplete", "output": [{"type": "function_call", **FUNCTION}]}
        ).encode()
        with self.assertRaises(ToolResponseError):
            ask(resolve("openai/demo"))

    def test_secrets_and_response_errors_are_never_reported_verbatim(self):
        client = resolve("openai/demo")
        self.assertNotIn(KEY, repr(client))
        for status in (301, 307, 401, 429, 500):
            self.response.status = status
            self.response.reason = KEY
            self.response.read.return_value = KEY.encode()
            with self.assertRaisesRegex(ValueError, f"HTTP {status}") as cm:
                ask(client)
            self.assertNotIn(KEY, str(cm.exception))
        self.assertEqual(self.https.call_count, 5)
        self.response.read.assert_not_called()
        self.response.status = 200
        for payload in (
            KEY.encode(),
            json.dumps({"error": KEY}).encode(),
            json.dumps({"model": KEY, "output": [{"type": "function_call", **FUNCTION}]}).encode(),
        ):
            self.response.read.return_value = payload
            with self.assertRaises(ValueError) as cm:
                ask(client)
            self.assertNotIn(KEY, str(cm.exception))
        for exc in (OSError(KEY), TimeoutError(KEY)):
            self.response.read.side_effect = exc
            with self.assertRaises(ValueError) as cm:
                ask(client)
            self.assertNotIn(KEY, str(cm.exception))
        self.https.return_value.close.assert_called()
