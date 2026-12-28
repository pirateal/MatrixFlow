import json
import unittest
from unittest.mock import patch

from llm_client import ModelClientError, OpenAICompatibleClient
from tool_calls import ToolRegistry


class FakeResponse:
    def __init__(self, payload):
        self.raw = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, size=-1):
        return self.raw[:size]


class LlmClientTests(unittest.TestCase):
    def setUp(self):
        self.client = OpenAICompatibleClient(timeout_seconds=2)
        self.messages = [{"role": "user", "content": "Inspect CPU"}]

    @patch("llm_client.urlopen")
    def test_chat_sends_non_streaming_request(self, mocked):
        mocked.return_value = FakeResponse({
            "choices": [{"message": {"role": "assistant", "content": "Ready"}}]
        })
        result = self.client.chat(self.messages)
        self.assertEqual(result["choices"][0]["message"]["content"], "Ready")
        request = mocked.call_args.args[0]
        body = json.loads(request.data.decode("utf-8"))
        self.assertFalse(body["stream"])
        self.assertEqual(request.full_url, "http://127.0.0.1:8080/v1/chat/completions")

    @patch("llm_client.urlopen")
    def test_chat_parses_and_validates_tool_proposal(self, mocked):
        mocked.return_value = FakeResponse({
            "choices": [{"message": {"tool_calls": [{
                "id": "call-1",
                "type": "function",
                "function": {"name": "system.inspect", "arguments": '{"scope":"cpu"}'},
            }]}}]
        })
        registry = ToolRegistry({
            "system.inspect": {
                "required": ["scope"],
                "properties": {"scope": {"type": "string"}},
                "additionalProperties": False,
            }
        })
        response, calls = self.client.chat_with_validated_tools(
            self.messages, [{"type": "function", "function": {"name": "system.inspect"}}],
            registry,
        )
        self.assertEqual(calls[0].arguments, {"scope": "cpu"})

    @patch("llm_client.urlopen")
    def test_rejects_invalid_json_response(self, mocked):
        class BadResponse(FakeResponse):
            def __init__(self):
                self.raw = b"not-json"
        mocked.return_value = BadResponse()
        with self.assertRaises(ModelClientError):
            self.client.chat(self.messages)

    def test_rejects_unsafe_base_url(self):
        with self.assertRaises(ValueError):
            OpenAICompatibleClient("http://user:pass@localhost:8080")

    def test_rejects_invalid_token_limit(self):
        with self.assertRaises(ValueError):
            self.client.chat(self.messages, max_tokens=0)


if __name__ == "__main__":
    unittest.main()
