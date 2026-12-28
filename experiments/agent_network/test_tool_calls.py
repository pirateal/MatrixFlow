import unittest

from tool_calls import ToolCallError, ToolRegistry, parse_openai_tool_calls


REGISTRY = ToolRegistry({
    "system.inspect": {
        "required": ["scope"],
        "properties": {"scope": {"type": "string"}},
        "additionalProperties": False,
    }
})


def response(name="system.inspect", arguments='{"scope":"cpu"}', call_id="call-1"):
    return {"choices": [{"message": {"tool_calls": [{
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }]}}]}


class ToolCallTests(unittest.TestCase):
    def test_parses_valid_call(self):
        calls = parse_openai_tool_calls(response(), REGISTRY)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "system.inspect")
        self.assertEqual(calls[0].arguments, {"scope": "cpu"})

    def test_rejects_unknown_tool(self):
        with self.assertRaises(ToolCallError):
            parse_openai_tool_calls(response(name="shell.run"), REGISTRY)

    def test_rejects_invalid_json(self):
        with self.assertRaises(ToolCallError):
            parse_openai_tool_calls(response(arguments="{bad"), REGISTRY)

    def test_rejects_extra_argument(self):
        with self.assertRaises(ToolCallError):
            parse_openai_tool_calls(response(arguments='{"scope":"cpu","command":"id"}'), REGISTRY)

    def test_rejects_wrong_argument_type(self):
        with self.assertRaises(ToolCallError):
            parse_openai_tool_calls(response(arguments='{"scope":42}'), REGISTRY)

    def test_rejects_duplicate_ids(self):
        item = response()["choices"][0]["message"]["tool_calls"][0]
        payload = {"choices": [{"message": {"tool_calls": [item, dict(item)]}}]}
        with self.assertRaises(ToolCallError):
            parse_openai_tool_calls(payload, REGISTRY)

    def test_no_tool_calls_is_valid_empty_result(self):
        payload = {"choices": [{"message": {"content": "No tool needed."}}]}
        self.assertEqual(parse_openai_tool_calls(payload, REGISTRY), [])


if __name__ == "__main__":
    unittest.main()
