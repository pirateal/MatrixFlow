#!/usr/bin/env python3
"""Regression tests for OpenAI-compatible request normalization."""
import json
import unittest
import importlib.util, sys
spec=importlib.util.spec_from_file_location("matrixflow_gateway","runner-chat/server.py")
gateway=importlib.util.module_from_spec(spec); sys.modules[spec.name]=gateway; spec.loader.exec_module(gateway)
normalize_openai_messages=gateway.normalize_openai_messages
split_reasoning=gateway.split_reasoning


class OpenAIProxyTests(unittest.TestCase):
    def test_stringified_tool_arguments_and_null_content(self):
        messages = [{"role":"assistant","content":None,"tool_calls":[
            {"id":"call_1","type":"function","function":{"name":"read_file","arguments":'{"path":"src/app.ts"}'}}
        ]},{"role":"tool","tool_call_id":"call_1","content":"file contents"}]
        normalized = normalize_openai_messages(messages)
        self.assertEqual(normalized[0]["content"], "")
        self.assertEqual(normalized[0]["tool_calls"][0]["function"]["arguments"], {"path":"src/app.ts"})
        self.assertEqual(normalized[1]["role"], "tool")
        self.assertNotIn("name", normalized[1])

    def test_empty_arguments(self):
        msg=normalize_openai_messages([{"role":"assistant","tool_calls":[{"function":{"arguments":"  "}}]}])
        self.assertEqual(msg[0]["tool_calls"][0]["function"]["arguments"], {})

    def test_invalid_json_rejected(self):
        with self.assertRaisesRegex(ValueError,"Invalid JSON"):
            normalize_openai_messages([{"role":"assistant","tool_calls":[{"function":{"arguments":"{bad"}}]}])

    def test_non_object_arguments_rejected(self):
        with self.assertRaisesRegex(ValueError,"JSON object"):
            normalize_openai_messages([{"role":"assistant","tool_calls":[{"function":{"arguments":"[]"}}]}])

    def test_think_extraction(self):
        visible, reasoning=split_reasoning("<think>internal plan</think>Answer")
        self.assertEqual(visible,"Answer")
        self.assertEqual(reasoning,"internal plan")


if __name__ == "__main__":
    unittest.main()
