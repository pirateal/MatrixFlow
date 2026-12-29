import unittest

from ollama_tool_adapter import extract_tool_calls


class OllamaToolAdapterTests(unittest.TestCase):
    def test_native_ollama_tool_calls(self):
        message = {"tool_calls": [{"function": {
            "name": "calculator", "arguments": {"a": 19, "b": 23}
        }}]}
        self.assertEqual(extract_tool_calls(message), [
            {"name": "calculator", "arguments": {"a": 19, "b": 23}}
        ])

    def test_lfm2_pythonic_special_token_format(self):
        message = {"content":
            "<think>Reasoning that must not be executed.</think>"
            "<|tool_call_start|>[calculator(a=19, b=23)]<|tool_call_end|>"
        }
        self.assertEqual(extract_tool_calls(message), [
            {"name": "calculator", "arguments": {"a": 19, "b": 23}}
        ])

    def test_json_fallback_seen_in_runner_log(self):
        message = {"content":
            '<think>Reasoning before the call.</think>'
            '{"name":"calculator","parameters":{"a":19,"b":23}}'
        }
        self.assertEqual(extract_tool_calls(message), [
            {"name": "calculator", "arguments": {"a": 19, "b": 23}}
        ])

    def test_single_tool_json_arguments_without_repeated_name(self):
        message = {"content": '{"body":"OLLAMA_AGENT_REPORT\\n42"}'}
        self.assertEqual(extract_tool_calls(message, {"bbs_post_message"}), [
            {"name": "bbs_post_message", "arguments": {"body": "OLLAMA_AGENT_REPORT\n42"}}
        ])

    def test_json_array_named_tool_call(self):
        message = {"content": '[{"name":"bbs_post_message","arguments":{"body":"MATRIXFLOW_AGENT_RESULT: 42"}}]'}
        self.assertEqual(extract_tool_calls(message, {"bbs_post_message"}), [
            {"name": "bbs_post_message", "arguments": {"body": "MATRIXFLOW_AGENT_RESULT: 42"}}
        ])

    def test_json_array_with_only_outer_closing_bracket_missing(self):
        message = {"content": '[{"name":"bbs_post_message","arguments":{"body":"MATRIXFLOW_AGENT_RESULT: 42"}}'}
        self.assertEqual(extract_tool_calls(message, {"bbs_post_message"}), [
            {"name": "bbs_post_message", "arguments": {"body": "MATRIXFLOW_AGENT_RESULT: 42"}}
        ])

    def test_json_array_rejects_unlisted_function(self):
        message = {"content": '[{"name":"shell","arguments":{"command":"id"}}]'}
        with self.assertRaisesRegex(ValueError, "TOOL_NOT_ALLOWLISTED"):
            extract_tool_calls(message, {"bbs_post_message"})

    def test_host_bound_reply_tool_accepts_only_body(self):
        message = {"content": '{"body":"MATRIXFLOW_AGENT_PEER_CHECK: 42"}'}
        self.assertEqual(extract_tool_calls(message, {"bbs_reply_to_parent"}), [
            {"name": "bbs_reply_to_parent", "arguments": {
                "body": "MATRIXFLOW_AGENT_PEER_CHECK: 42"
            }}
        ])

    def test_host_bound_reply_tool_rejects_model_supplied_parent_id(self):
        message = {"content": '{"body":"reply","parent_id":1}'}
        with self.assertRaisesRegex(ValueError, "JSON_TOOL_NAME_REQUIRED_OR_AMBIGUOUS"):
            extract_tool_calls(message, {"bbs_reply_to_parent"})

    def test_bbs_post_reply_can_include_optional_parent_id(self):
        message = {"content": '{"body":"MATRIXFLOW_AGENT_PEER_CHECK 42","parent_id":7}'}
        self.assertEqual(extract_tool_calls(message, {"bbs_post_message"}), [
            {"name": "bbs_post_message", "arguments": {
                "body": "MATRIXFLOW_AGENT_PEER_CHECK 42", "parent_id": 7
            }}
        ])

    def test_rejects_invalid_optional_parent_id(self):
        with self.assertRaisesRegex(ValueError, "BBS_PARENT_ID_MUST_BE_POSITIVE_INTEGER"):
            extract_tool_calls({"content": '{"body":"reply","parent_id":-1}'}, {"bbs_post_message"})

    def test_rejects_unmatched_unnamed_json_arguments(self):
        with self.assertRaisesRegex(ValueError, "JSON_TOOL_NAME_REQUIRED_OR_AMBIGUOUS"):
            extract_tool_calls({"content": '{"shell":"id"}'}, {"calculator"})

    def test_rejects_unlisted_function(self):
        with self.assertRaisesRegex(ValueError, "TOOL_NOT_ALLOWLISTED"):
            extract_tool_calls({"content":
                '<|tool_call_start|>[shell(command="id")]<|tool_call_end|>'
            })

    def test_rejects_attribute_calls_and_expressions(self):
        with self.assertRaises(ValueError):
            extract_tool_calls({"content":
                '<|tool_call_start|>[os.system(command="id")]<|tool_call_end|>'
            })
        with self.assertRaises(ValueError):
            extract_tool_calls({"content":
                '<|tool_call_start|>[calculator(a=__import__("os"), b=1)]<|tool_call_end|>'
            })

    def test_rejects_extra_or_missing_arguments(self):
        with self.assertRaisesRegex(ValueError, "TOOL_ARGUMENT_KEYS_INVALID"):
            extract_tool_calls({"content":
                '{"name":"calculator","parameters":{"a":19,"b":23,"shell":"id"}}'
            })
        with self.assertRaisesRegex(ValueError, "TOOL_ARGUMENT_KEYS_INVALID"):
            extract_tool_calls({"content":
                '<|tool_call_start|>[calculator(a=19)]<|tool_call_end|>'
            })

    def test_rejects_non_json_text(self):
        self.assertEqual(extract_tool_calls({"content": "I will call calculator now."}), [])


if __name__ == "__main__":
    unittest.main()
