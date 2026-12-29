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


    def test_bbs_post_supports_threaded_parent_id(self):
        message = {
            "content": '{"body":"Peer check", "parent_id": 7}'
        }
        self.assertEqual(
            extract_tool_calls(message, {"bbs_post_message"}),
            [{"name": "bbs_post_message",
              "arguments": {"body": "Peer check", "parent_id": 7}}],
        )

    def test_named_json_tool_supports_parent_id(self):
        message = {
            "content": '{"name":"bbs_post_message","parameters":'
                       '{"body":"Peer check","parent_id":7}}'
        }
        self.assertEqual(
            extract_tool_calls(message, {"bbs_post_message"}),
            [{"name": "bbs_post_message",
              "arguments": {"body": "Peer check", "parent_id": 7}}],
        )


    def test_granite_ollama_tool_call_xml_json_format(self):
        message = {"content":
            '<tool_call>{"name":"calculator","arguments":{"a":19,"b":23}}</tool_call>'
        }
        self.assertEqual(extract_tool_calls(message), [
            {"name": "calculator", "arguments": {"a": 19, "b": 23}}
        ])

    def test_granite_multiple_tool_call_wrappers(self):
        message = {"content":
            '<tool_call>{"name":"calculator","arguments":{"a":19,"b":23}}</tool_call>'
            '<tool_call>{"name":"bbs_read_messages","arguments":{}}</tool_call>'
        }
        self.assertEqual(extract_tool_calls(message), [
            {"name": "calculator", "arguments": {"a": 19, "b": 23}},
            {"name": "bbs_read_messages", "arguments": {}},
        ])

    def test_rejects_non_json_text(self):
        self.assertEqual(extract_tool_calls({"content": "I will call calculator now."}), [])


if __name__ == "__main__":
    unittest.main()
