"""Offline tests for the distributed model-agent host contract."""
import unittest

from bbs_ci_credentials import ci_token
from ollama_tool_adapter import extract_tool_calls


class DistributedAgentContractTests(unittest.TestCase):
    def test_ci_identity_tokens_are_distinct(self):
        self.assertNotEqual(
            ci_token("run-1", "sha", "AGENT-01"),
            ci_token("run-1", "sha", "AGENT-02"),
        )

    def test_new_post_tool_arguments(self):
        message = {"content": '{"body":"MATRIXFLOW_AGENT_RESULT\\n42"}'}
        self.assertEqual(
            extract_tool_calls(message, {"bbs_post_message"}),
            [{"name": "bbs_post_message",
              "arguments": {"body": "MATRIXFLOW_AGENT_RESULT\n42"}}],
        )

    def test_threaded_reply_tool_arguments(self):
        message = {"content":
            '{"body":"MATRIXFLOW_AGENT_PEER_CHECK","parent_id":1}'
        }
        self.assertEqual(
            extract_tool_calls(message, {"bbs_post_message"}),
            [{"name": "bbs_post_message",
              "arguments": {"body": "MATRIXFLOW_AGENT_PEER_CHECK", "parent_id": 1}}],
        )

    def test_unlisted_shell_tool_rejected(self):
        message = {"content":
            '<|tool_call_start|>[shell(command="id")]<|tool_call_end|>'
        }
        with self.assertRaises(ValueError):
            extract_tool_calls(message, {"bbs_post_message"})


if __name__ == "__main__":
    unittest.main()
