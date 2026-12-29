import subprocess
import unittest
from unittest import mock

import opencode_safe_tools_mcp as safe


class SafeToolRunnerTests(unittest.TestCase):
    def test_tool_definition_has_only_fixed_suite_enum(self):
        tool = safe.tool_definition()
        self.assertEqual(tool["name"], "run_allowed_matrixflow_tests")
        schema = tool["inputSchema"]
        self.assertEqual(set(schema["properties"]), {"suite"})
        self.assertEqual(set(schema["required"]), {"suite"})
        self.assertIs(schema["additionalProperties"], False)
        self.assertEqual(
            schema["properties"]["suite"]["enum"],
            ["test_task_queue", "test_worker_pool", "test_task_worker"],
        )

    @mock.patch.object(safe.subprocess, "run")
    def test_runs_exact_unittest_argv_without_shell(self, run):
        run.return_value = subprocess.CompletedProcess(
            args=["python", "-m", "unittest"],
            returncode=0,
            stdout="Ran 7 tests in 0.2s\\nOK\\n",
        )
        result = safe.run_suite("test_task_queue")
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["marker"], safe.MARKER_PASS)
        self.assertEqual(result["returncode"], 0)

        args, kwargs = run.call_args
        self.assertEqual(args[0][-4:], ["-m", "unittest", "-v", "test_task_queue"])
        self.assertEqual(kwargs["shell"], False)
        self.assertEqual(kwargs["cwd"], str(safe.BASE_DIR))
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual(kwargs["timeout"], 90)
        self.assertNotIn("MATRIX_AGENT_01_TOKEN", kwargs["env"])
        self.assertNotIn("MATRIX_BBS_TOKEN", kwargs["env"])
        self.assertNotIn("GITHUB_TOKEN", kwargs["env"])
        self.assertNotIn("command", kwargs)

    def test_rejects_any_unlisted_suite(self):
        for suite in ("shell", "../test_task_queue", "test_bbs", "", None):
            with self.subTest(suite=suite), self.assertRaises(ValueError):
                safe.run_suite(suite)

    def test_rejects_unknown_tool_and_extra_arguments(self):
        with self.assertRaisesRegex(ValueError, "MCP_TOOL_NOT_ALLOWLISTED"):
            safe.call_tool("shell", {"command": "id"})
        with self.assertRaisesRegex(ValueError, "TOOL_ARGUMENTS_INVALID"):
            safe.call_tool(safe.TOOL_NAME, {"suite": "test_task_queue", "command": "id"})

    @mock.patch.object(safe.subprocess, "run")
    def test_test_failure_is_reported_as_tool_error(self, run):
        run.return_value = subprocess.CompletedProcess(
            args=["python"], returncode=1, stdout="FAILED (failures=1)\\n"
        )
        result = safe.run_suite("test_worker_pool")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["marker"], safe.MARKER_FAIL)

    @mock.patch.object(
        safe.subprocess,
        "run",
        side_effect=subprocess.TimeoutExpired(["python"], 90, output=b"partial"),
    )
    def test_timeout_is_bounded_and_reported(self, run):
        result = safe.run_suite("test_task_worker")
        self.assertEqual(result["status"], "timed_out")
        self.assertEqual(result["returncode"], 124)
        self.assertIn("partial", result["output"])

    def test_initialize_and_tools_list(self):
        init = safe.handle_message({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
        })
        self.assertEqual(init["result"]["protocolVersion"], "2025-06-18")
        listed = safe.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        self.assertEqual([x["name"] for x in listed["result"]["tools"]], [safe.TOOL_NAME])

    def test_initialized_notification_has_no_response(self):
        self.assertIsNone(safe.handle_message({
            "jsonrpc": "2.0", "method": "notifications/initialized"
        }))

    @mock.patch.object(safe, "run_suite")
    def test_tools_call_dispatches_one_allowlisted_suite(self, run_suite):
        run_suite.return_value = {
            "status": "passed", "marker": safe.MARKER_PASS,
            "suite": "test_task_queue", "returncode": 0,
        }
        response = safe.handle_message({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": safe.TOOL_NAME, "arguments": {"suite": "test_task_queue"}},
        })
        run_suite.assert_called_once_with("test_task_queue")
        self.assertFalse(response["result"]["isError"])
        self.assertEqual(response["result"]["structuredContent"]["marker"], safe.MARKER_PASS)

    def test_tool_failure_is_reported_as_is_error(self):
        response = safe.handle_message({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "shell", "arguments": {"command": "id"}},
        })
        self.assertTrue(response["result"]["isError"])

    def test_unknown_method_returns_json_rpc_error(self):
        response = safe.handle_message({"jsonrpc": "2.0", "id": 6, "method": "tools/execute"})
        self.assertEqual(response["error"]["code"], -32601)


if __name__ == "__main__":
    unittest.main()
