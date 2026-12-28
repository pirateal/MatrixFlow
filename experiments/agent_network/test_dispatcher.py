import unittest

from dispatcher import ToolDispatcher
from system_inspect import SystemInspectExecutor
from tool_calls import ToolCall, ToolRegistry
from worker import Worker


REGISTRY = ToolRegistry({
    "system.inspect": {
        "required": ["scope"],
        "properties": {"scope": {"type": "string"}},
        "additionalProperties": False,
    }
})


class DispatcherTests(unittest.TestCase):
    def setUp(self):
        self.worker = Worker("worker-01", SystemInspectExecutor())
        self.dispatcher = ToolDispatcher(self.worker, REGISTRY)

    def test_validated_inspection_call_reaches_worker(self):
        result = self.dispatcher.dispatch(
            ToolCall("call-1", "system.inspect", {"scope": "cpu"})
        )
        self.assertEqual(result.status, "success")
        self.assertEqual(result.output["scope"], "cpu")

    def test_ungranted_tool_is_blocked(self):
        dispatcher = ToolDispatcher(self.worker, REGISTRY, granted_capabilities=())
        with self.assertRaises(PermissionError):
            dispatcher.dispatch(ToolCall("call-2", "system.inspect", {"scope": "cpu"}))

    def test_unknown_tool_is_rejected(self):
        with self.assertRaises(ValueError):
            self.dispatcher.dispatch(ToolCall("call-3", "shell.run", {"command": "id"}))


if __name__ == "__main__":
    unittest.main()
