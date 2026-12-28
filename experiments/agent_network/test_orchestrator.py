import unittest

from orchestrator import AgentOrchestrator
from tool_calls import ToolCall


def assistant(content=None, tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {"choices": [{"message": message}]}


class FakeResult:
    status = "success"
    output = {"logical_cpu_count": 8}
    error = None


class FakeDispatcher:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def dispatch(self, call):
        self.calls.append(call)
        if self.fail:
            raise PermissionError("not granted")
        return FakeResult()


class FakeModel:
    def __init__(self, tool_rounds=None, final=None):
        self.tool_rounds = list(tool_rounds or [])
        self.final = final or assistant("Finished.")
        self.after_tools = assistant("No more tools.")
        self.tool_messages_seen = []
        self.chat_calls = []

    def chat_with_validated_tools(self, messages, tools, registry, **kwargs):
        self.chat_calls.append((messages, kwargs))
        self.tool_messages_seen = [m for m in messages if m.get("role") == "tool"]
        if self.tool_rounds:
            return self.tool_rounds.pop(0)
        return self.after_tools, []

    def chat(self, messages, **kwargs):
        self.tool_messages_seen = [m for m in messages if m.get("role") == "tool"]
        self.chat_calls.append((messages, kwargs))
        return self.final


def call(call_id="call-1", scope="cpu"):
    return ToolCall(call_id, "system.inspect", {"scope": scope})


class OrchestratorTests(unittest.TestCase):
    def test_model_text_response_without_tools(self):
        model = FakeModel()
        result = AgentOrchestrator(model, FakeDispatcher()).run(
            [{"role": "user", "content": "Summarize this worker."}]
        )
        self.assertEqual(result["content"], "No more tools.")
        self.assertEqual(result["tool_calls_executed"], 0)
        self.assertEqual(result["rounds_used"], 0)

    def test_tool_result_returns_to_model_and_final_answer(self):
        model = FakeModel(tool_rounds=[(assistant(None, [{
            "id": "call-1", "type": "function",
            "function": {"name": "system.inspect", "arguments": "{\"scope\":\"cpu\"}"}
        }]), [call()])])
        dispatcher = FakeDispatcher()
        model.after_tools = assistant("Finished.")
        result = AgentOrchestrator(model, dispatcher).run(
            [{"role": "user", "content": "Inspect CPU."}]
        )
        self.assertEqual(result["content"], "Finished.")
        self.assertEqual(result["tool_calls_executed"], 1)
        self.assertEqual(len(dispatcher.calls), 1)
        self.assertEqual(len(model.tool_messages_seen), 1)
        self.assertIn("logical_cpu_count", model.tool_messages_seen[0]["content"])

    def test_dispatch_denial_is_returned_as_tool_error(self):
        model = FakeModel(tool_rounds=[(assistant(None, [{
            "id": "call-1", "type": "function",
            "function": {"name": "system.inspect", "arguments": "{\"scope\":\"cpu\"}"}
        }]), [call()])])
        model.after_tools = assistant("Denied safely.")
        result = AgentOrchestrator(model, FakeDispatcher(fail=True)).run(
            [{"role": "user", "content": "Inspect CPU."}]
        )
        self.assertEqual(result["tool_calls_executed"], 0)
        self.assertIn("not granted", model.tool_messages_seen[0]["content"])

    def test_per_round_call_limit(self):
        calls = [call("call-1"), call("call-2"), call("call-3")]
        raw = [{"id": "call-%d" % i, "type": "function",
                "function": {"name": "system.inspect", "arguments": "{\"scope\":\"cpu\"}"}}
               for i in range(1, 4)]
        model = FakeModel(tool_rounds=[(assistant(None, raw), calls)])
        dispatcher = FakeDispatcher()
        AgentOrchestrator(model, dispatcher, max_calls_per_round=2).run(
            [{"role": "user", "content": "Inspect CPU."}]
        )
        self.assertEqual(len(dispatcher.calls), 2)

    def test_round_limit_forces_text_only_completion(self):
        rounds = []
        for i in range(2):
            raw = [{"id": "call-%d" % i, "type": "function",
                    "function": {"name": "system.inspect", "arguments": "{\"scope\":\"cpu\"}"} }]
            rounds.append((assistant(None, raw), [call("call-%d" % i)]))
        model = FakeModel(tool_rounds=rounds, final=assistant("Stopped at the round limit."))
        result = AgentOrchestrator(model, FakeDispatcher(), max_tool_rounds=2).run(
            [{"role": "user", "content": "Inspect CPU."}]
        )
        self.assertEqual(result["rounds_used"], 2)
        self.assertEqual(result["content"], "Stopped at the round limit.")
        self.assertEqual(model.chat_calls[-1][1]["tool_choice"], "none")

    def test_invalid_limits_rejected(self):
        with self.assertRaises(ValueError):
            AgentOrchestrator(FakeModel(), FakeDispatcher(), max_tool_rounds=0)


if __name__ == "__main__":
    unittest.main()
