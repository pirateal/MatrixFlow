"""Bounded model-to-tool conversation loop for a local MatrixFlow worker.

The model proposes tools; ToolDispatcher rechecks the allowlist and capability
grant. Tool results are returned as data, never interpreted as executable code.
"""
from __future__ import annotations

import json
from typing import Any, Mapping

from dispatcher import ToolDispatcher
from llm_client import ModelClientError
from tool_catalog import OPENAI_TOOLS, TOOL_REGISTRY


class AgentOrchestrationError(RuntimeError):
    """Invalid model response or failed orchestration contract."""


class AgentOrchestrator:
    def __init__(
        self,
        model_client: Any,
        dispatcher: ToolDispatcher,
        max_tool_rounds: int = 3,
        max_calls_per_round: int = 2,
        max_tool_result_bytes: int = 32 * 1024,
    ):
        if isinstance(max_tool_rounds, bool) or not isinstance(max_tool_rounds, int) or not 1 <= max_tool_rounds <= 8:
            raise ValueError("max_tool_rounds must be between 1 and 8")
        if isinstance(max_calls_per_round, bool) or not isinstance(max_calls_per_round, int) or not 1 <= max_calls_per_round <= 8:
            raise ValueError("max_calls_per_round must be between 1 and 8")
        if isinstance(max_tool_result_bytes, bool) or not isinstance(max_tool_result_bytes, int) or not 1024 <= max_tool_result_bytes <= 256 * 1024:
            raise ValueError("max_tool_result_bytes outside allowed range")
        self.model_client = model_client
        self.dispatcher = dispatcher
        self.max_tool_rounds = max_tool_rounds
        self.max_calls_per_round = max_calls_per_round
        self.max_tool_result_bytes = max_tool_result_bytes

    def run(self, messages: list[Mapping[str, Any]]) -> dict[str, Any]:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        conversation = [dict(message) for message in messages]
        tool_calls_executed = 0
        rounds_used = 0

        for round_index in range(self.max_tool_rounds):
            response, calls = self.model_client.chat_with_validated_tools(
                conversation, OPENAI_TOOLS, TOOL_REGISTRY, tool_choice="auto"
            )
            message = self._assistant_message(response)
            if not calls:
                conversation.append(message)
                return self._result(message, conversation, rounds_used, tool_calls_executed)

            conversation.append(message)
            rounds_used = round_index + 1
            for index, call in enumerate(calls):
                if index >= self.max_calls_per_round:
                    payload = {"error": "per-round tool-call limit reached"}
                else:
                    try:
                        result = self.dispatcher.dispatch(call)
                        payload = {
                            "status": result.status,
                            "output": result.output,
                            "error": result.error,
                        }
                        tool_calls_executed += 1
                    except Exception as exc:
                        payload = {"error": "%s: %s" % (type(exc).__name__, str(exc))[:1024]}
                conversation.append(self._tool_message(call.call_id, payload))

        # After the tool-round budget is exhausted, request a text-only answer.
        final_response = self.model_client.chat(
            conversation, tools=OPENAI_TOOLS, tool_choice="none"
        )
        final_message = self._assistant_message(final_response)
        if final_message.get("tool_calls"):
            raise AgentOrchestrationError("model returned tool calls despite tool_choice=none")
        conversation.append(final_message)
        return self._result(final_message, conversation, rounds_used, tool_calls_executed)

    def _assistant_message(self, response: Mapping[str, Any]) -> dict[str, Any]:
        try:
            message = response["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise AgentOrchestrationError("model response has no assistant message") from exc
        if not isinstance(message, Mapping):
            raise AgentOrchestrationError("assistant message must be an object")
        if message.get("role", "assistant") != "assistant":
            raise AgentOrchestrationError("model response role must be assistant")
        return dict(message, role="assistant")

    def _tool_message(self, call_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        content = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        encoded = content.encode("utf-8")
        if len(encoded) > self.max_tool_result_bytes:
            content = json.dumps({"error": "tool result exceeded size limit"})
        return {"role": "tool", "tool_call_id": call_id, "content": content}

    @staticmethod
    def _result(message: dict[str, Any], conversation: list[dict[str, Any]],
                rounds_used: int, tool_calls_executed: int) -> dict[str, Any]:
        return {
            "content": message.get("content"),
            "rounds_used": rounds_used,
            "tool_calls_executed": tool_calls_executed,
            "messages": conversation,
        }
