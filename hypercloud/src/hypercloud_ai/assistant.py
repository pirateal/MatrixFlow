"""Tool-using research assistant; no arbitrary shell or code execution."""

from __future__ import annotations

import json
from typing import Any, Callable

from .ledger import ResearchLedger
from .model_catalogue import search_models


class ResearchAssistant:
    def __init__(self, client: Any, ledger: ResearchLedger, *, max_tool_rounds: int = 3):
        if not 1 <= max_tool_rounds <= 8:
            raise ValueError("max_tool_rounds must be between 1 and 8")
        self.client = client
        self.ledger = ledger
        self.max_tool_rounds = max_tool_rounds
        self.tools: dict[str, Callable[[dict[str, Any]], Any]] = {
            "search_research_ledger": self._search_ledger,
            "record_research_note": self._record_note,
            "search_huggingface_models": self._search_models,
        }

    @staticmethod
    def _tool_schemas() -> list[dict]:
        return [
            {"type": "function", "function": {
                "name": "search_research_ledger",
                "description": "Search previously recorded research notes and experiment results.",
                "parameters": {"type": "object", "properties": {
                    "query": {"type": "string"},
                }, "required": ["query"], "additionalProperties": False},
            }},
            {"type": "function", "function": {
                "name": "record_research_note",
                "description": "Save a research note or finding to persistent memory.",
                "parameters": {"type": "object", "properties": {
                    "title": {"type": "string"}, "body": {"type": "string"},
                }, "required": ["title", "body"], "additionalProperties": False},
            }},
            {"type": "function", "function": {
                "name": "search_huggingface_models",
                "description": "Search public Hugging Face model metadata; does not download or execute models.",
                "parameters": {"type": "object", "properties": {
                    "query": {"type": "string"},
                    "task": {"type": "string"},
                }, "required": ["query"], "additionalProperties": False},
            }},
        ]

    def _search_ledger(self, args: dict) -> list[dict]:
        query = args.get("query")
        if not isinstance(query, str) or len(query) > 500:
            raise ValueError("query must be a string of at most 500 characters")
        return self.ledger.search(query, limit=10)

    def _record_note(self, args: dict) -> dict:
        title, body = args.get("title"), args.get("body")
        if not isinstance(title, str) or not isinstance(body, str):
            raise ValueError("title and body must be strings")
        if len(title) > 300 or len(body) > 20_000:
            raise ValueError("research note exceeds size limits")
        item_id = self.ledger.add("research_note", title, body)
        return {"saved": True, "id": item_id}

    def _search_models(self, args: dict) -> list[dict]:
        query = args.get("query", "")
        task = args.get("task")
        if not isinstance(query, str) or len(query) > 200:
            raise ValueError("query must be a string of at most 200 characters")
        if task is not None and (not isinstance(task, str) or len(task) > 100):
            raise ValueError("task must be a short string")
        return search_models(query, task=task, limit=10)

    def respond(self, question: str, *, history: list[dict] | None = None) -> str:
        if not question.strip() or len(question) > 20_000:
            raise ValueError("question must be non-empty and at most 20000 characters")
        messages = [{"role": "system", "content": (
            "You are HyperCloud, a CPU-only autonomous AI research assistant. "
            "Research carefully, distinguish evidence from hypotheses, cite source "
            "identifiers when available, and admit uncertainty. Tools are limited "
            "to research memory and public model metadata. Never claim a tool ran "
            "unless its result is returned."
        )}]
        if history:
            messages.extend(history[-20:])
        messages.append({"role": "user", "content": question})

        for _ in range(self.max_tool_rounds):
            message = self.client.chat(messages, tools=self._tool_schemas())
            calls = message.get("tool_calls") or []
            if not calls:
                return message.get("content") or ""
            messages.append(message)
            for call in calls:
                function = call.get("function", {})
                name = function.get("name")
                call_id = call.get("id") or call.get("tool_call_id") or "tool-call"
                try:
                    args = json.loads(function.get("arguments") or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("tool arguments must be an object")
                    handler = self.tools.get(name)
                    if handler is None:
                        raise ValueError("unknown tool")
                    result = handler(args)
                    output = {"ok": True, "result": result}
                except Exception as exc:
                    output = {"ok": False, "error": str(exc)}
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(output, ensure_ascii=False),
                })
        return "I reached the tool-call limit. Please narrow the research question."
