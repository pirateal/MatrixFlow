#!/usr/bin/env python3
"""Bounded real-tool qualification for OpenAI-compatible local model endpoints."""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time
from typing import Any

BASE = pathlib.Path(os.environ.get("AGENT_WORKSPACE", "workspace")).resolve()
BASE.mkdir(parents=True, exist_ok=True)
HARNESS = os.environ["HARNESS"]
MODEL = os.environ["MODEL_ID"]
API_BASE = os.environ["OPENAI_BASE_URL"]
API_KEY = os.environ.get("OPENAI_API_KEY", "matrixflow-local")
TARGET = BASE / f"{HARNESS}-proof.json"
EVENTS: list[dict[str, Any]] = []


def safe_path(name: str) -> pathlib.Path:
    p = pathlib.Path(name)
    if p.name != name or name in ("", ".", ".."):
        raise ValueError("Only a simple filename inside the workspace is allowed")
    return BASE / name


def calculate_sum_squares(n: int) -> int:
    if not isinstance(n, int) or n < 1 or n > 10000:
        raise ValueError("n must be an integer between 1 and 10000")
    value = n * (n + 1) * (2 * n + 1) // 6
    EVENTS.append({"tool": "calculate_sum_squares", "n": n, "result": value})
    return value


def write_file(filename: str, content: str) -> str:
    path = safe_path(filename)
    path.write_text(content, encoding="utf-8")
    EVENTS.append({"tool": "write_file", "filename": filename, "bytes": len(content.encode())})
    return f"WROTE {filename} ({path.stat().st_size} bytes)"


def read_file(filename: str) -> str:
    path = safe_path(filename)
    content = path.read_text(encoding="utf-8")
    EVENTS.append({"tool": "read_file", "filename": filename, "bytes": len(content.encode())})
    return content


def run_smolagents() -> dict[str, Any]:
    from smolagents import OpenAIModel, ToolCallingAgent, tool

    @tool
    def calc_tool(n: int) -> int:
        """Calculate the exact sum of squares from 1 through n.

        Args:
            n: Integer from 1 through 10000.
        """
        return calculate_sum_squares(n)

    @tool
    def write_tool(filename: str, content: str) -> str:
        """Write content to a simple filename in the isolated workspace.

        Args:
            filename: Simple filename, without directory components.
            content: Text content to write.
        """
        return write_file(filename, content)

    @tool
    def read_tool(filename: str) -> str:
        """Read a file from the isolated workspace.

        Args:
            filename: Simple filename, without directory components.
        """
        return read_file(filename)

    model = OpenAIModel(
        model_id=MODEL,
        api_base=API_BASE,
        api_key=API_KEY,
        temperature=0.0,
        max_tokens=1200,
    )
    agent = ToolCallingAgent(tools=[calc_tool, write_tool, read_tool], model=model, max_steps=7)
    started = time.perf_counter()
    answer = agent.run(
        f"Use your tools to complete this task, not just explain it. "
        f"Call calc_tool with n=1000. Then use write_tool to create {TARGET.name} "
        f"with JSON exactly containing the key sum_squares and the returned integer. "
        f"Then call read_tool on {TARGET.name} and verify the value. "
        f"Do not invent the result."
    )
    return {"elapsed_seconds": round(time.perf_counter() - started, 3), "answer": str(answer)[:2000]}


def run_pydantic_ai() -> dict[str, Any]:
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

    provider = OpenAICompatibleProvider(
        "matrixflow-local",
        base_url=API_BASE,
        api_key=API_KEY,
    )
    model = OpenAIChatModel(MODEL, provider=provider)
    agent = Agent(model, system_prompt=(
        "You are a tool-using agent. You must use the supplied tools, never fabricate their outputs. "
        "Calculate the requested value, write the JSON file, then read it back."
    ), retries=1)

    @agent.tool_plain
    def calc_tool(n: int) -> int:
        """Calculate the exact sum of squares from 1 through n. n must be 1..10000."""
        return calculate_sum_squares(n)

    @agent.tool_plain
    def write_tool(filename: str, content: str) -> str:
        """Write content to a simple filename in the isolated workspace."""
        return write_file(filename, content)

    @agent.tool_plain
    def read_tool(filename: str) -> str:
        """Read a file from the isolated workspace."""
        return read_file(filename)

    started = time.perf_counter()
    result = agent.run_sync(
        f"Use calc_tool(n=1000), then write_tool to create {TARGET.name} "
        f"as JSON with key sum_squares and the exact returned integer. "
        f"Then call read_tool on {TARGET.name} and verify the value."
    )
    return {"elapsed_seconds": round(time.perf_counter() - started, 3), "answer": str(result.output)[:2000]}


def main() -> int:
    result: dict[str, Any] = {"harness": HARNESS, "model": MODEL, "api_base": API_BASE}
    try:
        if HARNESS == "smolagents":
            result.update(run_smolagents())
        elif HARNESS == "pydantic-ai":
            result.update(run_pydantic_ai())
        else:
            raise ValueError(f"Unknown HARNESS={HARNESS}")
        data = json.loads(TARGET.read_text(encoding="utf-8"))
        result["file_created"] = True
        result["sum_squares"] = data.get("sum_squares")
        result["verified"] = data.get("sum_squares") == 333833500
        result["tool_events"] = EVENTS
        result["tool_names_used"] = sorted({e["tool"] for e in EVENTS})
        result["all_required_tools_used"] = {"calculate_sum_squares", "write_file", "read_file"}.issubset(result["tool_names_used"])
        result["passed"] = result["verified"] and result["all_required_tools_used"]
    except Exception as exc:
        result.update({"passed": False, "error": repr(exc), "tool_events": EVENTS})
    out = pathlib.Path(os.environ.get("RESULT_JSON", f"{HARNESS}-result.json"))
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
