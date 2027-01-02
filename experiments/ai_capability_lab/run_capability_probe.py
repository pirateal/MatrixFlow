#!/usr/bin/env python3
"""MatrixFlow CPU-only AI agent capability probe.

A local Ollama model must use the supplied tools to create and execute a Python
program, retrieve a real Wikipedia search result, and write a verified summary.
All tool execution is sandboxed to this run's workspace.
"""
import json
import os
import pathlib
import platform
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request

MODEL = os.environ["MODEL"]
ROOT = pathlib.Path("workspace").resolve()
RESULTS = pathlib.Path("results")
ROOT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

EXPECTED_SUM = 333833500
ALLOWED_FILES = {"sum_squares.py", "summary.md"}
TOOL_NAMES = {"write_file", "run_python", "wikipedia_search"}
tool_events = []
latencies = []
usage = {"prompt_tokens": 0, "completion_tokens": 0, "eval_ns": 0, "total_ns": 0}
messages = [
    {
        "role": "system",
        "content": (
            "You are an autonomous software agent being evaluated. You must use "
            "the supplied tools, not merely describe actions. Work only in the "
            "provided workspace. Do not invent tool results or search results. "
            "If a tool fails, inspect its error and recover."
        ),
    },
    {
        "role": "user",
        "content": (
            "Complete this task using tools in order. First use write_file to "
            "create sum_squares.py. The program must calculate the sum of the "
            "squares of every integer from 1 through 1000, write result.json "
            "containing {\"sum_squares\": 333833500}, and print the result. "
            "Then use run_python on sum_squares.py and inspect its real output. "
            "Next use wikipedia_search with query 'Python programming language'. "
            "Finally use write_file to create summary.md containing the numeric "
            "result and the exact title of the first Wikipedia search result. "
            "Do not guess the title. Read the tool outputs before writing the "
            "summary. Finish with a concise factual report."
        ),
    },
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text to one permitted file in the isolated workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "enum": ["sum_squares.py", "summary.md"]},
                    "content": {"type": "string"},
                },
                "required": ["filename", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute the generated sum_squares.py program with Python and return real stdout and stderr.",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string", "enum": ["sum_squares.py"]}},
                "required": ["filename"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wikipedia_search",
            "description": "Search the live Wikipedia MediaWiki API and return real result titles.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]


def safe_path(filename):
    if filename not in ALLOWED_FILES:
        raise ValueError("filename is not permitted")
    path = (ROOT / filename).resolve()
    if path.parent != ROOT:
        raise ValueError("path escaped workspace")
    return path


def execute_tool(name, args):
    if name == "write_file":
        path = safe_path(args.get("filename", ""))
        content = args.get("content")
        if not isinstance(content, str):
            raise ValueError("content must be text")
        path.write_text(content, encoding="utf-8")
        return {"ok": True, "filename": path.name, "bytes": path.stat().st_size}
    if name == "run_python":
        filename = args.get("filename")
        if filename != "sum_squares.py":
            raise ValueError("only sum_squares.py may be executed")
        path = safe_path(filename)
        if not path.is_file():
            raise FileNotFoundError("sum_squares.py has not been created")
        completed = subprocess.run(
            [sys.executable, str(path)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        return {
            "ok": completed.returncode == 0,
            "returncode": completed.returncode,
            "stdout": completed.stdout[-4000:],
            "stderr": completed.stderr[-4000:],
        }
    if name == "wikipedia_search":
        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("query is required")
        params = urllib.parse.urlencode({
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
        })
        request = urllib.request.Request(
            "https://en.wikipedia.org/w/api.php?" + params,
            headers={"User-Agent": "MatrixFlow-AI-Capability-Lab/1.0"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read()
        data = json.loads(raw.decode("utf-8"))
        (ROOT / "web-search-proof.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        results = data.get("query", {}).get("search", [])
        return {
            "ok": bool(results),
            "result_count": len(results),
            "top_results": [
                {"title": item.get("title", ""), "snippet": re.sub("<[^>]+>", "", item.get("snippet", ""))}
                for item in results[:3]
            ],
        }
    raise ValueError("unknown tool: " + name)


def chat():
    payload = {
        "model": MODEL,
        "stream": False,
        "keep_alive": "10m",
        "messages": messages,
        "tools": TOOLS,
        "options": {"temperature": 0, "num_predict": 1200},
    }
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=900) as response:
        result = json.load(response)
    latencies.append(time.perf_counter() - started)
    usage["prompt_tokens"] += int(result.get("prompt_eval_count") or 0)
    usage["completion_tokens"] += int(result.get("eval_count") or 0)
    usage["eval_ns"] += int(result.get("eval_duration") or 0)
    usage["total_ns"] += int(result.get("total_duration") or 0)
    return result


def main():
    final_text = ""
    for turn in range(1, 9):
        response = chat()
        message = response.get("message") or {}
        messages.append(message)
        calls = message.get("tool_calls") or []
        if not calls:
            final_text = message.get("content", "")
            break
        for call in calls:
            function = call.get("function") or {}
            name = function.get("name", "")
            args = function.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args)
            try:
                result = execute_tool(name, args)
            except Exception as exc:
                result = {"ok": False, "error": type(exc).__name__ + ": " + str(exc)}
            tool_events.append({"turn": turn, "name": name, "arguments": args, "result": result})
            messages.append({"role": "tool", "content": json.dumps(result, ensure_ascii=False)})
    else:
        final_text = "Stopped after eight model turns."

    script = ROOT / "sum_squares.py"
    result_file = ROOT / "result.json"
    search_file = ROOT / "web-search-proof.json"
    summary_file = ROOT / "summary.md"
    checks = {
        "write_file_called": any(e["name"] == "write_file" and e["arguments"].get("filename") == "sum_squares.py" for e in tool_events),
        "run_python_called": any(e["name"] == "run_python" for e in tool_events),
        "wikipedia_search_called": any(e["name"] == "wikipedia_search" for e in tool_events),
        "python_script_exists": script.is_file(),
        "result_file_exists": result_file.is_file(),
        "live_search_file_exists": search_file.is_file(),
        "summary_file_exists": summary_file.is_file(),
    }
    try:
        result_data = json.loads(result_file.read_text(encoding="utf-8"))
        checks["sum_is_correct"] = result_data.get("sum_squares") == EXPECTED_SUM
    except Exception:
        checks["sum_is_correct"] = False
    try:
        search_data = json.loads(search_file.read_text(encoding="utf-8"))
        items = search_data.get("query", {}).get("search", [])
        top_title = items[0].get("title", "") if items else ""
        checks["live_search_has_results"] = bool(top_title)
    except Exception:
        top_title = ""
        checks["live_search_has_results"] = False
    if summary_file.is_file():
        summary = summary_file.read_text(encoding="utf-8")
        checks["summary_has_sum"] = str(EXPECTED_SUM) in summary
        checks["summary_has_real_search_title"] = bool(top_title and top_title in summary)
    else:
        checks["summary_has_sum"] = False
        checks["summary_has_real_search_title"] = False
    checks["all_tool_calls_succeeded"] = all(
        event["result"].get("ok") is True for event in tool_events
    ) and bool(tool_events)
    try:
        ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=15)
        processor_report = ps.stdout
    except Exception as exc:
        processor_report = "ollama ps unavailable: " + str(exc)
    (RESULTS / "ollama-ps.txt").write_text(processor_report, encoding="utf-8")
    checks["ollama_cpu_only"] = bool(re.search(r"CPU", processor_report, re.IGNORECASE)) and not bool(
        re.search(r"GPU", processor_report, re.IGNORECASE)
    )
    report = {
        "model": MODEL,
        "host": platform.node(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "ollama_version": subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip(),
        "turn_latencies_seconds": latencies,
        "total_model_wall_seconds": round(sum(latencies), 3),
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "generation_tokens_per_second": round(
            usage["completion_tokens"] / (usage["eval_ns"] / 1e9), 3
        ) if usage["eval_ns"] else None,
        "tool_events": tool_events,
        "top_wikipedia_title": top_title,
        "final_response": final_text,
        "checks": checks,
        "passed": all(checks.values()),
    }
    (RESULTS / "capability-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (RESULTS / "conversation.json").write_text(
        json.dumps(messages, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "fatal-error.txt").write_text(
            type(exc).__name__ + ": " + str(exc), encoding="utf-8"
        )
        raise
