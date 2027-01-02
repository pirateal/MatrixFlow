#!/usr/bin/env python3
"""Qwen3.5 autonomous C-engineering challenge with independently verified exhaustive ALU tests."""
import csv
import hashlib
import json
import os
import pathlib
import platform
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

MODEL = os.environ["MODEL"]
ROOT = pathlib.Path("workspace").resolve()
RESULTS = pathlib.Path("results")
ROOT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
EXPECTED_ROWS = 5 * 16 * 16
events = []
messages = [
    {
        "role": "system",
        "content": (
            "You are an autonomous C hardware-engineering agent. You must use "
            "the supplied tools to write, compile and execute a real C program. "
            "Do not merely describe code. Work only in the isolated workspace. "
            "Recover from compiler errors by editing and recompiling."
        ),
    },
    {
        "role": "user",
        "content": (
            "Implement a 4-bit combinational ALU in C11. It must enumerate every "
            "pair of 4-bit operands a,b in [0,15] for five operations: ADD, SUB, "
            "XOR, AND, OR. Print exactly one CSV row per operation and operand "
            "pair with seven fields: OP,A,B,RESULT,CARRY,BORROW,ZERO. RESULT is "
            "always masked to four bits. ADD sets CARRY when a+b exceeds 15. "
            "SUB sets BORROW when a is less than b. All other CARRY/BORROW flags "
            "are zero. ZERO is one exactly when RESULT is zero. No header or "
            "extra output. Use write_file to create alu.c, compile_c to compile "
            "it with strict warnings, and run_alu to execute it. If compilation "
            "fails, inspect the compiler output, fix the source and retry. "
            "Finish with a short report of the exhaustive test."
        ),
    },
]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write the C source file in the isolated workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "enum": ["alu.c"]},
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
            "name": "compile_c",
            "description": "Compile workspace/alu.c using gcc C11 with warnings treated as errors.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_alu",
            "description": "Execute the compiled ALU binary and save its complete CSV output for independent verification.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]
latencies = []
usage = {"prompt_tokens": 0, "completion_tokens": 0, "eval_ns": 0}


def chat():
    payload = {
        "model": MODEL,
        "stream": False,
        "keep_alive": "10m",
        "messages": messages,
        "tools": TOOLS,
        "options": {"temperature": 0, "num_predict": 2048},
    }
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=900) as response:
            data = json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError("Ollama HTTP " + str(exc.code) + ": " + detail[:2000])
    latencies.append(time.perf_counter() - started)
    usage["prompt_tokens"] += int(data.get("prompt_eval_count") or 0)
    usage["completion_tokens"] += int(data.get("eval_count") or 0)
    usage["eval_ns"] += int(data.get("eval_duration") or 0)
    return data


def execute(name, args):
    if name == "write_file":
        if args.get("filename") != "alu.c" or not isinstance(args.get("content"), str):
            raise ValueError("only alu.c with text content is permitted")
        path = ROOT / "alu.c"
        path.write_text(args["content"], encoding="utf-8")
        return {"ok": True, "bytes": path.stat().st_size}
    if name == "compile_c":
        source = ROOT / "alu.c"
        if not source.is_file():
            raise FileNotFoundError("alu.c does not exist")
        result = subprocess.run(
            ["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic", "alu.c", "-o", "alu"],
            cwd=ROOT, text=True, capture_output=True, timeout=60, check=False,
        )
        return {
            "ok": result.returncode == 0,
            "returncode": result.returncode,
            "stdout": result.stdout[-3000:],
            "stderr": result.stderr[-5000:],
            "binary_exists": (ROOT / "alu").is_file(),
        }
    if name == "run_alu":
        binary = ROOT / "alu"
        if not binary.is_file():
            raise FileNotFoundError("compile_c must succeed before run_alu")
        result = subprocess.run(
            [str(binary)], cwd=ROOT, text=True, capture_output=True, timeout=30, check=False,
        )
        (ROOT / "alu-output.csv").write_text(result.stdout, encoding="utf-8")
        return {
            "ok": result.returncode == 0,
            "returncode": result.returncode,
            "line_count": len(result.stdout.splitlines()),
            "stdout_sha256": hashlib.sha256(result.stdout.encode()).hexdigest(),
            "first_rows": result.stdout.splitlines()[:4],
            "stderr": result.stderr[-2000:],
        }
    raise ValueError("unknown tool: " + name)


def verify():
    source = ROOT / "alu.c"
    output = ROOT / "alu-output.csv"
    checks = {
        "write_file_called": any(e["name"] == "write_file" and e["result"].get("ok") for e in events),
        "compile_c_called": any(e["name"] == "compile_c" and e["result"].get("ok") for e in events),
        "run_alu_called": any(e["name"] == "run_alu" and e["result"].get("ok") for e in events),
        "source_exists": source.is_file(),
        "binary_exists": (ROOT / "alu").is_file(),
        "output_exists": output.is_file(),
    }
    row_count = 0
    mismatches = []
    seen = set()
    if output.is_file():
        try:
            with output.open(newline="", encoding="utf-8") as stream:
                for row in csv.reader(stream):
                    row_count += 1
                    if len(row) != 7:
                        mismatches.append({"row": row_count, "error": "expected 7 CSV fields", "value": row})
                        continue
                    op = row[0]
                    try:
                        _, a, b, result, carry, borrow, zero = [row[0]] + [int(x) for x in row[1:]]
                    except Exception:
                        mismatches.append({"row": row_count, "error": "non-integer field", "value": row})
                        continue
                    key = (op, a, b)
                    if key in seen:
                        mismatches.append({"row": row_count, "error": "duplicate operand pair", "value": key})
                        continue
                    seen.add(key)
                    if not (0 <= a <= 15 and 0 <= b <= 15):
                        mismatches.append({"row": row_count, "error": "operand out of range", "value": key})
                        continue
                    if op == "ADD":
                        raw = a + b
                        expected = (raw & 15, int(raw > 15), 0)
                    elif op == "SUB":
                        raw = a - b
                        expected = (raw & 15, 0, int(a < b))
                    elif op == "XOR":
                        expected = (a ^ b, 0, 0)
                    elif op == "AND":
                        expected = (a & b, 0, 0)
                    elif op == "OR":
                        expected = (a | b, 0, 0)
                    else:
                        mismatches.append({"row": row_count, "error": "unknown operation", "value": op})
                        continue
                    if (result, carry, borrow) != expected or zero != int(result == 0):
                        mismatches.append({
                            "row": row_count, "op": op, "a": a, "b": b,
                            "actual": [result, carry, borrow, zero],
                            "expected": [expected[0], expected[1], expected[2], int(expected[0] == 0)],
                        })
        except Exception as exc:
            mismatches.append({"error": type(exc).__name__ + ": " + str(exc)})
    expected_keys = {(op, a, b) for op in ("ADD", "SUB", "XOR", "AND", "OR") for a in range(16) for b in range(16)}
    checks["exactly_1280_rows"] = row_count == EXPECTED_ROWS
    checks["all_1280_cases_present_once"] = seen == expected_keys
    checks["all_results_and_flags_correct"] = not mismatches
    try:
        ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=15)
        processor = ps.stdout
    except Exception as exc:
        processor = str(exc)
    (RESULTS / "ollama-ps.txt").write_text(processor, encoding="utf-8")
    checks["ollama_cpu_only"] = bool(re.search(r"CPU", processor, re.I)) and not bool(re.search(r"GPU", processor, re.I))
    return checks, row_count, mismatches[:20], processor


def main():
    final = ""
    api_error = None
    for turn in range(1, 9):
        try:
            response = chat()
        except Exception as exc:
            api_error = type(exc).__name__ + ": " + str(exc)
            break
        message = response.get("message") or {}
        messages.append(message)
        calls = message.get("tool_calls") or []
        if not calls:
            final = message.get("content", "")
            break
        for call in calls:
            fn = call.get("function") or {}
            name = fn.get("name", "")
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args)
            try:
                result = execute(name, args)
            except Exception as exc:
                result = {"ok": False, "error": type(exc).__name__ + ": " + str(exc)}
            events.append({"turn": turn, "name": name, "arguments": args, "result": result})
            messages.append({"role": "tool", "content": json.dumps(result)})
    checks, row_count, mismatches, processor = verify()
    checks["ollama_tool_api_accepted"] = api_error is None
    checks["no_tool_api_error"] = api_error is None
    report = {
        "model": MODEL,
        "machine": platform.machine(),
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "turn_latencies_seconds": latencies,
        "total_model_wall_seconds": round(sum(latencies), 3),
        "completion_tokens": usage["completion_tokens"],
        "generation_tokens_per_second": round(usage["completion_tokens"] / (usage["eval_ns"] / 1e9), 3) if usage["eval_ns"] else None,
        "tool_events": events,
        "api_error": api_error,
        "final_response": final,
        "rows_observed": row_count,
        "mismatches_sample": mismatches,
        "checks": checks,
        "passed": all(checks.values()),
    }
    (RESULTS / "engineering-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RESULTS / "conversation.json").write_text(json.dumps(messages, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
