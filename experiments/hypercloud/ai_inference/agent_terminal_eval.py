#!/usr/bin/env python3
"""Bounded Ollama agent harness with a real, isolated Docker terminal."""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = Path(os.environ.get("AGENT_WORKSPACE", ROOT / "agent_workspace")).resolve()
WORK.mkdir(parents=True, exist_ok=True)
MODEL = os.environ["MODEL"]
ROLE = os.environ["ROLE"]
BASE = "http://127.0.0.1:11434/api/chat"
MAX_TURNS = 10
MAX_FILE_BYTES = 24000
ALLOWED_FILES = {"fp4_lut.py", "test_fp4_lut.py", "TASK.md"}

def safe_path(name):
    if name not in ALLOWED_FILES:
        raise ValueError("path is outside the fixed workspace allowlist")
    return WORK / name

def write_file(path, content):
    if ROLE != "builder":
        raise PermissionError("reviewer has read-only filesystem access")
    if path != "fp4_lut.py":
        raise ValueError("builder may create or replace only fp4_lut.py")
    data = content.encode("utf-8")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("file exceeds 24 KB limit")
    safe_path(path).write_text(content, encoding="utf-8")
    return {"written": path, "bytes": len(data)}

def read_file(path):
    p = safe_path(path)
    if not p.is_file():
        raise FileNotFoundError(path)
    data = p.read_text(encoding="utf-8")
    if len(data.encode("utf-8")) > MAX_FILE_BYTES:
        raise ValueError("file exceeds read limit")
    return {"path": path, "content": data}

def terminal(command):
    commands = {
        "pwd": ["python", "-c", "import os; print(os.getcwd())"],
        "ls": ["python", "-c", "import os; print('\\n'.join(sorted(os.listdir('.'))))"],
        "compile": ["python", "-m", "py_compile", "fp4_lut.py"],
        "test": ["python", "-m", "unittest", "-v", "test_fp4_lut"],
    }
    if command not in commands:
        raise ValueError("terminal command must be one of: pwd, ls, compile, test")
    docker = [
        "docker", "run", "--rm", "--network", "none",
        "--memory=1g", "--cpus=1", "--pids-limit=64",
        "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev,size=64m",
        "--mount", f"type=bind,src={WORK},dst=/workspace,rw",
        "-w", "/workspace", "python:3.12-slim",
        *commands[command],
    ]
    started = time.monotonic()
    proc = subprocess.run(docker, text=True, capture_output=True, timeout=45, check=False,
                          env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp"})
    return {"command": command, "exit_code": proc.returncode,
            "stdout": proc.stdout[-8000:], "stderr": proc.stderr[-4000:],
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "sandbox": "Docker; network=none; 1 GiB RAM; 1 CPU; 64 PIDs; read-only root"}

def finish(verdict, summary, evidence):
    return {"verdict": verdict, "summary": summary, "evidence": evidence}

TOOLS = [
 {"type":"function","function":{"name":"read_file","description":"Read one allowlisted workspace file.",
  "parameters":{"type":"object","properties":{"path":{"type":"string","enum":sorted(ALLOWED_FILES)}},"required":["path"]}}},
 {"type":"function","function":{"name":"terminal","description":"Use the real isolated terminal. Commands: pwd, ls, compile, test. 'test' runs the deterministic unittest suite.",
  "parameters":{"type":"object","properties":{"command":{"type":"string","enum":["pwd","ls","compile","test"]}},"required":["command"]}}},
 {"type":"function","function":{"name":"finish","description":"Finish the assignment with an evidence-based verdict.",
  "parameters":{"type":"object","properties":{"verdict":{"type":"string","enum":["PASS","FAIL"]},"summary":{"type":"string"},"evidence":{"type":"array","items":{"type":"string"}}},"required":["verdict","summary","evidence"]}}},
]
if ROLE == "builder":
    TOOLS.insert(0, {"type":"function","function":{"name":"write_file","description":"Write the implementation file fp4_lut.py in your workspace.",
      "parameters":{"type":"object","properties":{"path":{"type":"string","enum":["fp4_lut.py"]},"content":{"type":"string"}},"required":["path","content"]}}})

TASK = """You are an engineering agent in MatrixFlow. Implement a small, correct CPU-only FP4 logic LUT primitive.
Read TASK.md and test_fp4_lut.py first. You have a real terminal tool; use it. Do not claim tests passed unless you ran them and saw exit_code 0.
Builder: implement fp4_lut.py using only Python standard library. Required API:
  apply_lut(table: int, a: int, b: int) -> int
  truth_table(function) -> int
  compose_unary(first: int, second: int) -> int
All values are 4-bit (0..15). apply_lut applies one 2-input Boolean truth table independently to four packed bit lanes. For lane i, input index is (bit(a,i)<<1)|bit(b,i); output bit is (table >> index)&1. truth_table accepts a callable f(a,b) returning bool/int 0 or 1 and packs outputs for inputs (0,0),(0,1),(1,0),(1,1) into bits 0..3 respectively. compose_unary composes two 4-entry unary Boolean tables encoded in low four bits: first maps x to y, second maps y to z; return the composed low-four-bit table. Validate types/ranges; reject bool where an integer operand is expected, and reject non-binary callable results.
You may inspect and run tests repeatedly. Write only fp4_lut.py. Use terminal compile and test commands. If tests expose a defect, fix it. Finish with PASS only after the full test suite passes. No network, no extra packages, no GPU/CUDA, no repo writes."""
REVIEW = """You are the independent reviewer for MatrixFlow's FP4 LUT task. Read TASK.md, test_fp4_lut.py, and fp4_lut.py. You have your own real isolated terminal. Independently run compile and the full test suite. Review edge cases and semantics against TASK.md, not just whether tests pass. Do not modify files. Report concrete defects with file/line references. Finish PASS only if implementation matches the contract, validation is sound, and tests pass; otherwise FAIL. No network, no extra packages, no GPU/CUDA."""
def call_model(messages):
    payload = {"model": MODEL, "messages": messages, "tools": TOOLS,
               "stream": False, "think": False,
               "options": {"temperature": 0.15, "num_ctx": 8192, "num_predict": 2200, "num_gpu": 0}}
    req = urllib.request.Request(BASE, data=json.dumps(payload).encode(),
                                 headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=900) as response:
        return json.load(response)["message"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=["builder","reviewer"], required=True)
    args = parser.parse_args()
    global ROLE
    ROLE = args.role
    (WORK / "TASK.md").write_text(TASK.strip() + "\n", encoding="utf-8") if ROLE == "builder" else None
    system = TASK if ROLE == "builder" else REVIEW
    messages = [{"role":"system","content":system},
                {"role":"user","content":"Start by inspecting the task and tests, then use your terminal. Complete the task and provide an evidence-based verdict."}]
    final = None
    tool_events = []
    for turn in range(MAX_TURNS):
        msg = call_model(messages)
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            # Do not treat prose as completion; request a structured tool call.
            messages.append({"role":"user","content":"You must use the finish tool with a structured PASS/FAIL verdict and evidence. Continue using tools if work remains."})
            continue
        for item in calls:
            fn = item["function"]["name"]
            raw = item["function"].get("arguments", {})
            if isinstance(raw, str):
                raw = json.loads(raw)
            try:
                if fn == "write_file": result = write_file(**raw)
                elif fn == "read_file": result = read_file(**raw)
                elif fn == "terminal": result = terminal(**raw)
                elif fn == "finish":
                    final = finish(**raw)
                    result = final
                else: raise ValueError("unknown tool")
            except Exception as exc:
                result = {"error": type(exc).__name__ + ": " + str(exc)}
            tool_events.append({"turn":turn+1,"tool":fn,"arguments":raw,"result":result})
            messages.append({"role":"tool","tool_name":fn,"content":json.dumps(result)})
        if final is not None:
            break
    output = {"role":ROLE,"model":MODEL,"verdict":final,"tool_events":tool_events}
    outpath = WORK / f"{ROLE}_result.json"
    outpath.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    if final is None or final["verdict"] != "PASS":
        sys.exit(1)
    if ROLE == "builder":
        tests = [e for e in tool_events if e["tool"] == "terminal" and e["arguments"].get("command") == "test"]
        if not tests or tests[-1]["result"].get("exit_code") != 0:
            print("Builder did not finish after a passing terminal test.", file=sys.stderr)
            sys.exit(2)
    if ROLE == "reviewer":
        tests = [e for e in tool_events if e["tool"] == "terminal" and e["arguments"].get("command") == "test"]
        if not tests or tests[-1]["result"].get("exit_code") != 0:
            print("Reviewer did not independently run a passing test suite.", file=sys.stderr)
            sys.exit(2)

if __name__ == "__main__":
    main()
