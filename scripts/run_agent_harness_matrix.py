#!/usr/bin/env python3
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time
import urllib.request

MODEL = os.environ["MODEL"]
OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
ROOT = pathlib.Path.cwd()
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

def post(path, payload):
    req = urllib.request.Request(
        OLLAMA + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as response:
        return json.loads(response.read())

def run_command(command, cwd, env, log_path, timeout=1200):
    started = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        try:
            proc = subprocess.run(
                command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                text=True, timeout=timeout, check=False,
            )
            code = proc.returncode
        except subprocess.TimeoutExpired:
            log.write("\nMATRIXFLOW_TIMEOUT\n")
            code = 124
    return {"exit_code": code, "wall_seconds": round(time.time() - started, 3)}

def direct_benchmark():
    post("/api/chat", {
        "model": MODEL, "messages": [{"role": "user", "content": "Reply READY"}],
        "stream": False, "options": {"num_predict": 16},
    })
    samples = []
    for _ in range(2):
        start = time.time()
        out = post("/api/chat", {
            "model": MODEL,
            "messages": [{"role": "user", "content":
                "Explain in about 100 words why CPU cache locality improves program performance."}],
            "stream": False,
            "options": {"num_predict": 128, "temperature": 0.2},
        })
        eval_count = out.get("eval_count", 0)
        eval_duration = out.get("eval_duration", 0)
        prompt_count = out.get("prompt_eval_count", 0)
        prompt_duration = out.get("prompt_eval_duration", 0)
        samples.append({
            "completion_tokens": eval_count,
            "generation_tps": eval_count / (eval_duration / 1e9) if eval_duration else None,
            "prompt_tokens": prompt_count,
            "prompt_tps": prompt_count / (prompt_duration / 1e9) if prompt_duration else None,
            "wall_seconds": round(time.time() - start, 3),
        })
    tool = post("/api/chat", {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You MUST call multiply. Do not calculate in text."},
            {"role": "user", "content": "Call multiply with a=17 and b=19."},
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "multiply",
                "description": "Multiply two integers.",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                    "required": ["a", "b"],
                    "additionalProperties": False,
                },
            },
        }],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 128},
    })
    calls = (tool.get("message") or {}).get("tool_calls") or []
    parsed = [{
        "name": (call.get("function") or {}).get("name"),
        "arguments": (call.get("function") or {}).get("arguments"),
    } for call in calls]
    native_pass = (
        len(parsed) == 1 and parsed[0]["name"] == "multiply"
        and parsed[0]["arguments"] == {"a": 17, "b": 19}
    )
    speeds = [sample["generation_tps"] for sample in samples if sample["generation_tps"] is not None]
    result = {
        "model": MODEL,
        "samples": samples,
        "median_generation_tps": statistics.median(speeds) if speeds else None,
        "native_tool_call": {"passed": native_pass, "calls": parsed},
    }
    (RESULTS / "direct-benchmark.json").write_text(json.dumps(result, indent=2))
    return result

def prepare_workspace(harness):
    work = ROOT / ("workspace-" + harness)
    work.mkdir(exist_ok=True)
    token = os.urandom(16).hex()
    (work / "INPUT.txt").write_text(f"token={token}\na=17\nb=19\n")
    verifier = """import json, pathlib
values = dict(line.split("=", 1) for line in pathlib.Path("INPUT.txt").read_text().splitlines())
actual = json.loads(pathlib.Path("answer.json").read_text())
expected = {"token": values["token"], "product": int(values["a"]) * int(values["b"])}
if actual != expected:
    raise SystemExit(f"FAIL expected={expected!r} actual={actual!r}")
print("MATRIXFLOW_HARNESS_TASK_PASS")
print(json.dumps({"status": "passed", "product": expected["product"]}))
"""
    (work / "verify.py").write_text(verifier)
    return work, token

def run_opencode():
    harness = "opencode"
    work, token = prepare_workspace(harness)
    config = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"ollama/{MODEL}",
        "provider": {
            "ollama": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Ollama",
                "options": {"baseURL": OLLAMA + "/v1"},
                "models": {
                    MODEL: {"name": MODEL, "tool_call": True,
                            "limit": {"context": 8192, "output": 2048}}
                },
            }
        },
        "tools": {
            "bash": True, "read": True, "write": True, "edit": True,
            "glob": False, "grep": False, "task": False,
            "todowrite": False, "webfetch": False, "skill": False,
        },
        "permission": {
            "*": "deny", "read": "allow", "edit": "allow",
            "bash": {"*": "deny", "python3 verify.py": "allow"},
        },
        "agents": {
            "matrixflow": {
                "mode": "primary",
                "description": "Minimal file and shell task agent",
                "system": "Use only read, write, and bash. Never call explore, task, subagents, or web tools. Read INPUT.txt, write answer.json with exactly token and product, then run python3 verify.py.",
                "steps": 8,
                "tools": {"bash": True, "read": True, "write": True, "edit": True,
                          "glob": False, "grep": False, "task": False,
                          "todowrite": False, "webfetch": False, "skill": False},
                "permissions": [
                    {"action": "*", "resource": "*", "effect": "deny"},
                    {"action": "read", "resource": "INPUT.txt", "effect": "allow"},
                    {"action": "edit", "resource": "answer.json", "effect": "allow"},
                    {"action": "shell", "resource": "python3 verify.py", "effect": "allow"},
                ],
            }
        },
    }
    (work / "opencode.json").write_text(json.dumps(config, indent=2))
    prompt = ("Read INPUT.txt. Create answer.json containing exactly two keys: token (copy the token from INPUT.txt) "
              "and product (a multiplied by b). Then run exactly python3 verify.py. Use only read, write, and bash.")
    env = os.environ.copy()
    env["PATH"] = str(pathlib.Path.home() / ".opencode" / "bin") + os.pathsep + env.get("PATH", "")
    run = run_command(
        ["opencode", "run", "--model", f"ollama/{MODEL}", "--agent", "matrixflow",
         "--auto", "--format", "json", prompt],
        work, env, RESULTS / "opencode-session.jsonl",
    )
    return verify_result(harness, work, token, run)

def run_claude():
    harness = "claude-code"
    work, token = prepare_workspace(harness)
    env = os.environ.copy()
    env["ANTHROPIC_BASE_URL"] = OLLAMA
    env["ANTHROPIC_AUTH_TOKEN"] = "ollama"
    env["ANTHROPIC_API_KEY"] = ""
    env["PATH"] = os.pathsep.join([
        str(pathlib.Path.home() / ".local" / "bin"),
        str(pathlib.Path.home() / ".claude" / "bin"),
        env.get("PATH", ""),
    ])
    prompt = ("Read INPUT.txt. Create answer.json containing exactly two keys: token (copy the token from INPUT.txt) "
              "and product (a multiplied by b). Then run exactly python3 verify.py.")
    run = run_command(
        ["claude", "-p", prompt, "--model", MODEL, "--output-format", "stream-json",
         "--verbose", "--dangerously-skip-permissions"],
        work, env, RESULTS / "claude-session.jsonl",
    )
    return verify_result(harness, work, token, run)

def run_dsh():
    harness = "deepseek-harness"
    work, token = prepare_workspace(harness)
    prompt = ("Read INPUT.txt. Create answer.json containing exactly two keys: token (copy the token from INPUT.txt) "
              "and product (a multiplied by b). Then run exactly python3 verify.py. Use the workspace tools; "
              "do not merely describe commands.")
    env = os.environ.copy()
    run = run_command(
        ["dsh", "--profile", "headless", "--json", "--permission-mode", "workspace-write", prompt],
        work, env, RESULTS / "dsh-session.jsonl",
    )
    return verify_result(harness, work, token, run)

def verify_result(harness, work, token, run):
    verifier = subprocess.run(
        [sys.executable, "verify.py"], cwd=work, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
    ) if (work / "answer.json").exists() else None
    passed = verifier is not None and verifier.returncode == 0
    verification_text = verifier.stdout if verifier else "MISSING answer.json"
    (RESULTS / f"{harness}-verification.txt").write_text(verification_text)
    result = {
        "model": MODEL,
        "harness": harness,
        "harness_exit_code": run["exit_code"],
        "harness_wall_seconds": run["wall_seconds"],
        "task_passed": passed,
        "verification": verification_text,
        "answer_file_exists": (work / "answer.json").exists(),
        "expected_token_matches": token in (work / "answer.json").read_text() if (work / "answer.json").exists() else False,
    }
    (RESULTS / f"{harness}-summary.json").write_text(json.dumps(result, indent=2))
    return result

def main():
    direct = direct_benchmark()
    harness_results = []
    harness_results.append(run_opencode())
    harness_results.append(run_claude())
    harness_results.append(run_dsh())
    summary = {
        "model": MODEL,
        "direct_median_generation_tps": direct["median_generation_tps"],
        "native_tool_call_passed": direct["native_tool_call"]["passed"],
        "harness_results": harness_results,
        "qualified_harnesses": [item["harness"] for item in harness_results if item["task_passed"]],
    }
    (RESULTS / "model-summary.json").write_text(json.dumps(summary, indent=2))
    lines = [
        f"# {MODEL} CPU harness comparison",
        "",
        f"- Direct median generation: {direct['median_generation_tps']} tokens/s",
        f"- Native function call: {direct['native_tool_call']['passed']}",
        "",
        "| Harness | Task passed | Exit code | Wall seconds |",
        "|---|---:|---:|---:|",
    ]
    for item in harness_results:
        lines.append(f"| {item['harness']} | {item['task_passed']} | {item['harness_exit_code']} | {item['harness_wall_seconds']} |")
    (RESULTS / "model-summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as out:
        out.write("\n" + "\n".join(lines) + "\n")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
