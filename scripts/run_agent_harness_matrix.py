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
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "matrixflow-agent")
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

def run_command(command, cwd, env, log_path, timeout=300):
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
        except FileNotFoundError as exc:
            log.write(f"COMMAND_NOT_FOUND: {exc}\n")
            code = 127
    return {"exit_code": code, "wall_seconds": round(time.time() - started, 3)}

def read_log(path):
    try:
        return pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""

def extract_session_id(path, keys):
    for line in read_log(path).splitlines():
        try:
            event = json.loads(line)
        except Exception:
            continue
        for key in keys:
            if event.get(key):
                return str(event[key])
        part = event.get("part") or {}
        for key in keys:
            if part.get(key):
                return str(part[key])
    return None

def direct_benchmark():
    post("/api/chat", {
        "model": MODEL_ALIAS,
        "messages": [{"role": "user", "content": "Reply READY"}],
        "stream": False,
        "options": {"num_predict": 16},
    })
    samples = []
    for _ in range(2):
        started = time.time()
        out = post("/api/chat", {
            "model": MODEL_ALIAS,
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
            "wall_seconds": round(time.time() - started, 3),
        })
    tool = post("/api/chat", {
        "model": MODEL_ALIAS,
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
        "model_alias": MODEL_ALIAS,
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
    (RESULTS / f"{harness}-expected-token.txt").write_text(token)
    return work, token

def verify_result(harness, work, token, run):
    verifier = subprocess.run(
        [sys.executable, "verify.py"], cwd=work, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
    ) if (work / "answer.json").exists() else None
    passed = verifier is not None and verifier.returncode == 0
    verification = verifier.stdout if verifier else "MISSING answer.json"
    (RESULTS / f"{harness}-verification.txt").write_text(verification)
    result = {
        "model": MODEL,
        "model_alias": MODEL_ALIAS,
        "harness": harness,
        "harness_exit_code": run["exit_code"],
        "harness_wall_seconds": run["wall_seconds"],
        "task_passed": passed,
        "session_id": None,
        "session_resume_passed": False,
        "verification": verification,
        "answer_file_exists": (work / "answer.json").exists(),
    }
    return result

def remove_task_files(work):
    for name in ("INPUT.txt", "answer.json"):
        try:
            (work / name).unlink()
        except FileNotFoundError:
            pass

def run_opencode():
    harness = "opencode"
    work, token = prepare_workspace(harness)
    config = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"ollama/{MODEL_ALIAS}",
        "provider": {
            "ollama": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Ollama",
                "options": {"baseURL": OLLAMA + "/v1"},
                "models": {
                    MODEL_ALIAS: {"name": MODEL_ALIAS, "tool_call": True,
                                  "limit": {"context": 16384, "output": 4096}}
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
            "bash": {"*": "deny", "python3 *": "allow"},
        },
        "agents": {
            "matrixflow": {
                "mode": "primary",
                "description": "Minimal file and shell task agent",
                "system": "You MUST perform the task with tools. First use read on INPUT.txt. Then use write to create answer.json. Then use bash to run python3 verify.py. Do not print JSON as a substitute for writing the file. Use no subagents or web tools.",
                "steps": 8,
                "tools": {"bash": True, "read": True, "write": True, "edit": True,
                          "glob": False, "grep": False, "task": False,
                          "todowrite": False, "webfetch": False, "skill": False},
                "permissions": [
                    {"action": "*", "resource": "*", "effect": "deny"},
                    {"action": "read", "resource": "INPUT.txt", "effect": "allow"},
                    {"action": "edit", "resource": "answer.json", "effect": "allow"},
                    {"action": "shell", "resource": "python3 *", "effect": "allow"},
                ],
            }
        },
    }
    (work / "opencode.json").write_text(json.dumps(config, indent=2))
    prompt = ("Read INPUT.txt with the read tool. Use the write tool to create answer.json with exactly "
              "two keys: token (the copied token) and product (a multiplied by b). Then use the bash "
              "tool to run python3 verify.py. Do not merely print the JSON.")
    env = os.environ.copy()
    env["PATH"] = str(pathlib.Path.home() / ".opencode" / "bin") + os.pathsep + env.get("PATH", "")
    log = RESULTS / "opencode-session.jsonl"
    run = run_command(
        ["opencode", "run", "--model", f"ollama/{MODEL_ALIAS}", "--agent", "matrixflow",
         "--auto", "--format", "json", prompt],
        work, env, log, timeout=300,
    )
    result = verify_result(harness, work, token, run)
    sid = extract_session_id(log, ["sessionID", "sessionId", "session_id"])
    result["session_id"] = sid
    if result["task_passed"] and sid:
        remove_task_files(work)
        resume_log = RESULTS / "opencode-resume.jsonl"
        resume = run_command(
            ["opencode", "run", "--session", sid, "--model", f"ollama/{MODEL_ALIAS}",
             "--agent", "matrixflow", "--auto", "--format", "json",
             "Return the exact token from the previous task. Do not read files or use tools."],
            work, env, resume_log, timeout=180,
        )
        result["session_resume_passed"] = resume["exit_code"] == 0 and token in read_log(resume_log)
        result["session_resume_exit_code"] = resume["exit_code"]
    (RESULTS / f"{harness}-summary.json").write_text(json.dumps(result, indent=2))
    return result

def run_claude():
    harness = "claude-code"
    work, token = prepare_workspace(harness)
    env = os.environ.copy()
    env["ANTHROPIC_BASE_URL"] = OLLAMA
    env["ANTHROPIC_AUTH_TOKEN"] = "ollama"
    env["ANTHROPIC_API_KEY"] = "sk-local"
    env["ANTHROPIC_MODEL"] = "claude-haiku-4-5"
    env["ANTHROPIC_SMALL_FAST_MODEL"] = "claude-haiku-4-5-20251001"
    env["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"] = "1"
    env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = "8192"
    env["PATH"] = os.pathsep.join([
        str(pathlib.Path.home() / ".local" / "bin"),
        str(pathlib.Path.home() / ".claude" / "bin"),
        env.get("PATH", ""),
    ])
    prompt = ("Read INPUT.txt. Use the file-writing tool to create answer.json with exactly two keys: "
              "token (copy the token) and product (a multiplied by b). Then run python3 verify.py "
              "using the terminal tool. Do not just describe the JSON.")
    log = RESULTS / "claude-session.jsonl"
    run = run_command(
        ["claude", "-p", prompt, "--model", "claude-haiku-4-5", "--output-format", "stream-json",
         "--verbose", "--dangerously-skip-permissions"],
        work, env, log, timeout=300,
    )
    result = verify_result(harness, work, token, run)
    sid = extract_session_id(log, ["session_id", "sessionId"])
    result["session_id"] = sid
    if result["task_passed"] and sid:
        remove_task_files(work)
        resume_log = RESULTS / "claude-resume.jsonl"
        resume = run_command(
            ["claude", "--resume", sid, "-p",
             "Return the exact token from the previous task. Do not read files or use tools.",
             "--model", "claude-haiku-4-5", "--output-format", "stream-json",
             "--verbose", "--dangerously-skip-permissions"],
            work, env, resume_log, timeout=180,
        )
        result["session_resume_passed"] = resume["exit_code"] == 0 and token in read_log(resume_log)
        result["session_resume_exit_code"] = resume["exit_code"]
    (RESULTS / f"{harness}-summary.json").write_text(json.dumps(result, indent=2))
    return result

def run_dsh():
    harness = "deepseek-harness"
    work, token = prepare_workspace(harness)
    env = os.environ.copy()
    env["DSH_HOME"] = str(pathlib.Path.home() / ".dsh")
    env["OLLAMA_LAUNCH_DSH_API_KEY"] = "ollama"
    patch = str(pathlib.Path.home() / ".ollama" / "launch" / "dsh" / "ollama.cordis.yml")
    prompt = ("Read INPUT.txt. Use run_code to create answer.json with exactly two keys: token "
              "(copy the token) and product (a multiplied by b). Execute python3 verify.py. "
              "Do not merely describe the commands.")
    log = RESULTS / "dsh-session.jsonl"
    run = run_command(
        ["dsh", "--profile", "headless", "--patch", patch, "--json",
         "--permission-mode", "workspace-write", prompt],
        work, env, log, timeout=300,
    )
    result = verify_result(harness, work, token, run)
    sid = extract_session_id(log, ["sessionId", "sessionID", "session_id"])
    result["session_id"] = sid
    if result["task_passed"] and sid:
        remove_task_files(work)
        resume_log = RESULTS / "dsh-resume.jsonl"
        resume = run_command(
            ["dsh", "--profile", "headless", "--patch", patch, "--json",
             "--session-id", sid, "--permission-mode", "workspace-write",
             "Return the exact token from the previous task. Do not read files or use tools."],
            work, env, resume_log, timeout=180,
        )
        result["session_resume_passed"] = resume["exit_code"] == 0 and token in read_log(resume_log)
        result["session_resume_exit_code"] = resume["exit_code"]
    (RESULTS / f"{harness}-summary.json").write_text(json.dumps(result, indent=2))
    return result

def main():
    direct = direct_benchmark()
    results = [run_opencode(), run_claude(), run_dsh()]
    summary = {
        "model": MODEL,
        "model_alias": MODEL_ALIAS,
        "direct_median_generation_tps": direct["median_generation_tps"],
        "native_tool_call_passed": direct["native_tool_call"]["passed"],
        "harness_results": results,
        "qualified_harnesses": [r["harness"] for r in results if r["task_passed"]],
        "persistent_harnesses": [r["harness"] for r in results if r["task_passed"] and r["session_resume_passed"]],
    }
    (RESULTS / "model-summary.json").write_text(json.dumps(summary, indent=2))
    lines = [
        f"# {MODEL} CPU harness qualification",
        "",
        f"- Direct median generation: {direct['median_generation_tps']} tokens/s",
        f"- Native function call: {direct['native_tool_call']['passed']}",
        "",
        "| Harness | Task passed | Session resume passed | Wall seconds |",
        "|---|---:|---:|---:|",
    ]
    for r in results:
        lines.append(f"| {r['harness']} | {r['task_passed']} | {r['session_resume_passed']} | {r['harness_wall_seconds']} |")
    (RESULTS / "model-summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as out:
        out.write("\n" + "\n".join(lines) + "\n")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
