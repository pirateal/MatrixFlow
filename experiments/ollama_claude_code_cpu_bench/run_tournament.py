#!/usr/bin/env python3
"""Run matched CPU Ollama + Claude Code coding tasks and collect evidence."""
import json, os, pathlib, subprocess, sys, time, urllib.request, urllib.error

ROOT = pathlib.Path("model-results")
ROOT.mkdir(exist_ok=True)
MODELS = ["qwen2.5-coder:3b", "qwen3.5:4b", "qwen2.5-coder:7b"]
API = "http://127.0.0.1:11434"

TASKS = [
    {
        "id": "slugify",
        "prompt": """Create a small Python module slugify.py and test_slugify.py in this empty directory. Implement slugify(text): lowercase, trim, replace any run of non-ASCII-alphanumeric characters with one hyphen, and strip edge hyphens. Add at least 8 pytest tests covering spaces, punctuation, repeated separators, empty input, and Unicode. Run pytest and fix all failures. Do not use external packages except pytest.""",
        "validate": ["slugify.py", "test_slugify.py"],
        "test": "python -m pytest -q"
    },
    {
        "id": "csv_summary",
        "prompt": """Build a working Python CLI called csv_summary.py. It accepts an input CSV path and prints JSON with row_count, columns, and numeric column sums. Handle quoted CSV fields, empty files, missing values, and invalid paths with a useful error and nonzero exit. Add tests using only the Python standard library plus pytest. Include a small sample CSV and run the tests. Keep the implementation simple and deterministic.""",
        "validate": ["csv_summary.py", "test_csv_summary.py"],
        "test": "python -m pytest -q"
    },
    {
        "id": "bugfix",
        "prompt": """Inspect the supplied buggy.py and test_buggy.py. Find and fix the defect(s) in buggy.py without weakening or deleting tests. Add at least two useful edge-case tests. Run pytest until all tests pass. Explain the root cause briefly in FIX_NOTES.md.""",
        "validate": ["buggy.py", "test_buggy.py", "FIX_NOTES.md"],
        "test": "python -m pytest -q"
    }
]

def post(path, body, timeout=900):
    req = urllib.request.Request(API + path, data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def write_bugfix_fixture(d):
    (d/"buggy.py").write_text('''def average(values):\n    # BUG: integer division and empty input mishandling\n    return sum(values) // len(values)\n\ndef unique_preserving_order(items):\n    # BUG: loses order\n    return list(set(items))\n''')
    (d/"test_buggy.py").write_text('''import pytest\nfrom buggy import average, unique_preserving_order\n\ndef test_average_fraction(): assert average([1, 2]) == 1.5\ndef test_average_empty():\n    with pytest.raises(ValueError): average([])\ndef test_average_negative(): assert average([-2, -1]) == -1.5\ndef test_unique_order(): assert unique_preserving_order([3, 1, 3, 2]) == [3, 1, 2]\ndef test_unique_empty(): assert unique_preserving_order([]) == []\n''')

def main():
    inventory = {
        "platform": sys.platform, "python": sys.version,
        "cpu": subprocess.run(["bash","-lc","lscpu"],capture_output=True,text=True).stdout,
        "memory": subprocess.run(["bash","-lc","free -b"],capture_output=True,text=True).stdout,
        "gpu_probe": subprocess.run(["bash","-lc","command -v nvidia-smi && nvidia-smi || echo 'No NVIDIA GPU runtime present'"],capture_output=True,text=True).stdout
    }
    (ROOT/"hardware.json").write_text(json.dumps(inventory,indent=2))
    summary = {"models": [], "cpu_only": True}
    for model in MODELS:
        entry = {"model": model, "pull": "started", "tasks": []}
        summary["models"].append(entry)
        print("\n=== MODEL START: " + model + " ===", flush=True)
        (ROOT/"results.json").write_text(json.dumps(summary,indent=2))
        t0=time.perf_counter()
        pull = subprocess.run(["ollama","pull",model],capture_output=True,text=True,timeout=2400)
        entry["pull_seconds"]=round(time.perf_counter()-t0,2)
        entry["pull_exit_code"]=pull.returncode
        entry["pull_tail"]=(pull.stdout+"\n"+pull.stderr)[-2500:]
        print("MODEL PULL FINISHED: " + model + "; exit=" + str(pull.returncode) + "; seconds=" + str(entry["pull_seconds"]), flush=True)
        if pull.returncode:
            entry["status"]="model_pull_failed"
            (ROOT/"results.json").write_text(json.dumps(summary,indent=2))
            continue
        try:
            # Matched raw inference benchmark. Ollama reports token counts and nanosecond timings.
            t0=time.perf_counter()
            raw=post("/api/chat", {"model":model,"messages":[{"role":"user","content":"Write a Python function that returns the factorial of n, validates negative input, and explain its time complexity in one sentence."}],"stream":False,"options":{"num_ctx":8192,"num_predict":180,"num_gpu":0}})
            wall=time.perf_counter()-t0
            eval_count=raw.get("eval_count",0) or 0
            eval_ns=raw.get("eval_duration",0) or 0
            entry["raw_inference"]={
                "wall_seconds":round(wall,3),"prompt_tokens":raw.get("prompt_eval_count"),
                "completion_tokens":eval_count,"load_seconds":round((raw.get("load_duration",0) or 0)/1e9,3),
                "prompt_tokens_per_second":round((raw.get("prompt_eval_count",0) or 0)/((raw.get("prompt_eval_duration",0) or 1)/1e9),3),
                "generation_tokens_per_second":round(eval_count/(eval_ns/1e9),3) if eval_ns else None,
                "total_duration_seconds":round((raw.get("total_duration",0) or 0)/1e9,3)
            }
            print("RAW SPEED " + model + ": " + json.dumps(entry["raw_inference"]), flush=True)
        except Exception as e:
            entry["raw_inference_error"]=repr(e)
        for task in TASKS:
            print("TASK START: " + model + " / " + task["id"], flush=True)
            d=pathlib.Path("work")/model.replace(":","_")/task["id"]
            d.mkdir(parents=True,exist_ok=True)
            if task["id"]=="bugfix": write_bugfix_fixture(d)
            prompt=task["prompt"]+"\nWork only in the current directory. Do not access the network. Run the requested tests and leave all deliverables in this directory."
            t0=time.perf_counter()
            env=os.environ.copy()
            env.update({"ANTHROPIC_AUTH_TOKEN":"ollama","ANTHROPIC_API_KEY":"","ANTHROPIC_BASE_URL":API,"CUDA_VISIBLE_DEVICES":"","NO_COLOR":"1"})
            try:
                proc=subprocess.run(["claude","-p","--model",model,"--max-turns","8","--output-format","json","--dangerously-skip-permissions",prompt],cwd=d,env=env,capture_output=True,text=True,timeout=900)
                claude_timed_out=False
            except subprocess.TimeoutExpired as exc:
                proc=subprocess.CompletedProcess(args=["claude"],returncode=124,stdout=exc.stdout or "",stderr=(exc.stderr or "")+"\\nClaude Code task timed out after 900 seconds")
                claude_timed_out=True
            elapsed=time.perf_counter()-t0
            (d/"claude_stdout.json").write_text(proc.stdout)
            (d/"claude_stderr.txt").write_text(proc.stderr[-12000:])
            files={f: (d/f).is_file() for f in task["validate"]}
            test=subprocess.run(["bash","-lc",task["test"]],cwd=d,capture_output=True,text=True,timeout=180)
            result={
                "task":task["id"],"elapsed_seconds":round(elapsed,2),"claude_exit_code":proc.returncode,"claude_timed_out":claude_timed_out,
                "required_files":files,"required_files_pass":all(files.values()),
                "test_exit_code":test.returncode,"test_pass":test.returncode==0,
                "test_stdout":test.stdout[-6000:],"test_stderr":test.stderr[-6000:],
                "stdout_tail":proc.stdout[-5000:],"stderr_tail":proc.stderr[-3000:]
            }
            try:
                parsed=json.loads(proc.stdout)
                result["claude_usage"]=parsed.get("usage") or parsed.get("total_usage")
                result["claude_result_text"]=parsed.get("result","")[-4000:]
                result["num_turns"]=parsed.get("num_turns")
                result["is_error"]=parsed.get("is_error")
            except Exception:
                result["claude_json_parse"]="failed_or_non_json"
            entry["tasks"].append(result)
            (ROOT/"results.json").write_text(json.dumps(summary,indent=2))
            print("TASK FINISHED: " + model + " / " + task["id"] + " pass=" + str(result["test_pass"] and result["required_files_pass"]) + " elapsed=" + str(round(elapsed,1)) + "s", flush=True)
        entry["tasks_passed"]=sum(x["test_pass"] and x["required_files_pass"] for x in entry["tasks"])
        entry["status"]="completed"
        (ROOT/"results.json").write_text(json.dumps(summary,indent=2))
        print("=== MODEL FINISHED: " + model + "; passed=" + str(entry["tasks_passed"]) + "/3 ===", flush=True)
        subprocess.run(["ollama","stop",model],capture_output=True)
        subprocess.run(["ollama","rm",model],capture_output=True)
    (ROOT/"results.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    # The benchmark itself completes even if a model fails; CI is red only if no model can complete any task.
    if not any(m.get("tasks_passed",0)>0 for m in summary["models"]):
        return 2
    return 0

if __name__=="__main__":
    raise SystemExit(main())
