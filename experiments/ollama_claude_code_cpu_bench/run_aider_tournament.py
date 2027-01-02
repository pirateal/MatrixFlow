#!/usr/bin/env python3
"""CPU-only Ollama + Aider coding-agent tournament."""
import json, os, pathlib, subprocess, sys, time, urllib.request

ROOT = pathlib.Path("aider-results")
ROOT.mkdir(exist_ok=True)
API = "http://127.0.0.1:11434"
MODELS = ["qwen2.5-coder:3b", "qwen3.5:4b", "qwen2.5-coder:7b"]
TASKS = [
    {
        "id": "slugify",
        "prompt": """Implement slugify(text) in slugify.py. Lowercase; trim; replace every run of non-ASCII-alphanumeric characters with one hyphen; strip edge hyphens. Create at least 8 pytest tests in test_slugify.py, including spaces, punctuation, repeated separators, empty input and Unicode. Do not use dependencies except pytest. Run pytest and fix all failures.""",
        "files": ["slugify.py", "test_slugify.py"],
        "required": ["slugify.py", "test_slugify.py"],
    },
    {
        "id": "csv_summary",
        "prompt": """Implement csv_summary.py as a CLI taking a CSV file path and printing JSON with row_count, columns, and numeric column sums. Use Python csv/json only. Handle quoted fields, empty files, missing values, and invalid paths with a useful error and nonzero exit. Create test_csv_summary.py with pytest tests and sample.csv. Run pytest and fix failures.""",
        "files": ["csv_summary.py", "test_csv_summary.py", "sample.csv"],
        "required": ["csv_summary.py", "test_csv_summary.py", "sample.csv"],
    },
    {
        "id": "bugfix",
        "prompt": """Fix buggy.py without weakening or deleting existing tests. average must return a true arithmetic mean and raise ValueError on empty input. unique_preserving_order must retain first-seen order. Add at least two useful edge-case tests to test_buggy.py. Write the root cause and fix in FIX_NOTES.md. Run pytest until everything passes.""",
        "files": ["buggy.py", "test_buggy.py", "FIX_NOTES.md"],
        "required": ["buggy.py", "test_buggy.py", "FIX_NOTES.md"],
    },
]

def api_chat(model, messages, tools=None, timeout=600):
    body = {"model": model, "messages": messages, "stream": False,
            "options": {"num_ctx": 16384, "num_predict": 512, "num_gpu": 0}}
    if tools is not None:
        body["tools"] = tools
    req = urllib.request.Request(API + "/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())

def write_fixture(d):
    (d/"buggy.py").write_text(
        "def average(values):\n    return sum(values) // len(values)\n\n"
        "def unique_preserving_order(items):\n    return list(set(items))\n")
    (d/"test_buggy.py").write_text(
        "import pytest\nfrom buggy import average, unique_preserving_order\n"
        "def test_average_fraction(): assert average([1, 2]) == 1.5\n"
        "def test_average_empty():\n    with pytest.raises(ValueError): average([])\n"
        "def test_average_negative(): assert average([-2, -1]) == -1.5\n"
        "def test_unique_order(): assert unique_preserving_order([3, 1, 3, 2]) == [3, 1, 2]\n"
        "def test_unique_empty(): assert unique_preserving_order([]) == []\n")
    (d/"FIX_NOTES.md").write_text("")

def native_tool_probe(model):
    """Check whether Ollama exposes actual structured tool calls for this model."""
    tools = [{"type":"function","function":{
        "name":"write_file","description":"Write text to a file in the current task directory.",
        "parameters":{"type":"object","required":["path","content"],"properties":{
            "path":{"type":"string"},"content":{"type":"string"}}}}}]
    t0=time.perf_counter()
    try:
        r=api_chat(model,[{"role":"user","content":
            "Use the write_file tool exactly once to create probe.txt containing the text TOOL_CALL_OK. Do not merely describe the call."}],tools,timeout=240)
        calls=(r.get("message") or {}).get("tool_calls") or []
        return {"seconds":round(time.perf_counter()-t0,2),"tool_call_count":len(calls),
                "tool_calls":calls,"content":(r.get("message") or {}).get("content","")[:1000],
                "structured_tool_call":bool(calls)}
    except Exception as e:
        return {"error":repr(e),"structured_tool_call":False}

def main():
    inventory = {
        "platform":sys.platform,"python":sys.version,
        "cpu":subprocess.run(["lscpu"],capture_output=True,text=True).stdout,
        "memory":subprocess.run(["free","-b"],capture_output=True,text=True).stdout,
        "gpu_probe":subprocess.run(["bash","-lc","command -v nvidia-smi && nvidia-smi || echo 'No NVIDIA GPU runtime present'"],capture_output=True,text=True).stdout,
        "aider_version":subprocess.run(["aider","--version"],capture_output=True,text=True).stdout.strip()
    }
    (ROOT/"hardware.json").write_text(json.dumps(inventory,indent=2))
    summary={"cpu_only":True,"harness":"Aider (ollama_chat provider)","models":[]}
    for model in MODELS:
        entry={"model":model,"tasks":[]}
        summary["models"].append(entry)
        print("\n=== MODEL START "+model+" ===",flush=True)
        (ROOT/"results.json").write_text(json.dumps(summary,indent=2))
        p0=time.perf_counter()
        pull=subprocess.run(["ollama","pull",model],capture_output=True,text=True,timeout=2400)
        entry["pull_seconds"]=round(time.perf_counter()-p0,2)
        entry["pull_exit_code"]=pull.returncode
        entry["pull_log"]=(pull.stdout+"\n"+pull.stderr)[-2000:]
        if pull.returncode:
            entry["status"]="pull_failed"
            (ROOT/"results.json").write_text(json.dumps(summary,indent=2))
            continue
        try:
            raw=api_chat(model,[{"role":"user","content":
                "Return a Python factorial function with negative-input validation."}],timeout=300)
            msg=raw.get("message",{})
            pc=raw.get("prompt_eval_count",0) or 0
            ec=raw.get("eval_count",0) or 0
            pd=raw.get("prompt_eval_duration",0) or 0
            ed=raw.get("eval_duration",0) or 0
            entry["raw_inference"]={"prompt_tokens":pc,"completion_tokens":ec,
                "prompt_tokens_per_second":round(pc/(pd/1e9),3) if pd else None,
                "generation_tokens_per_second":round(ec/(ed/1e9),3) if ed else None,
                "wall_seconds":round((raw.get("total_duration",0) or 0)/1e9,3),
                "response":msg.get("content","")[:500]}
        except Exception as e:
            entry["raw_inference_error"]=repr(e)
        entry["native_tool_probe"]=native_tool_probe(model)
        print("TOOL PROBE "+model+": "+json.dumps(entry["native_tool_probe"]),flush=True)

        for task in TASKS:
            d=pathlib.Path("aider-work")/model.replace(":","_")/task["id"]
            d.mkdir(parents=True,exist_ok=True)
            if task["id"]=="bugfix": write_fixture(d)
            else:
                for f in task["files"]:
                    (d/f).touch(exist_ok=True)
            prompt=d/"task_prompt.txt"
            prompt.write_text(task["prompt"]+"\nWork only in this directory. Do not access the network.")
            env=os.environ.copy()
            env.update({"OLLAMA_API_BASE":API,"OLLAMA_API_KEY":"ollama",
                        "OLLAMA_CONTEXT_LENGTH":"16384","CUDA_VISIBLE_DEVICES":"",
                        "AIDER_CHECK_UPDATE":"false","AIDER_ANALYTICS":"false",
                        "AIDER_MODEL":"ollama_chat/"+model})
            cmd=["aider","--model","ollama_chat/"+model,"--edit-format","diff",
                 "--yes","--no-auto-commits","--no-git","--no-check-update",
                 "--no-show-model-warnings","--map-tokens","0",
                 "--message-file","task_prompt.txt"]
            for f in task["files"]:
                cmd.extend(["--file",f])
            print("TASK START "+model+" / "+task["id"],flush=True)
            t0=time.perf_counter()
            try:
                proc=subprocess.run(cmd,cwd=d,env=env,capture_output=True,text=True,timeout=900)
                timed_out=False
            except subprocess.TimeoutExpired as e:
                proc=subprocess.CompletedProcess(cmd,124,e.stdout or "",e.stderr or "")
                timed_out=True
            elapsed=round(time.perf_counter()-t0,2)
            (d/"aider_stdout.log").write_text(proc.stdout or "")
            (d/"aider_stderr.log").write_text(proc.stderr or "")
            files={f:(d/f).is_file() and (d/f).stat().st_size>0 for f in task["required"]}
            test=subprocess.run([sys.executable,"-m","pytest","-q"],cwd=d,capture_output=True,text=True,timeout=180)
            result={"task":task["id"],"elapsed_seconds":elapsed,"aider_exit_code":proc.returncode,
                    "timed_out":timed_out,"required_files":files,"required_files_pass":all(files.values()),
                    "pytest_exit_code":test.returncode,"pytest_pass":test.returncode==0,
                    "pytest_stdout":test.stdout[-5000:],"pytest_stderr":test.stderr[-3000:],
                    "stdout_tail":(proc.stdout or "")[-5000:],"stderr_tail":(proc.stderr or "")[-3000:]}
            entry["tasks"].append(result)
            entry["tasks_passed"]=sum(x["pytest_pass"] and x["required_files_pass"] for x in entry["tasks"])
            entry["status"]="running"
            (ROOT/"results.json").write_text(json.dumps(summary,indent=2))
            print("TASK FINISHED "+model+" / "+task["id"]+" pass="+str(result["pytest_pass"] and result["required_files_pass"])+" elapsed="+str(elapsed)+"s",flush=True)
        entry["status"]="completed"
        (ROOT/"results.json").write_text(json.dumps(summary,indent=2))
        subprocess.run(["ollama","stop",model],capture_output=True)
        subprocess.run(["ollama","rm",model],capture_output=True)
        print("=== MODEL FINISHED "+model+" passed="+str(entry.get("tasks_passed",0))+"/3 ===",flush=True)
    (ROOT/"results.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
