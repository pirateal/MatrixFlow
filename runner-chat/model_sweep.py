#!/usr/bin/env python3
"""Repeatable 10-model CPU/tool-call sweep for a 4-thread, 16-GiB Ollama runner."""
import json, os, subprocess, time, urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:11434"
THREADS = 4
CTX = 4096
REPEATS = 3
MODELS = [
    "LiquidAI/lfm2.5-1.2b-instruct",
    "lfm2.5:8b",
    "granite4:tiny-h",
    "qwen3.5:0.8b",
    "qwen3.5:2b",
    "qwen3.5:4b",
    "qwen3.5:9b",
    "qwen3:4b",
    "gemma4:e4b-it-q4_K_M",
    "gemma4:12b-it-q4_K_M",
]
TOOL = {
    "type": "function",
    "function": {
        "name": "matrixflow_test_tool",
        "description": "Run a deterministic MatrixFlow benchmark operation. Use the exact operation and values requested.",
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": ["add", "multiply", "status"]},
                "value_a": {"type": "integer"},
                "value_b": {"type": "integer"},
                "note": {"type": "string"}
            },
            "required": ["operation", "value_a", "value_b", "note"],
            "additionalProperties": False
        }
    }
}
CASES = [
    ("add", 19, 23, "case-01", 42),
    ("multiply", 7, 6, "case-02", 42),
    ("add", 128, 256, "case-03", 384),
    ("multiply", 12, 12, "case-04", 144),
    ("add", -5, 18, "case-05", 13),
]
def post(path, payload, timeout=600):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())
def mem_gib():
    vals = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            vals[k] = int(v.strip().split()[0]) * 1024
    except Exception:
        pass
    return {k: round(v / 1024**3, 3) for k, v in vals.items() if k in ("MemTotal", "MemAvailable")}
def run_case(model, case, repeat):
    op, a, b, note, expected = case
    prompt = (f"Call matrixflow_test_tool exactly once. Set operation={op}, "
              f"value_a={a}, value_b={b}, note={note}. Do not answer in prose.")
    started = time.perf_counter()
    response = post("/api/chat", {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "tools": [TOOL],
        "stream": False,
        "keep_alive": -1,
        "think": False,
        "options": {"num_ctx": CTX, "num_thread": THREADS, "num_predict": 128}
    })
    elapsed = time.perf_counter() - started
    msg = response.get("message", {})
    calls = msg.get("tool_calls") or []
    call = calls[0] if calls else {}
    fn = call.get("function", {})
    args = fn.get("arguments", {})
    if isinstance(args, str):
        try: args = json.loads(args)
        except Exception: args = {}
    correct = (fn.get("name") == "matrixflow_test_tool"
        and args.get("operation") == op
        and args.get("value_a") == a
        and args.get("value_b") == b
        and args.get("note") == note)
    tool_result = None
    followup_ok = False
    if correct:
        result = a + b if op == "add" else a * b if op == "multiply" else "online"
        tool_result = {"result": result, "note": note}
        # Exercise the model's tool-result handoff, not just its initial function selection.
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls},
            {"role": "tool", "tool_name": "matrixflow_test_tool", "content": json.dumps(tool_result)}
        ]
        follow = post("/api/chat", {
            "model": model, "messages": messages, "stream": False, "keep_alive": -1,
            "think": False,
            "options": {"num_ctx": CTX, "num_thread": THREADS, "num_predict": 96}
        })
        follow_text = (follow.get("message", {}).get("content") or "").lower()
        followup_ok = str(expected).lower() in follow_text and note in follow_text
    n = response.get("eval_count", 0)
    ns = response.get("eval_duration", 0)
    pn = response.get("prompt_eval_count", 0)
    pns = response.get("prompt_eval_duration", 0)
    return {
        "repeat": repeat, "case": note, "expected": expected,
        "tool_call_correct": bool(correct), "tool_name": fn.get("name"),
        "arguments": args, "followup_ok": bool(followup_ok),
        "assistant_text": (msg.get("content") or "")[:500],
        "wall_seconds": round(elapsed, 3),
        "generated_tokens": n,
        "generation_tok_s": round(n / (ns / 1e9), 2) if ns else None,
        "prompt_tokens": pn,
        "prompt_tok_s": round(pn / (pns / 1e9), 2) if pns else None,
        "eval_duration_seconds": round(ns / 1e9, 3) if ns else None,
        "tool_result": tool_result,
    }
def benchmark(model):
    item = {"model": model, "threads": THREADS, "context": CTX, "repeats": REPEATS}
    before = mem_gib()
    t0 = time.perf_counter()
    pull = subprocess.run(["ollama", "pull", model], capture_output=True, text=True, timeout=1800)
    item["pull_seconds"] = round(time.perf_counter() - t0, 2)
    if pull.returncode:
        item["error"] = "ollama pull failed: " + (pull.stderr or pull.stdout)[-2000:]
        return item
    try:
        t0 = time.perf_counter()
        warm = post("/api/chat", {
            "model": model, "messages": [{"role": "user", "content": "Reply only OK."}],
            "stream": False, "keep_alive": -1, "think": False,
            "options": {"num_ctx": CTX, "num_thread": THREADS, "num_predict": 8}
        })
        item["warmup_seconds"] = round(time.perf_counter() - t0, 3)
        item["warmup_response"] = (warm.get("message", {}).get("content") or "")[:120]
        item["memory_before_gib"] = before
        item["memory_after_load_gib"] = mem_gib()
        attempts = []
        for repeat in range(1, REPEATS + 1):
            for case in CASES:
                try:
                    attempts.append(run_case(model, case, repeat))
                except Exception as exc:
                    attempts.append({"repeat": repeat, "case": case[3], "error": repr(exc),
                                     "tool_call_correct": False, "followup_ok": False})
        item["attempts"] = attempts
        valid = [x for x in attempts if not x.get("error")]
        tool_passes = sum(x.get("tool_call_correct", False) for x in attempts)
        roundtrip_passes = sum(x.get("followup_ok", False) for x in attempts)
        gen = [x["generation_tok_s"] for x in valid if x.get("generation_tok_s") is not None]
        prompt = [x["prompt_tok_s"] for x in valid if x.get("prompt_tok_s") is not None]
        walls = [x["wall_seconds"] for x in valid]
        item.update({
            "attempt_count": len(attempts),
            "tool_call_passes": tool_passes,
            "tool_call_rate": round(tool_passes / len(attempts), 3) if attempts else 0,
            "tool_roundtrip_passes": roundtrip_passes,
            "tool_roundtrip_rate": round(roundtrip_passes / len(attempts), 3) if attempts else 0,
            "mean_generation_tok_s": round(sum(gen) / len(gen), 2) if gen else None,
            "mean_prompt_tok_s": round(sum(prompt) / len(prompt), 2) if prompt else None,
            "mean_tool_request_wall_seconds": round(sum(walls) / len(walls), 3) if walls else None,
            "memory_after_tests_gib": mem_gib(),
        })
    except Exception as exc:
        item["error"] = repr(exc)
    finally:
        try:
            post("/api/generate", {"model": model, "prompt": "", "keep_alive": 0}, 30)
        except Exception:
            pass
        subprocess.run(["ollama", "rm", model], capture_output=True, text=True, timeout=180)
    return item
def main():
    out = Path("runner-inventory")
    out.mkdir(exist_ok=True)
    report = {"profile": {"threads": THREADS, "context": CTX, "memory_target_gib": 16,
        "execution": "CPU-only, sequential models, one model loaded at a time"},
        "method": "3 repeats x 5 exact structured tool-call cases per model; deterministic local mock tool results.",
        "models": []}
    for model in MODELS:
        print("=== MODEL " + model + " ===", flush=True)
        result = benchmark(model)
        report["models"].append(result)
        (out / "model-sweep-progress.json").write_text(json.dumps(report, indent=2))
        print(json.dumps({k:v for k,v in result.items() if k != "attempts"}, indent=2), flush=True)
    valid = [m for m in report["models"] if not m.get("error") and m.get("tool_call_passes", 0)]
    best = max(valid, key=lambda m: (m.get("tool_roundtrip_rate", 0),
        m.get("tool_call_rate", 0), m.get("mean_generation_tok_s") or 0)) if valid else None
    report["selection"] = {
        "model": best["model"] if best else None,
        "reason": "Highest tool-result round-trip rate, then structured tool-call rate, then mean generation throughput."
    }
    (out / "model-sweep.json").write_text(json.dumps(report, indent=2))
    lines = ["# MatrixFlow 10-model CPU / tool-calling sweep", "",
        "4 threads; 4096 context; 16-GiB target; CPU-only; one model loaded at a time.", "",
        "| Model | Tool calls | Tool round trips | Gen tok/s | Prompt tok/s | Mean request s |",
        "|---|---:|---:|---:|---:|---:|"]
    for m in report["models"]:
        lines.append("| {model} | {calls}/{total} | {roundtrips}/{total} | {gen} | {prompt} | {wall} |".format(
            model=m["model"], calls=m.get("tool_call_passes", 0), total=m.get("attempt_count", 0),
            roundtrips=m.get("tool_roundtrip_passes", 0), gen=m.get("mean_generation_tok_s", "—"),
            prompt=m.get("mean_prompt_tok_s", "—"), wall=m.get("mean_tool_request_wall_seconds", "—")))
    lines += ["", "## Selected model", "", str(report["selection"]["model"]), "",
        "Selection prioritizes complete tool-result round trips and reliable structured calls before speed.",
        "Full per-attempt outputs and errors are in model-sweep.json."]
    (out / "model-sweep.md").write_text("\n".join(lines) + "\n")
    if best:
        with open(os.environ["GITHUB_ENV"], "a") as f: f.write("MODEL=" + best["model"] + "\n")
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f: f.write("\n".join(lines) + "\n")
    print(json.dumps(report["selection"]), flush=True)
    if not best:
        raise SystemExit("No model passed at least one structured tool-call trial.")
if __name__ == "__main__":
    main()
