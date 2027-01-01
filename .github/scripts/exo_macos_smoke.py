import json
import statistics
import sys
import time
import requests

model_id, base = sys.argv[1], sys.argv[2]
session = requests.Session()
result = {"model": model_id, "base_url": base, "status": "FAIL"}
def get(path, **kwargs):
    response = session.get(base + path, timeout=kwargs.pop("timeout", 60), **kwargs)
    response.raise_for_status()
    return response
def post(path, payload, timeout=180):
    response = session.post(base + path, json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()

started = time.monotonic()
try:
    result["api_models"] = get("/v1/models").json()
    add = post("/models/add", {"model_id": model_id}, timeout=120)
    result["add_response"] = add

    deadline = time.monotonic() + 240
    preview = None
    last_preview = None
    while time.monotonic() < deadline:
        last_preview = get("/instance/previews", params={"model_id": model_id}).json()
        candidates = [item for item in last_preview.get("previews", [])
                      if item.get("error") is None and item.get("instance")]
        if candidates:
            preview = candidates[0]
            break
        time.sleep(8)
    if preview is None:
        raise RuntimeError("No valid EXO placement preview: " + json.dumps(last_preview)[:3000])

    result["placement"] = {
        "sharding": preview.get("sharding"),
        "instance_meta": preview.get("instance_meta"),
        "memory_delta_by_node": preview.get("memory_delta_by_node"),
        "nodes_used": len(preview.get("memory_delta_by_node") or {}),
    }
    result["create_response"] = post("/instance", {"instance": preview["instance"]}, timeout=180)

    # EXO currently constrains timeout_seconds to <=300. A 900-second query is HTTP 422.
    ready = False
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline and not ready:
        remaining = max(1, min(300, int(deadline - time.monotonic())))
        with session.get(base + "/instance/await",
                         params={"model_id": model_id, "timeout_seconds": remaining},
                         stream=True, timeout=(15, remaining + 30)) as response:
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line[5:].strip())
                except Exception:
                    continue
                if event.get("type") == "ready":
                    ready = True
                    result["ready_instance"] = event.get("instance", {})
                    break
                if event.get("type") == "timeout":
                    result["readiness_timeout_message"] = event.get("message")
                    break
    if not ready:
        raise TimeoutError("EXO model did not become ready within 900 seconds")

    prompt = "Explain in three short points how distributed computers can cooperate on an AI workload."
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 64,
        "stream": False,
        "use_prefix_cache": False,
    }

    # The EXO benchmark endpoint returns measured generation_tps and token counts.
    measurements = []
    outputs = []
    for iteration in range(3):
        t0 = time.monotonic()
        bench = post("/bench/chat/completions", payload, timeout=600)
        wall = time.monotonic() - t0
        stats = bench.get("generation_stats") or {}
        choice_list = bench.get("choices") or []
        output = ""
        if choice_list:
            output = (choice_list[0].get("message") or {}).get("content") or ""
        if not output:
            raise RuntimeError("EXO benchmark returned empty assistant output")
        tps = stats.get("generation_tps")
        token_count = stats.get("generation_tokens")
        if not isinstance(tps, (int, float)) or tps <= 0:
            raise RuntimeError("EXO benchmark did not return a valid generation_tps: " + json.dumps(stats))
        measurements.append({
            "iteration": iteration + 1,
            "generation_tokens": token_count,
            "generation_tokens_per_second": tps,
            "prompt_tokens": stats.get("prompt_tokens"),
            "prompt_tokens_per_second": stats.get("prompt_tps"),
            "wall_seconds": round(wall, 4),
        })
        outputs.append(output)

    speeds = [m["generation_tokens_per_second"] for m in measurements]
    result.update({
        "status": "PASS",
        "output": outputs[-1],
        "benchmark": "EXO /bench/chat/completions",
        "measurements": measurements,
        "median_generation_tokens_per_second": round(statistics.median(speeds), 4),
        "mean_generation_tokens_per_second": round(statistics.mean(speeds), 4),
        "nodes_used": result["placement"]["nodes_used"],
    })
except Exception as exc:
    result["error"] = f"{type(exc).__name__}: {exc}"
    result["status"] = "FAIL"
finally:
    result["total_seconds"] = round(time.monotonic() - started, 2)
    print(json.dumps(result, indent=2, sort_keys=True))
if result["status"] != "PASS":
    raise SystemExit(1)
