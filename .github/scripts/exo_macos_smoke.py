import json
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
    add = post("/models/add", {"model_id": model_id}, timeout=120)
    result["add_response"] = add

    deadline = time.monotonic() + 240
    preview = None
    last_preview = None
    while time.monotonic() < deadline:
        response = get("/instance/previews", params={"model_id": model_id})
        last_preview = response.json()
        candidates = [
            item for item in last_preview.get("previews", [])
            if item.get("error") is None and item.get("instance")
        ]
        if candidates:
            preview = candidates[0]
            break
        time.sleep(8)
    if preview is None:
        raise RuntimeError("No valid local EXO placement preview: " + json.dumps(last_preview)[:3000])

    result["placement"] = {
        "sharding": preview.get("sharding"),
        "instance_meta": preview.get("instance_meta"),
        "memory_delta_by_node": preview.get("memory_delta_by_node"),
        "nodes_used": len(preview.get("memory_delta_by_node", {})),
    }
    created = post("/instance", {"instance": preview["instance"]}, timeout=180)
    result["create_response"] = created

    ready_url = base + "/instance/await"
    ready = False
    with session.get(
        ready_url,
        params={"model_id": model_id, "timeout_seconds": 900},
        stream=True,
        timeout=(15, 930),
    ) as response:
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
                break
            if event.get("type") == "timeout":
                raise TimeoutError("EXO model startup timed out")
    if not ready:
        raise RuntimeError("EXO readiness stream closed before ready")

    prompt = "Explain in three short points how distributed computers can cooperate on an AI workload."
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 48,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.monotonic()
    first_token = None
    pieces = []
    usage = None
    with session.post(
        base + "/v1/chat/completions",
        json=payload,
        stream=True,
        timeout=(20, 600),
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if raw == "[DONE]":
                break
            try:
                event = json.loads(raw)
            except Exception:
                continue
            if event.get("usage"):
                usage = event["usage"]
            choices = event.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if first_token is None:
                        first_token = time.monotonic()
                    pieces.append(piece)

    elapsed = time.monotonic() - t0
    output = "".join(pieces)
    tokens = (usage or {}).get("completion_tokens")
    result.update({
        "status": "PASS" if output else "FAIL_EMPTY_OUTPUT",
        "output": output,
        "completion_tokens": tokens,
        "generation_seconds": round(elapsed, 4),
        "time_to_first_token_seconds": round(first_token - t0, 4) if first_token else None,
        "tokens_per_second": round(tokens / elapsed, 4) if isinstance(tokens, int) and elapsed else None,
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
