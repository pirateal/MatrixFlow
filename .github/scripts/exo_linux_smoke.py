import json
import statistics
import sys
import time
import requests

model_id, base = sys.argv[1], sys.argv[2]
session = requests.Session()
result = {"model": model_id, "base_url": base, "status": "FAIL"}

def request(method, path, payload=None, timeout=180, **kwargs):
    response = session.request(method, base + path, json=payload, timeout=timeout, **kwargs)
    if not response.ok:
        raise RuntimeError(f"{method} {path} HTTP {response.status_code}: {response.text[:3000]}")
    return response

def post_json(path, payload, timeout=180):
    return request("POST", path, payload, timeout).json()

def wait_ready():
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        remaining = max(1, int(deadline - time.monotonic()))
        with request("GET", "/instance/await", timeout=remaining + 30,
                     params={"model_id": model_id, "timeout_seconds": min(300, remaining)},
                     stream=True) as response:
            for line in response.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line[5:].strip())
                except Exception:
                    continue
                if event.get("type") == "ready":
                    return event.get("instance", {})
                if event.get("type") == "timeout":
                    break
    raise TimeoutError("Model did not become ready within 60 minutes")

def count_tokens(text):
    try:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        path = hf_hub_download(repo_id=model_id, filename="tokenizer.json")
        return len(Tokenizer.from_file(path).encode(text).ids), "huggingface_tokenizer"
    except Exception:
        return None, None

started = time.monotonic()
try:
    result["platform"] = request("GET", "/state").json()
    result["models_api"] = request("GET", "/v1/models").json()
    result["model_add"] = post_json("/models/add", {"model_id": model_id}, timeout=120)

    deadline = time.monotonic() + 300
    preview = None
    last_preview = None
    while time.monotonic() < deadline:
        last_preview = request("GET", "/instance/previews",
                               params={"model_id": model_id}).json()
        valid = [p for p in last_preview.get("previews", [])
                 if p.get("error") is None and p.get("instance")]
        if valid:
            preview = valid[0]
            break
        time.sleep(8)
    if preview is None:
        raise RuntimeError("No valid placement preview: " + json.dumps(last_preview)[:3000])

    result["placement"] = {
        "sharding": preview.get("sharding"),
        "instance_meta": preview.get("instance_meta"),
        "memory_delta_by_node": preview.get("memory_delta_by_node"),
        "nodes_used": len(preview.get("memory_delta_by_node") or {}),
    }
    result["instance_create"] = post_json("/instance", {"instance": preview["instance"]}, timeout=180)
    result["ready_instance"] = wait_ready()

    prompt = ("Explain in three concise engineering points how a CPU can run a small "
              "language model, and distinguish model loading from token generation.")
    measurements = []
    outputs = []
    for iteration in range(3):
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": 64,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        t0 = time.monotonic()
        first_token_time = None
        chunks = []
        usage = None
        # /instance/await confirms that the deployment exists; it does not mean
        # the backend has completed its model warm-up. EXO returns 503/model_not_ready
        # during this interval, so retry without counting warm-up as a failed inference.
        warmup_deadline = time.monotonic() + 1800
        while True:
            try:
                response_context = request(
                    "POST", "/v1/chat/completions", payload, timeout=1800, stream=True
                )
                break
            except RuntimeError as exc:
                if "HTTP 503" not in str(exc) or "model_not_ready" not in str(exc):
                    raise
                if time.monotonic() >= warmup_deadline:
                    raise TimeoutError("EXO model did not finish warm-up within 30 minutes") from exc
                time.sleep(5)
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
                # EXO's API can briefly reset a request while the CPU worker is
                # compiling kernels / warming the model. Confirm the API is back
                # before retrying; a persistent backend failure still times out.
                if time.monotonic() >= warmup_deadline:
                    raise TimeoutError("EXO API did not recover during model warm-up") from exc
                try:
                    request("GET", "/state", timeout=10)
                except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
                    time.sleep(5)
                else:
                    time.sleep(5)
        with response_context as response:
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
                        if first_token_time is None:
                            first_token_time = time.monotonic() - t0
                        chunks.append(piece)
        elapsed = time.monotonic() - t0
        output = "".join(chunks)
        if not output.strip():
            raise RuntimeError(f"Iteration {iteration + 1}: empty assistant response")
        tokens = (usage or {}).get("completion_tokens")
        token_source = "api_usage"
        if not isinstance(tokens, int) or tokens <= 0:
            tokens, token_source = count_tokens(output)
        if not tokens or elapsed <= 0:
            raise RuntimeError("Could not obtain a valid completion-token count")
        measurements.append({
            "iteration": iteration + 1,
            "completion_tokens": tokens,
            "token_count_source": token_source,
            "generation_seconds": round(elapsed, 4),
            "time_to_first_token_seconds": round(first_token_time, 4) if first_token_time is not None else None,
            "generation_tokens_per_second": round(tokens / elapsed, 4),
            "stream_chunks": len(chunks),
        })
        outputs.append(output)

    speeds = [m["generation_tokens_per_second"] for m in measurements]
    result.update({
        "status": "PASS",
        "output": outputs[-1],
        "measurements": measurements,
        "median_generation_tokens_per_second": round(statistics.median(speeds), 4),
        "mean_generation_tokens_per_second": round(statistics.mean(speeds), 4),
    })
except Exception as exc:
    result["error"] = f"{type(exc).__name__}: {exc}"
finally:
    result["total_seconds"] = round(time.monotonic() - started, 2)
    print(json.dumps(result, indent=2, sort_keys=True))
if result["status"] != "PASS":
    raise SystemExit(1)
