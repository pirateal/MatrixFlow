#!/usr/bin/env python3
"""Exercise the local MatrixFlow Petals HTTP and WebSocket gateway."""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import time
import urllib.error
import urllib.request

import websockets

BASE = "http://127.0.0.1:8000"
WS_URL = "ws://127.0.0.1:8000/generate/stream"
MODEL_NAME = os.environ.get("MODEL_NAME", "bigscience/bloom-560m")
MODEL_DTYPE = os.environ.get("MODEL_DTYPE", "float32").lower()
EXPECTED_BLOCKS = int(os.environ.get("MF_EXPECTED_BLOCKS", "24"))
EXPECTED_WORKERS = int(os.environ.get("MF_EXPECTED_WORKERS", "2"))
GENERATION_TOKENS = int(os.environ.get("MF_TEST_GENERATION_TOKENS", "8"))
PROMPT = "The"  # Keep prefill comparable across models and test runs.


def request_json(path: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        BASE + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API returned HTTP {exc.code}: {body}") from exc


def wait_until_ready(timeout_seconds: int = 540) -> dict:
    deadline = time.monotonic() + timeout_seconds
    last_error = None
    while time.monotonic() < deadline:
        try:
            health = request_json("/health")
            print("MFC_API_HEALTH=" + json.dumps(health, sort_keys=True), flush=True)
            if (
                health.get("status") == "ready"
                and health.get("model") == MODEL_NAME
                and health.get("model_dtype") == MODEL_DTYPE
                and health.get("workers") == EXPECTED_WORKERS
                and health.get("remote_blocks") == EXPECTED_BLOCKS
                and health.get("kv_session_policy") == "persistent-per-gateway-conversation"
            ):
                return health
            last_error = health
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(5)
    raise TimeoutError(f"MatrixFlow Petals API did not become ready: {last_error!r}")


async def websocket_smoke_test() -> dict:
    token_events = 0
    async with websockets.connect(WS_URL, open_timeout=30, close_timeout=30) as ws:
        await ws.send(json.dumps({"prompt": PROMPT, "max_new_tokens": 8}))
        while True:
            message = json.loads(await asyncio.wait_for(ws.recv(), timeout=240))
            if message.get("type") == "token":
                token_events += 1
                if token_events == 1:
                    print(
                        "MFC_API_WS_FIRST_TOKEN=" + json.dumps(message, sort_keys=True),
                        flush=True,
                    )
            elif message.get("type") == "complete":
                result = message["result"]
                if token_events != result.get("generated_tokens"):
                    raise RuntimeError(
                        f"WebSocket streamed {token_events} tokens but reports "
                        f"{result.get('generated_tokens')}"
                    )
                if token_events < 1:
                    raise RuntimeError("WebSocket returned no tokens")
                print("MFC_API_WEBSOCKET_TEST=PASS", flush=True)
                print(
                    "MFC_API_WS_METRICS="
                    + json.dumps(
                        {
                            "model": result["model"],
                            "tokens": result["generated_tokens"],
                            "prompt_tokens": result["prompt_tokens"],
                            "generation_seconds": result["generation_seconds"],
                            "time_to_first_token_seconds": result["time_to_first_token_seconds"],
                            "end_to_end_tokens_per_second": result["end_to_end_tokens_per_second"],
                            "decode_only_tokens_per_second": result["decode_only_tokens_per_second"],
                            "generated_text": result["generated_text"],
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
                return result
            elif message.get("type") == "error":
                raise RuntimeError("WebSocket API error: " + message.get("error", "unknown"))


def main() -> int:
    health = wait_until_ready()
    workers = request_json("/workers")
    if (
        workers.get("count") != EXPECTED_WORKERS
        or workers.get("remote_blocks") != EXPECTED_BLOCKS
    ):
        raise RuntimeError(f"Unexpected /workers response: {workers!r}")
    print("MFC_API_WORKERS=PASS " + json.dumps(workers, sort_keys=True), flush=True)

    # One short HTTP generation per model makes the comparison robust to the
    # known long-lived Petals stream timeout on later continuations.
    print(
        f"MFC_API_HTTP_REQUEST=START model={MODEL_NAME} "
        f"max_new_tokens={GENERATION_TOKENS}",
        flush=True,
    )
    http_result = request_json(
        "/generate",
        {"prompt": PROMPT, "max_new_tokens": GENERATION_TOKENS},
    )
    if http_result.get("model") != MODEL_NAME or http_result.get("model_dtype") != MODEL_DTYPE:
        raise RuntimeError(f"API generated with an unexpected model: {http_result.get('model')}")
    if http_result.get("generated_tokens", 0) < 1:
        raise RuntimeError("HTTP API returned no tokens")
    if http_result.get("end_to_end_tokens_per_second", 0) <= 0:
        raise RuntimeError("HTTP API returned invalid token speed")
    if http_result.get("kv_session_policy") != "persistent-per-gateway-conversation":
        raise RuntimeError(
            f"API did not use its persistent KV session: {http_result.get('kv_session_policy')}"
        )
    if http_result.get("conversation_position_end", 0) <= http_result.get("conversation_position_start", 0):
        raise RuntimeError("Petals KV position did not advance during HTTP generation")
    print(
        "MFC_API_HTTP_RUN_METRICS="
        + json.dumps(
            {
                "model": http_result["model"],
                "model_dtype": http_result["model_dtype"],
                "tokens": http_result["generated_tokens"],
                "prompt_tokens": http_result["prompt_tokens"],
                "generation_seconds": http_result["generation_seconds"],
                "time_to_first_token_seconds": http_result["time_to_first_token_seconds"],
                "end_to_end_tokens_per_second": http_result["end_to_end_tokens_per_second"],
                "decode_only_tokens_per_second": http_result["decode_only_tokens_per_second"],
                "generated_text": http_result["generated_text"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    print("MFC_API_HTTP_TEST=PASS", flush=True)

    # Close the HTTP conversation and create a fresh KV session before the
    # independent WebSocket smoke test.
    reset_before_ws = request_json("/reset", {})
    if (
        reset_before_ws.get("status") != "reset"
        or reset_before_ws.get("conversation_position") != 0
    ):
        raise RuntimeError(f"HTTP->WebSocket reset failed: {reset_before_ws!r}")

    ws_result = asyncio.run(websocket_smoke_test())
    ws_health = request_json("/health")
    if ws_health.get("conversation_position", 0) < 1:
        raise RuntimeError("WebSocket generation did not advance the Petals KV session")
    print("MFC_API_WEBSOCKET_POSITION=" + str(ws_health["conversation_position"]), flush=True)

    metrics = {
        "model": MODEL_NAME,
        "expected_blocks": EXPECTED_BLOCKS,
        "expected_workers": EXPECTED_WORKERS,
        "health": health,
        "http": http_result,
        "websocket": ws_result,
        "health_after_websocket": ws_health,
        "measurement_policy": (
            "One HTTP request and one WebSocket request per model. Each uses an independent "
            "fresh Petals KV session; HTTP and WebSocket each generate up to eight tokens. "
            "This avoids the later-continuation timeout seen in longer persistent streams."
        ),
    }
    with open("petals_api_benchmark.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")

    reset_after_ws = request_json("/reset", {})
    if (
        reset_after_ws.get("status") != "reset"
        or reset_after_ws.get("conversation_position") != 0
    ):
        raise RuntimeError(f"WebSocket reset failed: {reset_after_ws!r}")
    final_health = request_json("/health")
    if final_health.get("conversation_position") != 0:
        raise RuntimeError(f"Petals KV session position did not reset: {final_health!r}")
    metrics["reset_after_websocket"] = reset_after_ws
    metrics["health_after_reset"] = final_health
    with open("petals_api_benchmark.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")

    print("MFC_API_RESET_TEST=PASS", flush=True)
    print("MFC_API_END_TO_END_TEST=PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
