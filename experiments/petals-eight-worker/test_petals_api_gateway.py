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
EXPECTED_BLOCKS = int(os.environ.get("MF_EXPECTED_BLOCKS", "24"))
EXPECTED_WORKERS = int(os.environ.get("MF_EXPECTED_WORKERS", "2"))
GENERATION_TOKENS = int(os.environ.get("MF_TEST_GENERATION_TOKENS", "16"))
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

    http_runs = []
    for run_index in range(1, 4):
        print(
            f"MFC_API_HTTP_REQUEST=START run={run_index}/3 "
            f"model={MODEL_NAME} max_new_tokens={GENERATION_TOKENS}",
            flush=True,
        )
        result = request_json(
            "/generate",
            {"prompt": PROMPT, "max_new_tokens": GENERATION_TOKENS},
        )
        if result.get("model") != MODEL_NAME:
            raise RuntimeError(f"API generated with an unexpected model: {result.get('model')}")
        if result.get("generated_tokens", 0) < 1:
            raise RuntimeError(f"HTTP API run {run_index} returned no tokens")
        if result.get("end_to_end_tokens_per_second", 0) <= 0:
            raise RuntimeError(f"HTTP API run {run_index} returned invalid token speed")
        if result.get("kv_session_policy") != "persistent-per-gateway-conversation":
            raise RuntimeError(
                f"API did not reuse the persistent KV session: {result.get('kv_session_policy')}"
            )
        if result.get("conversation_position_end", 0) <= result.get("conversation_position_start", 0):
            raise RuntimeError(
                f"Petals KV position did not advance: {result.get('conversation_position_start')} "
                f"-> {result.get('conversation_position_end')}"
            )
        http_runs.append(result)
        print(
            "MFC_API_HTTP_RUN_METRICS="
            + json.dumps(
                {
                    "run": run_index,
                    "model": result["model"],
                    "tokens": result["generated_tokens"],
                    "prompt_tokens": result["prompt_tokens"],
                    "generation_seconds": result["generation_seconds"],
                    "time_to_first_token_seconds": result["time_to_first_token_seconds"],
                    "end_to_end_tokens_per_second": result["end_to_end_tokens_per_second"],
                    "decode_only_tokens_per_second": result["decode_only_tokens_per_second"],
                },
                sort_keys=True,
            ),
            flush=True,
        )

    summary = {
        "model": MODEL_NAME,
        "runs": len(http_runs),
        "median_end_to_end_tokens_per_second": statistics.median(
            item["end_to_end_tokens_per_second"] for item in http_runs
        ),
        "median_decode_only_tokens_per_second": statistics.median(
            item["decode_only_tokens_per_second"] for item in http_runs
            if item["decode_only_tokens_per_second"] is not None
        ),
        "median_time_to_first_token_seconds": statistics.median(
            item["time_to_first_token_seconds"] for item in http_runs
        ),
    }
    print("MFC_API_HTTP_TEST=PASS", flush=True)
    print("MFC_API_HTTP_SUMMARY=" + json.dumps(summary, sort_keys=True), flush=True)

    ws_result = asyncio.run(websocket_smoke_test())
    health_after_stream = request_json("/health")
    if health_after_stream.get("conversation_position", 0) <= http_runs[-1].get("conversation_position_end", 0):
        raise RuntimeError("WebSocket request did not continue the same Petals KV conversation")

    metrics = {
        "model": MODEL_NAME,
        "expected_blocks": EXPECTED_BLOCKS,
        "expected_workers": EXPECTED_WORKERS,
        "health": health,
        "http_runs": http_runs,
        "http_summary": summary,
        "websocket": ws_result,
        "health_after_stream": health_after_stream,
        "note": (
            "Runner-local API benchmark. Three HTTP calls and one WebSocket call continue the "
            "same persistent Petals KV conversation. Throughput includes Petals model execution "
            "and inter-worker transport. HTTP summary is the median of three sequential "
            "continuations, not three independent cold-start sessions."
        ),
    }
    with open("petals_api_benchmark.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")
    final_metrics = request_json("/metrics")
    print("MFC_API_REQUEST_METRICS=" + json.dumps(final_metrics, sort_keys=True), flush=True)
    reset_result = request_json("/reset", {})
    if reset_result.get("status") != "reset" or reset_result.get("conversation_position") != 0:
        raise RuntimeError(f"Petals /reset did not create an empty session: {reset_result!r}")
    reset_health = request_json("/health")
    if reset_health.get("conversation_position") != 0:
        raise RuntimeError(f"Petals session position did not reset: {reset_health!r}")
    metrics["reset"] = reset_result
    metrics["health_after_reset"] = reset_health
    with open("petals_api_benchmark.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")
    print("MFC_API_RESET_TEST=PASS", flush=True)
    print("MFC_API_END_TO_END_TEST=PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
