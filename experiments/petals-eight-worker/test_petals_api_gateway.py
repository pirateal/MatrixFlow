#!/usr/bin/env python3
"""Exercise the local MatrixFlow Petals HTTP and WebSocket gateway."""
from __future__ import annotations

import asyncio
import json
import statistics
import time
import urllib.request
import urllib.error

import websockets

BASE = "http://127.0.0.1:8000"
WS_URL = "ws://127.0.0.1:8000/generate/stream"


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
                and health.get("workers") == 2
                and health.get("remote_blocks") == 24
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
        await ws.send(json.dumps({"prompt": "In", "max_new_tokens": 8}))
        while True:
            message = json.loads(await asyncio.wait_for(ws.recv(), timeout=180))
            if message.get("type") == "token":
                token_events += 1
                if token_events == 1:
                    print(
                        "MFC_API_WS_FIRST_TOKEN="
                        + json.dumps(message, sort_keys=True),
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
                            "tokens": result["generated_tokens"],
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
    if workers.get("count") != 2 or workers.get("remote_blocks") != 24:
        raise RuntimeError(f"Unexpected /workers response: {workers!r}")
    print("MFC_API_WORKERS=PASS " + json.dumps(workers, sort_keys=True), flush=True)

    http_runs = []
    for run_index in range(1, 4):
        print(
            f"MFC_API_HTTP_REQUEST=START run={run_index}/3 prompt='The' max_new_tokens=16",
            flush=True,
        )
        result = request_json(
            "/generate", {"prompt": "The", "max_new_tokens": 16}
        )
        if result.get("generated_tokens", 0) < 1:
            raise RuntimeError(f"HTTP API run {run_index} returned no tokens")
        if result.get("end_to_end_tokens_per_second", 0) <= 0:
            raise RuntimeError(f"HTTP API run {run_index} returned invalid token speed")
        http_runs.append(result)
        print(
            "MFC_API_HTTP_RUN_METRICS="
            + json.dumps(
                {
                    "run": run_index,
                    "tokens": result["generated_tokens"],
                    "generation_seconds": result["generation_seconds"],
                    "time_to_first_token_seconds": result["time_to_first_token_seconds"],
                    "end_to_end_tokens_per_second": result["end_to_end_tokens_per_second"],
                    "decode_only_tokens_per_second": result["decode_only_tokens_per_second"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
    http_summary = {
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
    print("MFC_API_HTTP_SUMMARY=" + json.dumps(http_summary, sort_keys=True), flush=True)

    ws_result = asyncio.run(websocket_smoke_test())
    metrics = {
        "health": health,
        "http_runs": http_runs,
        "http_summary": http_summary,
        "websocket": ws_result,
        "note": (
            "GitHub Actions runner-local API integration test. Throughput includes "
            "Petals model execution and inter-worker transport; it is not a pure network rate. "
            "HTTP summary is the median of three independent 16-token generation sessions."
        ),
    }
    with open("petals_api_benchmark.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")
    final_metrics = request_json("/metrics")
    print("MFC_API_REQUEST_METRICS=" + json.dumps(final_metrics, sort_keys=True), flush=True)
    print("MFC_API_END_TO_END_TEST=PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
