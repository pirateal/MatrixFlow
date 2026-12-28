#!/usr/bin/env python3
"""One-shot four-peer Petals benchmark shared by the MatrixFlow model matrix."""
from __future__ import annotations

import json
import os
import time
from collections import Counter
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = os.environ.get("MFC_API_BASE_URL", "http://127.0.0.1:8000")
MODEL_NAME = os.environ["MODEL_NAME"]
MODEL_KEY = os.environ["MF_MODEL_KEY"]
EXPECTED_BLOCKS = int(os.environ["MF_EXPECTED_BLOCKS"])
EXPECTED_WORKERS = int(os.environ.get("MF_EXPECTED_WORKERS", "4"))
GENERATE_TOKENS = int(os.environ.get("MF_TEST_GENERATION_TOKENS", "8"))


def request_json(path: str, payload: dict | None = None, timeout: int = 900) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    api_token = os.environ.get("MFC_API_TOKEN", "")
    if api_token:
        headers["Authorization"] = f"Bearer {api_token}"
    request = urllib.request.Request(
        BASE_URL + path,
        data=data,
        headers=headers,
        method="GET" if payload is None else "POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API returned HTTP {exc.code}: {body}") from exc


def wait_for_route(timeout_seconds: int = 720) -> dict:
    deadline = time.monotonic() + timeout_seconds
    last_status = None
    while time.monotonic() < deadline:
        try:
            health = request_json("/health", timeout=20)
            last_status = health
            print("MFC_MULTI_MODEL_HEALTH=" + json.dumps(health, sort_keys=True), flush=True)
            if health.get("status") == "ready":
                if health.get("model") != MODEL_NAME:
                    raise RuntimeError(f"Wrong model in gateway: {health!r}")
                if health.get("workers") != EXPECTED_WORKERS:
                    raise RuntimeError(f"Expected {EXPECTED_WORKERS} workers: {health!r}")
                if health.get("remote_blocks") != EXPECTED_BLOCKS:
                    raise RuntimeError(f"Expected {EXPECTED_BLOCKS} blocks: {health!r}")
                return health
        except (OSError, RuntimeError, ValueError) as exc:
            last_status = f"{type(exc).__name__}: {exc}"
            print(f"MFC_MULTI_MODEL_WAIT={last_status}", flush=True)
            if isinstance(exc, RuntimeError) and "Wrong model" in str(exc):
                raise
        time.sleep(8)
    raise TimeoutError(f"Four-peer model route did not become ready: {last_status!r}")


def verify_block_coverage(report: dict) -> None:
    if report.get("count") != EXPECTED_WORKERS:
        raise RuntimeError(f"Unexpected worker count: {report!r}")
    if report.get("remote_blocks") != EXPECTED_BLOCKS:
        raise RuntimeError(f"Unexpected remote block count: {report!r}")
    covered: list[int] = []
    for worker in report.get("workers", []):
        blocks = worker.get("blocks", [])
        if not blocks:
            raise RuntimeError(f"Worker advertises no blocks: {worker!r}")
        covered.extend(int(block) for block in blocks)
    expected = list(range(EXPECTED_BLOCKS))
    if sorted(covered) != expected:
        raise RuntimeError(
            f"Block coverage mismatch: got={sorted(covered)} expected={expected}"
        )
    print("MFC_MULTI_MODEL_BLOCK_COVERAGE=PASS", flush=True)


def main() -> int:
    health = wait_for_route()
    worker_report = request_json("/workers")
    verify_block_coverage(worker_report)

    expected_peers = {
        str(worker.get("peer_id"))
        for worker in worker_report.get("workers", [])
        if worker.get("peer_id")
    }
    selected_route = worker_report.get("selected_route", [])
    selected_peers = {str(span.get("peer_id")) for span in selected_route}
    if len(selected_route) != EXPECTED_WORKERS or selected_peers != expected_peers:
        raise RuntimeError(
            "Petals min-latency route is not using all four distinct workers: "
            f"route={selected_route!r} workers={sorted(expected_peers)!r}"
        )
    print(
        "MFC_MULTI_MODEL_FOUR_PEER_ROUTE=PASS "
        + json.dumps(selected_route, sort_keys=True),
        flush=True,
    )

    prompt = "MatrixFlow distributed CPU inference"
    started = time.perf_counter()
    result = request_json(
        "/generate",
        {"prompt": prompt, "max_new_tokens": GENERATE_TOKENS},
        timeout=1500,
    )
    client_elapsed = time.perf_counter() - started

    if result.get("model") != MODEL_NAME:
        raise RuntimeError(f"Generation used wrong model: {result.get('model')!r}")
    generated = int(result.get("generated_tokens", 0))
    if generated < 1:
        raise RuntimeError(f"No tokens were generated: {result!r}")
    if result.get("kv_session_policy") != "persistent-per-gateway-conversation":
        raise RuntimeError("Generation did not use the persistent Petals KV session")
    if int(result.get("conversation_position_end", 0)) <= int(
        result.get("conversation_position_start", 0)
    ):
        raise RuntimeError("Petals KV position did not advance")
    end_to_end_tps = float(result.get("end_to_end_tokens_per_second", 0.0))
    if end_to_end_tps <= 0:
        raise RuntimeError(f"Invalid token throughput: {result!r}")

    span_timings = result.get("span_timings", [])
    successful_spans = [
        event for event in span_timings if event.get("status") == "pass"
    ]
    per_peer_steps = Counter(str(event.get("peer_id")) for event in successful_spans)
    if set(per_peer_steps) != expected_peers:
        raise RuntimeError(
            "Token generation did not exercise every selected worker: "
            f"span_counts={dict(per_peer_steps)!r} expected={sorted(expected_peers)!r}"
        )
    underused = {
        peer: count for peer, count in per_peer_steps.items() if count < generated
    }
    if underused:
        raise RuntimeError(
            "At least one worker did not process every generated decode step: "
            f"counts={underused!r} generated_tokens={generated}"
        )
    span_summary = {
        peer: {
            "steps": per_peer_steps[peer],
            "mean_seconds": round(
                sum(event["seconds"] for event in successful_spans if str(event["peer_id"]) == peer)
                / per_peer_steps[peer],
                6,
            ),
            "max_seconds": round(
                max(event["seconds"] for event in successful_spans if str(event["peer_id"]) == peer),
                6,
            ),
        }
        for peer in sorted(expected_peers)
    }
    print(
        "MFC_MULTI_MODEL_SPAN_TIMING=PASS "
        + json.dumps(span_summary, sort_keys=True),
        flush=True,
    )

    benchmark = {
        "model_key": MODEL_KEY,
        "model": MODEL_NAME,
        "expected_workers": EXPECTED_WORKERS,
        "expected_blocks": EXPECTED_BLOCKS,
        "health": health,
        "workers": worker_report,
        "selected_route": selected_route,
        "transport": "Hivemind DHT + MatrixFlow static relay",
        "generation": result,
        "span_timing_summary": span_summary,
        "client_observed_http_seconds": client_elapsed,
        "requested_new_tokens": GENERATE_TOKENS,
        "measurement_note": (
            "One greedy generation request over four independent CPU workers. "
            "End-to-end throughput includes prompt prefill and first-token latency; "
            "decode-only throughput excludes the first generated token."
        ),
    }
    output = Path(f"petals_four_peer_{MODEL_KEY}_benchmark.json")
    output.write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")

    print(
        "MFC_MULTI_MODEL_SPEED="
        + json.dumps(
            {
                "model": MODEL_NAME,
                "workers": EXPECTED_WORKERS,
                "remote_blocks": EXPECTED_BLOCKS,
                "generated_tokens": generated,
                "client_seconds": round(client_elapsed, 6),
                "generation_seconds": result.get("generation_seconds"),
                "time_to_first_token_seconds": result.get("time_to_first_token_seconds"),
                "end_to_end_tokens_per_second": end_to_end_tps,
                "decode_only_tokens_per_second": result.get("decode_only_tokens_per_second"),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    print(f"MFC_MULTI_MODEL_GENERATION=PASS model={MODEL_NAME}", flush=True)
    print(f"MFC_MULTI_MODEL_BENCHMARK_FILE={output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
