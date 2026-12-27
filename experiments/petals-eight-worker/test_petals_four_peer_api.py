#!/usr/bin/env python3
"""Smoke-test HTTP generation through four MatrixFlow Petals CPU workers."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = os.environ.get("MFC_API_BASE_URL", "http://127.0.0.1:8000")
MODEL_NAME = os.environ.get("MODEL_NAME", "bigscience/bloom-3b")
EXPECTED_BLOCKS = int(os.environ.get("MF_EXPECTED_BLOCKS", "30"))
EXPECTED_WORKERS = int(os.environ.get("MF_EXPECTED_WORKERS", "4"))
GENERATION_TOKENS = int(os.environ.get("MF_TEST_GENERATION_TOKENS", "8"))


def request_json(path: str, payload: dict | None = None, timeout: int = 900) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        BASE_URL + path,
        data=data,
        headers={"Content-Type": "application/json"},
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
            print("MFC_FOUR_PEER_HEALTH=" + json.dumps(health, sort_keys=True), flush=True)
            if health.get("status") == "ready":
                if health.get("model") != MODEL_NAME:
                    raise RuntimeError(f"Unexpected model in gateway: {health!r}")
                if health.get("workers") != EXPECTED_WORKERS:
                    raise RuntimeError(f"Expected {EXPECTED_WORKERS} workers: {health!r}")
                if health.get("remote_blocks") != EXPECTED_BLOCKS:
                    raise RuntimeError(f"Expected {EXPECTED_BLOCKS} remote blocks: {health!r}")
                return health
        except (OSError, RuntimeError, ValueError) as exc:
            last_status = f"{type(exc).__name__}: {exc}"
            print(f"MFC_FOUR_PEER_WAIT={last_status}", flush=True)
            if isinstance(exc, RuntimeError) and "Unexpected model" in str(exc):
                raise
        time.sleep(8)
    raise TimeoutError(f"Four-peer Petals route was not ready: {last_status!r}")


def main() -> int:
    health = wait_for_route()
    worker_report = request_json("/workers")
    if worker_report.get("count") != EXPECTED_WORKERS:
        raise RuntimeError(f"Expected four remote workers: {worker_report!r}")
    if worker_report.get("remote_blocks") != EXPECTED_BLOCKS:
        raise RuntimeError(f"Unexpected remote block count: {worker_report!r}")

    covered = []
    for worker in worker_report.get("workers", []):
        blocks = worker.get("blocks", [])
        if not blocks:
            raise RuntimeError(f"Worker has no assigned blocks: {worker!r}")
        covered.extend(int(block) for block in blocks)
    if sorted(covered) != list(range(EXPECTED_BLOCKS)):
        raise RuntimeError(
            "Remote block coverage is incomplete or duplicated: "
            f"covered={sorted(covered)} expected=0..{EXPECTED_BLOCKS - 1}"
        )
    print("MFC_FOUR_PEER_BLOCK_COVERAGE=PASS", flush=True)

    prompt = "MatrixFlow distributed inference"
    print(
        f"MFC_FOUR_PEER_GENERATION=START model={MODEL_NAME} "
        f"workers={EXPECTED_WORKERS} blocks={EXPECTED_BLOCKS} "
        f"max_new_tokens={GENERATION_TOKENS}",
        flush=True,
    )
    result = request_json(
        "/generate",
        {"prompt": prompt, "max_new_tokens": GENERATION_TOKENS},
        timeout=1200,
    )
    if result.get("model") != MODEL_NAME:
        raise RuntimeError(f"Generation used the wrong model: {result.get('model')!r}")
    if int(result.get("generated_tokens", 0)) < 1:
        raise RuntimeError(f"Model returned no generated tokens: {result!r}")
    if float(result.get("end_to_end_tokens_per_second", 0.0)) <= 0:
        raise RuntimeError(f"Invalid generation throughput: {result!r}")
    if result.get("kv_session_policy") != "persistent-per-gateway-conversation":
        raise RuntimeError("Generation did not use the persistent Petals KV session")
    if int(result.get("conversation_position_end", 0)) <= int(
        result.get("conversation_position_start", 0)
    ):
        raise RuntimeError("Petals KV position did not advance")

    report = {
        "model": MODEL_NAME,
        "model_parameters": 3002557440,
        "expected_workers": EXPECTED_WORKERS,
        "expected_blocks": EXPECTED_BLOCKS,
        "health": health,
        "workers": worker_report,
        "generation": result,
        "transport": "Hivemind DHT + MatrixFlow static relay",
    }
    Path("petals_four_peer_bloom3b_benchmark.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "MFC_FOUR_PEER_GENERATION_METRICS="
        + json.dumps(
            {
                "model": result["model"],
                "workers": EXPECTED_WORKERS,
                "remote_blocks": EXPECTED_BLOCKS,
                "generated_tokens": result["generated_tokens"],
                "time_to_first_token_seconds": result.get("time_to_first_token_seconds"),
                "generation_seconds": result.get("generation_seconds"),
                "end_to_end_tokens_per_second": result.get("end_to_end_tokens_per_second"),
                "decode_only_tokens_per_second": result.get("decode_only_tokens_per_second"),
                "generated_text": result.get("generated_text"),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    print("MFC_FOUR_PEER_HTTP_TEST=PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
