#!/usr/bin/env python3
"""Submit and verify MatrixFlow durable INT8 MatVec tasks from the admin identity."""
from __future__ import annotations

import argparse
import hashlib
import os
import time

from agent import NetworkAgent
from protocol import decode_frame, encode_frame
from compute_queue_worker import (
    MAX_TASK_PAYLOAD_BYTES,
    TASK_TYPE,
    compute_int8_matvec,
    make_task_payload,
    self_test as worker_self_test,
)

PHASE1_TASKS = 8
PHASE2_TASKS = 56
WORKERS = [f"worker-{index}" for index in range(8)]


def _client(url: str, token: str) -> NetworkAgent:
    client = NetworkAgent(url, "control", token, timeout=45)
    info = client.connect("matrixflow-durable-queue-admin")
    if info.get("user_id") != "control":
        client.close()
        raise RuntimeError(f"admin identity mismatch: {info}")
    return client


def _submit(client: NetworkAgent, task_id: str, queue_name: str, seed: int) -> None:
    payload = make_task_payload(seed)
    frame = encode_frame(
        {
            "task_id": task_id,
            "queue_name": queue_name,
            "task_type": TASK_TYPE,
            "max_attempts": 2,
        },
        payload,
        MAX_TASK_PAYLOAD_BYTES,
    )
    status, raw = client.request(
        "POST", "/v1/tasks", frame, "application/vnd.matrixflow.frame"
    )
    value = client.parse_json(status, raw)
    if value.get("ok") is not True or value.get("queued") is not True:
        raise RuntimeError(f"task enqueue failed for {task_id}: {value}")
    print(
        f"MFC_TASK_ENQUEUE=PASS task={task_id} queue={queue_name} "
        f"bytes={len(payload)} sha256={hashlib.sha256(payload).hexdigest()}",
        flush=True,
    )


def _stats(client: NetworkAgent) -> dict:
    status, raw = client.request("GET", "/v1/tasks/stats", None)
    return client.parse_json(status, raw)


def _wait_for(client: NetworkAgent, expected_total: int, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    last = {}
    while time.monotonic() < deadline:
        last = _stats(client)
        if last.get("failed", 0):
            raise RuntimeError(f"durable compute queue has failed tasks: {last}")
        if (
            last.get("total") == expected_total
            and last.get("succeeded") == expected_total
            and last.get("queued") == 0
            and last.get("leased") == 0
        ):
            print(f"MFC_QUEUE_DRAINED=PASS stats={last}", flush=True)
            return last
        time.sleep(1)
    raise TimeoutError(
        f"durable compute queue did not reach {expected_total} successes: {last}"
    )


def _verify_results(client: NetworkAgent, task_specs: list[tuple[str, int]]) -> None:
    for task_id, seed in task_specs:
        status, raw = client.request("GET", f"/v1/tasks/result/{task_id}", None)
        if status != 200:
            client.parse_json(status, raw)
            raise RuntimeError(f"result missing for {task_id}: HTTP {status}")
        metadata, result = decode_frame(raw, MAX_TASK_PAYLOAD_BYTES)
        expected = compute_int8_matvec(make_task_payload(seed))
        digest = hashlib.sha256(result).hexdigest()
        if result != expected:
            raise RuntimeError(f"INT8 MatVec result mismatch for {task_id}")
        if metadata.get("result_sha256") != digest:
            raise RuntimeError(f"stored result SHA-256 mismatch for {task_id}")
    print(
        f"MFC_RESULT_INTEGRITY=PASS results={len(task_specs)} "
        "algorithm=INT8_MATVEC_V1 reference=python-int64",
        flush=True,
    )


def phase1(client: NetworkAgent) -> None:
    for index, worker in enumerate(WORKERS):
        _submit(client, f"mfc-int8-p1-{index:02d}", worker, index)
    print(f"MFC_PHASE1_SUBMITTED=PASS tasks={PHASE1_TASKS}", flush=True)


def verify1(client: NetworkAgent, timeout: float) -> None:
    _wait_for(client, PHASE1_TASKS, timeout)
    specs = [(f"mfc-int8-p1-{index:02d}", index) for index in range(PHASE1_TASKS)]
    _verify_results(client, specs)
    print("MFC_PHASE1_ALL_EIGHT_WORKERS=PASS", flush=True)


def phase2(client: NetworkAgent) -> None:
    for index in range(PHASE2_TASKS):
        seed = PHASE1_TASKS + index
        _submit(client, f"mfc-int8-p2-{index:02d}", "cpu", seed)
    print(f"MFC_PHASE2_SUBMITTED=PASS tasks={PHASE2_TASKS}", flush=True)


def verify_all(client: NetworkAgent, timeout: float) -> None:
    _wait_for(client, PHASE1_TASKS + PHASE2_TASKS, timeout)
    specs = [
        (f"mfc-int8-p1-{index:02d}", index)
        for index in range(PHASE1_TASKS)
    ] + [
        (f"mfc-int8-p2-{index:02d}", PHASE1_TASKS + index)
        for index in range(PHASE2_TASKS)
    ]
    _verify_results(client, specs)
    print(
        "MFC_DURABLE_EIGHT_WORKER_COMPUTE=PASS "
        f"workers={len(WORKERS)} tasks={len(specs)}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("phase1", "verify1", "phase2", "verifyall", "self-test")
    )
    parser.add_argument("--url")
    parser.add_argument("--token-env", default="MFC_TOKEN")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()

    if args.phase == "self-test":
        worker_self_test()
        print("MFC_DURABLE_QUEUE_DEMO_SELF_TEST=PASS", flush=True)
        return 0
    if not args.url:
        parser.error("--url is required")
    token = os.environ.get(args.token_env, "")
    if len(token) < 24:
        raise RuntimeError("MFC_TOKEN is missing or too short")

    client = _client(args.url, token)
    try:
        if args.phase == "phase1":
            phase1(client)
        elif args.phase == "verify1":
            verify1(client, args.timeout)
        elif args.phase == "phase2":
            phase2(client)
        else:
            verify_all(client, args.timeout)
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
