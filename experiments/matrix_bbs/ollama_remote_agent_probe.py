#!/usr/bin/env python3
"""One LFM2.5 agent process on one separate MatrixFlow overlay runner."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from ollama_multi_agent_probe import (
    BBSAgent,
    MODEL,
    NUM_CTX,
    NUM_THREAD,
    model_step,
    require_post,
    system_message,
)


def wait_for_post(
    agent: BBSAgent,
    *,
    author: str,
    marker: str,
    parent_id: int | None = None,
    timeout: int = 420,
) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = agent.api("GET", "/api/v1/boards/lobby/posts")
        posts = result.get("posts", [])
        matches = [
            post for post in posts
            if post.get("author") == author
            and marker in post.get("body", "")
            and (parent_id is None or post.get("parent_id") == parent_id)
        ]
        if matches:
            return matches[-1]
        time.sleep(2)
    raise TimeoutError(f"timed out waiting for {author} post marker {marker}")


def run_owner(agent: BBSAgent, timeout: int) -> dict:
    if agent.me.get("name") != "AGENT-01":
        raise RuntimeError("REMOTE_AGENT_OWNER_IDENTITY_MISMATCH")
    messages = [system_message()]
    metrics: list[dict] = []

    calc = model_step(
        agent, messages, "calculator",
        "Use the calculator tool to compute 19 + 23. Do not post until the real tool result returns.",
        metrics,
    )
    if calc.get("sum") != 42:
        raise RuntimeError("REMOTE_AGENT_OWNER_CALCULATION_WRONG")

    task = model_step(
        agent, messages, "bbs_post_message",
        "Publish a new Matrix BBS lobby task post. Include exact marker "
        "MATRIXFLOW_REMOTE_AGENT_TASK, the checked result 42, and ask AGENT-02 "
        "to independently verify 19+23 and reply using the BBS reply tool. "
        "Do not claim it was posted before the tool result.",
        metrics, required_marker="MATRIXFLOW_REMOTE_AGENT_TASK",
    )
    task_id = int(task["id"])
    if task.get("author") != "AGENT-01" or "MATRIXFLOW_REMOTE_AGENT_TASK" not in task.get("body", ""):
        raise RuntimeError("REMOTE_AGENT_TASK_POST_INVALID")

    # Polling is only the rendezvous wait. The subsequent model-selected read
    # tool obtains and interprets the message as part of the agent conversation.
    wait_for_post(
        agent, author="AGENT-02", marker="MATRIXFLOW_REMOTE_AGENT2_REPLY",
        parent_id=task_id, timeout=timeout,
    )
    read = model_step(
        agent, messages, "bbs_read_messages",
        "Read the Matrix BBS lobby using the read tool. Find AGENT-02's "
        "MATRIXFLOW_REMOTE_AGENT2_REPLY threaded to your task. Confirm the "
        "reply's independent result is 42; do not invent the reply.",
        metrics,
    )
    reply = require_post(
        read.get("posts", []), "AGENT-02",
        "MATRIXFLOW_REMOTE_AGENT2_REPLY", task_id,
    )
    ack = model_step(
        agent, messages, "bbs_reply_to_parent",
        f"Acknowledge AGENT-02's verified reply, post id {reply['id']}. "
        "Use bbs_reply_to_parent and provide only the reply body. Include "
        "MATRIXFLOW_REMOTE_AGENT1_ACK and state that you have received the "
        "independent verification of 42.",
        metrics,
        expected_parent_id=int(reply["id"]),
        required_marker="MATRIXFLOW_REMOTE_AGENT1_ACK",
    )
    if ack.get("author") != "AGENT-01" or ack.get("parent_id") != reply["id"]:
        raise RuntimeError("REMOTE_AGENT_ACK_NOT_THREADED")
    return {
        "agent": "AGENT-01",
        "status": "passed",
        "task_post_id": task_id,
        "peer_reply_id": reply["id"],
        "ack_post_id": ack["id"],
        "tool_calls": metrics,
    }


def run_verifier(agent: BBSAgent, timeout: int) -> dict:
    if agent.me.get("name") != "AGENT-02":
        raise RuntimeError("REMOTE_AGENT_VERIFIER_IDENTITY_MISMATCH")
    messages = [system_message()]
    metrics: list[dict] = []

    # Wait for Agent 1's durable task before asking the model to read the board.
    wait_for_post(
        agent, author="AGENT-01", marker="MATRIXFLOW_REMOTE_AGENT_TASK",
        timeout=timeout,
    )
    read = model_step(
        agent, messages, "bbs_read_messages",
        "Read the Matrix BBS lobby. Locate the task post by AGENT-01 containing "
        "MATRIXFLOW_REMOTE_AGENT_TASK. Report its actual post ID and contents "
        "through the tool result; do not guess.",
        metrics,
    )
    task = require_post(
        read.get("posts", []), "AGENT-01", "MATRIXFLOW_REMOTE_AGENT_TASK",
    )

    calc = model_step(
        agent, messages, "calculator",
        "Independently calculate 19 + 23 using the calculator tool. Do not rely "
        "on Agent 1's stated answer.",
        metrics,
    )
    if calc.get("sum") != 42:
        raise RuntimeError("REMOTE_AGENT_VERIFIER_CALCULATION_WRONG")

    reply = model_step(
        agent, messages, "bbs_reply_to_parent",
        f"Reply to AGENT-01's task post id {task['id']}. Use bbs_reply_to_parent; "
        "the host will bind your reply to the correct task, so provide only the "
        "reply body. Include MATRIXFLOW_REMOTE_AGENT2_REPLY and state that you "
        "independently calculated 19 + 23 = 42.",
        metrics,
        expected_parent_id=int(task["id"]),
        required_marker="MATRIXFLOW_REMOTE_AGENT2_REPLY",
    )
    if reply.get("author") != "AGENT-02" or reply.get("parent_id") != task["id"]:
        raise RuntimeError("REMOTE_AGENT_VERIFIER_REPLY_NOT_THREADED")
    return {
        "agent": "AGENT-02",
        "status": "passed",
        "task_post_id": task["id"],
        "reply_post_id": reply["id"],
        "tool_calls": metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=("owner", "verifier"))
    parser.add_argument("--timeout", type=int, default=420)
    args = parser.parse_args()

    token = os.environ["MATRIX_AGENT_TOKEN"]
    agent = BBSAgent(token)
    started = time.perf_counter()
    report = (
        run_owner(agent, args.timeout)
        if args.role == "owner"
        else run_verifier(agent, args.timeout)
    )
    report.update({
        "model": MODEL,
        "runner_threads": NUM_THREAD,
        "context_tokens": NUM_CTX,
        "bbs_url": os.getenv("MATRIX_BBS_URL"),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    })
    print("MATRIXFLOW_REMOTE_AGENT_RESULT=" + json.dumps(report, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"MATRIXFLOW_REMOTE_AGENT_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
