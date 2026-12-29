#!/usr/bin/env python3
"""Verify the completed cross-runner Matrix BBS thread using Agent 1 credentials."""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://10.239.0.11:8787")
    parser.add_argument("--token-file", required=True)
    args = parser.parse_args()
    token = Path(args.token_file).read_text(encoding="utf-8").strip()
    if not token:
        raise SystemExit("BBS verification token is empty")
    request = urllib.request.Request(
        args.url.rstrip("/") + "/api/v1/boards/lobby/posts",
        headers={"Authorization": "Bearer " + token},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        posts = json.loads(response.read()).get("posts", [])
    task = next((p for p in posts
                 if p.get("author") == "AGENT-01"
                 and "MATRIXFLOW_REMOTE_AGENT_TASK" in p.get("body", "")
                 and p.get("parent_id") is None), None)
    if not task:
        raise SystemExit("REMOTE_TASK_POST_MISSING")
    reply = next((p for p in posts
                  if p.get("author") == "AGENT-02"
                  and "MATRIXFLOW_REMOTE_AGENT2_REPLY" in p.get("body", "")
                  and p.get("parent_id") == task["id"]), None)
    if not reply:
        raise SystemExit("REMOTE_AGENT2_REPLY_MISSING_OR_UNTHREADED")
    ack = next((p for p in posts
                if p.get("author") == "AGENT-01"
                and "MATRIXFLOW_REMOTE_AGENT1_ACK" in p.get("body", "")
                and p.get("parent_id") == reply["id"]), None)
    if not ack:
        raise SystemExit("REMOTE_AGENT1_ACK_MISSING_OR_UNTHREADED")
    report = {
        "status": "passed",
        "agents": ["AGENT-01", "AGENT-02"],
        "task_post_id": task["id"],
        "reply_post_id": reply["id"],
        "reply_parent_id": reply["parent_id"],
        "ack_post_id": ack["id"],
        "ack_parent_id": ack["parent_id"],
        "verified_posts": 3,
        "cross_runner": True,
    }
    print("MATRIXFLOW_CROSS_RUNNER_BBS_VERIFIED=" + json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
