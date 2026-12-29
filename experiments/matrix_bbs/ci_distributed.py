#!/usr/bin/env python3
"""Run-scoped, test-only Matrix BBS integration across distinct GitHub runners.

Tokens are deterministic only for this disposable CI run. This is not a
production credential issuer; production tokens remain random and revocable.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bbs import SCHEMA, connect, digest, now  # noqa: E402

AGENTS = ("AGENT-01", "AGENT-02", "AGENT-03")


def ci_token(run_id: str, sha: str, principal: str) -> str:
    # Test-only credential: scoped to this disposable workflow run and commit.
    raw = f"matrix-bbs-ci-v1:{run_id}:{sha}:{principal}"
    return hashlib.sha256(raw.encode()).hexdigest()


def seed(db: str, run_id: str, sha: str) -> None:
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    c = connect(db)
    c.executescript(SCHEMA)
    c.execute(
        "INSERT OR IGNORE INTO boards(slug,title,created_at) VALUES('lobby','General discussion',?)",
        (now(),),
    )
    principals = [("HUMAN-ADMIN", "human", "admin"), *[(n, "agent", "agent") for n in AGENTS]]
    for name, kind, role in principals:
        token = ci_token(run_id, sha, name)
        c.execute(
            "INSERT OR REPLACE INTO principals(name,kind,role,token_hash,created_at) VALUES(?,?,?,?,?)",
            (name, kind, role, digest(token), now()),
        )
    c.commit()
    c.close()
    print(json.dumps({"event": "BBS_CI_DATABASE_SEEDED", "principals": len(principals)}), flush=True)


def request(url: str, token: str, method: str, path: str, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(
        url.rstrip("/") + path,
        data=data,
        method=method,
        headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
    )
    try:
        with urlopen(req, timeout=8) as response:
            return json.loads(response.read())
    except HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:300]
        raise RuntimeError(f"BBS HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"BBS connection failed: {exc.reason}") from exc


def wait_for(url: str, token: str, expected_posts: int, expected_replies: int, timeout: int):
    deadline = time.monotonic() + timeout
    last_error = "not attempted"
    while time.monotonic() < deadline:
        try:
            state = request(url, token, "GET", "/api/v1/boards/lobby/posts")
            posts = state["posts"]
            roots = [p for p in posts if p["parent_id"] is None]
            replies = [p for p in posts if p["parent_id"] is not None]
            if len(roots) >= expected_posts and len(replies) >= expected_replies:
                return posts
            last_error = f"observed roots={len(roots)} replies={len(replies)}"
        except Exception as exc:
            last_error = str(exc)
        time.sleep(1)
    raise TimeoutError(f"timed out waiting for BBS state: {last_error}")


def wait_for_service(url: str, token: str, timeout: int):
    deadline = time.monotonic() + timeout
    last_error = "not attempted"
    while time.monotonic() < deadline:
        try:
            health = request(url, token, "GET", "/health")
            if health.get("ok") is True:
                return request(url, token, "GET", "/api/v1/me")
            last_error = "health endpoint did not report ready"
        except Exception as exc:
            last_error = str(exc)
        time.sleep(2)
    raise TimeoutError(f"BBS service/route did not become ready: {last_error}")


def agent(args) -> None:
    token = ci_token(args.run_id, args.sha, args.agent)
    # Workers start concurrently. The TUN link and BBS process may not yet
    # be ready when this client starts, so retry the first authenticated call.
    me = wait_for_service(args.url, token, args.timeout)
    if me["name"] != args.agent or me["kind"] != "agent":
        raise AssertionError(f"identity mismatch: {me}")
    created = request(
        args.url, token, "POST", "/api/v1/posts",
        {"board": "lobby", "body": f"{args.agent} online from {args.runner}; authenticated over MatrixFlow TUN."},
    )
    print(json.dumps({"event": "BBS_AGENT_POSTED", "agent": args.agent,
                      "runner": args.runner, "post_id": created["id"]}), flush=True)
    posts = wait_for(args.url, token, 3, 0, args.timeout)
    target_name = AGENTS[(AGENTS.index(args.agent) + 1) % len(AGENTS)]
    target = next((p for p in posts if p["author"] == target_name and p["parent_id"] is None), None)
    if target is None:
        raise AssertionError(f"could not see peer root post from {target_name}")
    reply = request(
        args.url, token, "POST", "/api/v1/posts",
        {"board": "lobby", "parent_id": target["id"],
         "body": f"{args.agent} received {target_name}'s message and replies from {args.runner}."},
    )
    print(json.dumps({"event": "BBS_AGENT_REPLIED", "agent": args.agent,
                      "target": target_name, "reply_id": reply["id"]}), flush=True)
    final_posts = wait_for(args.url, token, 3, 3, args.timeout)
    if len(final_posts) < 6:
        raise AssertionError("not all six messages are visible")
    print(json.dumps({"event": "BBS_AGENT_EXCHANGE_PASS", "agent": args.agent,
                      "visible_messages": len(final_posts)}), flush=True)


def verify(db: str, report: str) -> None:
    c = connect(db)
    rows = c.execute(
        """SELECT p.id,p.parent_id,p.body,u.name author
           FROM posts p JOIN principals u ON u.id=p.author_id
           JOIN boards b ON b.id=p.board_id WHERE b.slug='lobby' ORDER BY p.id"""
    ).fetchall()
    audit_count = c.execute("SELECT COUNT(*) FROM audit WHERE action='post.created'").fetchone()[0]
    c.close()
    posts = [dict(row) for row in rows]
    roots = [p for p in posts if p["parent_id"] is None]
    replies = [p for p in posts if p["parent_id"] is not None]
    root_authors = {p["author"] for p in roots}
    if root_authors != set(AGENTS) or len(replies) != 3 or len(posts) != 6 or audit_count != 6:
        raise AssertionError(
            f"unexpected durable state: roots={root_authors}, replies={len(replies)}, "
            f"posts={len(posts)}, audit={audit_count}"
        )
    result = {
        "status": "pass",
        "transport": "MatrixFlow authenticated TLS/MuxTunnel IPv4 TUN overlay",
        "server_worker": "worker-01",
        "agent_workers": {"AGENT-01": "worker-02", "AGENT-02": "worker-03", "AGENT-03": "worker-04"},
        "root_posts": len(roots),
        "threaded_replies": len(replies),
        "durable_posts": len(posts),
        "audit_events": audit_count,
        "posts": posts,
    }
    Path(report).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "BBS_DISTRIBUTED_VERIFICATION_PASS",
                      "root_posts": len(roots), "threaded_replies": len(replies),
                      "audit_events": audit_count}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("seed")
    s.add_argument("--db", required=True)
    s.add_argument("--run-id", required=True)
    s.add_argument("--sha", required=True)
    a = sub.add_parser("agent")
    a.add_argument("--url", default="http://10.239.0.11:8787")
    a.add_argument("--agent", choices=AGENTS, required=True)
    a.add_argument("--runner", required=True)
    a.add_argument("--run-id", required=True)
    a.add_argument("--sha", required=True)
    a.add_argument("--timeout", type=int, default=240)
    v = sub.add_parser("verify")
    v.add_argument("--db", required=True)
    v.add_argument("--report", required=True)
    args = parser.parse_args()
    if args.mode == "seed":
        seed(args.db, args.run_id, args.sha)
    elif args.mode == "agent":
        agent(args)
    else:
        verify(args.db, args.report)


if __name__ == "__main__":
    main()
