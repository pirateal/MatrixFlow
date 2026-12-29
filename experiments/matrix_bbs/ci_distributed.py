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
import platform
import statistics
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bbs import SCHEMA, connect, digest, now  # noqa: E402
from compute_probe import cache_inventory, cpu_info, memory_bytes, topology  # noqa: E402
from task_worker import execute, run_once as run_task_once  # noqa: E402

AGENTS = ("AGENT-01", "AGENT-02", "AGENT-03")
TASK_PROJECT = "distributed-execution"
TASK_PAYLOADS = {
    "AGENT-01": {"operation": "sha256", "data": "MatrixFlow remote task from AGENT-01"},
    "AGENT-02": {"operation": "sum_i64", "values": [17, -4, 29, 100, -12, 3]},
    "AGENT-03": {"operation": "sha256", "data": "MatrixFlow remote task from AGENT-03"},
}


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


def runner_profile(url: str, token: str, agent: str, runner: str) -> dict:
    cpu = cpu_info()
    topo = topology()
    caches = cache_inventory()
    l3_domains = [
        item for item in caches
        if item["level"] == 3 and item["type"].lower() in ("unified", "data")
    ]
    llc_bytes = sum(item["size_bytes"] for item in l3_domains)

    values = tuple(range(2048))
    iterations = 256
    started = time.perf_counter()
    checksum = 0
    for _ in range(iterations):
        checksum += sum(values)
    elapsed = max(time.perf_counter() - started, 1e-9)
    benchmark_score = (iterations * len(values)) / elapsed

    rtts = []
    for _ in range(3):
        started = time.perf_counter()
        request_with_retry(url, token, "GET", "/api/v1/me", attempts=4)
        rtts.append((time.perf_counter() - started) * 1000.0)

    architecture = platform.machine().lower()
    architecture = {"amd64": "x86_64", "arm64": "aarch64"}.get(architecture, architecture)
    return {
        "name": agent,
        "architecture": architecture,
        "vendor": cpu.get("vendor") or "unknown",
        "cpu_model": cpu.get("model") or "unknown",
        "llc_bytes": llc_bytes,
        "memory_bytes": memory_bytes() or 0,
        "physical_cores": topo.get("physical_cores") or topo.get("logical_cpus") or 0,
        "benchmark_score": benchmark_score,
        "network_rtt_ms": statistics.median(rtts),
        "hourly_cost": None,
        "max_jobs": 1,
        "capabilities": {
            "task_sha256": True,
            "task_sum_i64": True,
            "bbs_http_v1": True,
            "runner_id": runner,
            "l3_domains": len(l3_domains),
            "sum_benchmark_checksum": checksum,
        },
    }


def create_tasks(url: str, run_id: str, sha: str, lease_file: str, timeout: int) -> None:
    token = ci_token(run_id, sha, "HUMAN-ADMIN")
    wait_for_service(url, token, 30)
    deadline = time.monotonic() + timeout
    registered = {}
    while time.monotonic() < deadline:
        workers = request(url, token, "GET", "/api/v1/workers")["workers"]
        registered = {item["name"]: item for item in workers if item["state"] != "offline"}
        if set(AGENTS).issubset(registered):
            break
        time.sleep(1)
    if not set(AGENTS).issubset(registered):
        raise TimeoutError(f"workers did not register before dispatch: {sorted(registered)}")

    created, leases = [], []
    try:
        for index, agent in enumerate(AGENTS, start=1):
            job_id = f"{TASK_PROJECT}-{index}"
            dispatch = request(
                url, token, "POST", "/api/v1/workers/dispatch",
                {"job_id": job_id, "min_llc_bytes": 0, "min_memory_bytes": 0,
                 "required_capabilities": ["task_sha256", "task_sum_i64"],
                 "lease_seconds": 600},
            )
            lease = dispatch.get("lease")
            if not lease:
                raise RuntimeError(f"no cache-qualified worker available for {job_id}")
            record = {
                "task_id": None, "job_id": job_id, "worker_name": lease["worker_name"],
                "lease_id": lease["lease_id"], "lease_token": lease["lease_token"],
                "llc_bytes": lease["llc_bytes"], "architecture": lease["architecture"],
                "benchmark_score": lease["benchmark_score"],
            }
            leases.append(record)
            task = request(
                url, token, "POST", "/api/v1/tasks",
                {"project": TASK_PROJECT, "title": f"cache-dispatched operation {index}",
                 "payload": TASK_PAYLOADS[agent], "assigned_to": lease["worker_name"]},
            )
            record["task_id"] = task["id"]
            created.append({"id": task["id"], "assigned_to": task["assigned_to"],
                            "llc_bytes": lease["llc_bytes"], "architecture": lease["architecture"]})
        if {item["worker_name"] for item in leases} != set(AGENTS):
            raise AssertionError("capacity-aware dispatch did not spread jobs across all three workers")
        destination = Path(lease_file)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(leases, indent=2) + "\n", encoding="utf-8")
        os.chmod(destination, 0o600)
    except Exception:
        for lease in leases:
            try:
                request(url, token, "POST",
                        f"/api/v1/workers/leases/{lease['lease_id']}/release",
                        {"lease_token": lease["lease_token"]})
            except Exception:
                pass
        raise
    # Publish a run-scoped barrier only after all hardware-qualified worker
    # reservations and assigned tasks exist. Agents wait here so BBS traffic
    # does not overlap the overlay's all-to-all TCP qualification phase.
    marker = f"MATRIX_BBS_DISPATCH_READY:{run_id}"
    try:
        request(url, token, "POST", "/api/v1/posts",
                {"board": "lobby", "body": marker})
    except RuntimeError:
        visible = False
        for _ in range(15):
            try:
                posts = request(url, token, "GET", "/api/v1/boards/lobby/posts")["posts"]
                if any(p["author"] == "HUMAN-ADMIN" and p["body"] == marker for p in posts):
                    visible = True
                    break
            except Exception:
                pass
            time.sleep(1)
        if not visible:
            raise
    print(json.dumps({"event": "BBS_CACHE_AWARE_TASKS_DISPATCHED", "tasks": created,
                      "dispatch_barrier": marker}), flush=True)


def request(url: str, token: str, method: str, path: str, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(
        url.rstrip("/") + path,
        data=data,
        method=method,
        headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
    )
    try:
        with urlopen(req, timeout=20) as response:
            return json.loads(response.read())
    except HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:300]
        raise RuntimeError(f"BBS HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"BBS connection failed: {exc.reason}") from exc


def request_with_retry(url: str, token: str, method: str, path: str, payload=None,
                       attempts: int = 6):
    """Retry idempotent BBS operations only after transient transport failures."""
    for attempt in range(attempts):
        try:
            return request(url, token, method, path, payload)
        except RuntimeError as exc:
            if not str(exc).startswith("BBS connection failed:") or attempt + 1 >= attempts:
                raise
            delay = min(2 ** attempt, 8)
            print(json.dumps({"event": "BBS_TRANSPORT_RETRY", "method": method,
                              "path": path, "attempt": attempt + 1,
                              "delay_seconds": delay}), flush=True)
            time.sleep(delay)


def wait_for_dispatch_ready(url: str, token: str, run_id: str, timeout: int) -> None:
    expected = f"MATRIX_BBS_DISPATCH_READY:{run_id}"
    deadline = time.monotonic() + timeout
    last_error = "marker not visible yet"
    while time.monotonic() < deadline:
        try:
            posts = request_with_retry(
                url, token, "GET", "/api/v1/boards/lobby/posts", attempts=2
            )["posts"]
            if any(p["author"] == "HUMAN-ADMIN" and p["body"] == expected for p in posts):
                return
            last_error = "controller has not completed cache-aware reservations yet"
        except Exception as exc:
            last_error = str(exc)
        time.sleep(1)
    raise TimeoutError(f"timed out waiting for cache-aware dispatch barrier: {last_error}")


def wait_for(url: str, token: str, expected_posts: int, expected_replies: int, timeout: int):
    deadline = time.monotonic() + timeout
    last_error = "not attempted"
    while time.monotonic() < deadline:
        try:
            state = request_with_retry(url, token, "GET", "/api/v1/boards/lobby/posts", attempts=2)
            posts = state["posts"]
            roots = [p for p in posts if p["author"] in AGENTS and p["parent_id"] is None]
            replies = [p for p in posts if p["author"] in AGENTS and p["parent_id"] is not None]
            if len(roots) >= expected_posts and len(replies) >= expected_replies:
                return posts
            last_error = f"observed agent roots={len(roots)} replies={len(replies)}"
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
    profile = runner_profile(args.url, token, args.agent, args.runner)
    registered = request_with_retry(
        args.url, token, "POST", "/api/v1/workers/register", profile
    )
    print(json.dumps({"event": "BBS_CACHE_PROFILE_REGISTERED", "worker": args.agent,
                      "architecture": registered["architecture"],
                      "llc_bytes": registered["llc_bytes"],
                      "benchmark_score": registered["benchmark_score"]}), flush=True)
    wait_for_dispatch_ready(args.url, token, args.run_id, args.timeout)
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
    refreshed = request_with_retry(
        args.url, token, "POST", "/api/v1/workers/heartbeat", {}, attempts=6
    )
    print(json.dumps({"event": "BBS_CACHE_PROFILE_HEARTBEAT", "worker": args.agent,
                      "active_jobs": refreshed["active_jobs"]}), flush=True)

    # Each agent now claims and executes its own task against the controller's
    # shared task queue over the real inter-runner TUN/HTTP path.
    deadline = time.monotonic() + args.timeout
    submitted = None
    while time.monotonic() < deadline and submitted is None:
        request_id = hashlib.sha256(f"{args.run_id}:{args.sha}:{args.agent}".encode()).hexdigest()
        submitted = run_task_once(args.url, token, request_id=request_id)
        if submitted is None:
            time.sleep(1)
    if submitted is None:
        raise TimeoutError(f"{args.agent} did not receive its assigned remote task")
    if submitted["status"] != "submitted" or submitted["assigned_to"] != args.agent:
        raise AssertionError(f"unexpected submitted task state: {submitted}")
    result = submitted.get("result") or {}
    if result.get("ok") is not True or result.get("output") != execute(submitted["payload"]):
        raise AssertionError(f"remote task returned an incorrect result: {result}")
    print(json.dumps({"event": "BBS_REMOTE_TASK_SUBMITTED", "agent": args.agent,
                      "runner": args.runner, "task_id": submitted["id"],
                      "operation": submitted["payload"]["operation"]}), flush=True)


def verify(db: str, report: str, run_id: str, sha: str, url: str, lease_file: str) -> None:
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
    agent_posts = [p for p in posts if p["author"] in AGENTS]
    roots = [p for p in agent_posts if p["parent_id"] is None]
    replies = [p for p in agent_posts if p["parent_id"] is not None]
    barrier_posts = [
        p for p in posts
        if p["author"] == "HUMAN-ADMIN"
        and p["body"] == f"MATRIX_BBS_DISPATCH_READY:{run_id}"
    ]
    root_authors = {p["author"] for p in roots}
    if (root_authors != set(AGENTS) or len(replies) != 3 or len(agent_posts) != 6
            or len(barrier_posts) != 1 or len(posts) != 7 or audit_count != 7):
        raise AssertionError(
            f"unexpected durable state: roots={root_authors}, replies={len(replies)}, "
            f"agent_posts={len(agent_posts)}, barrier_posts={len(barrier_posts)}, "
            f"total_posts={len(posts)}, audit={audit_count}"
        )
    admin_token = ci_token(run_id, sha, "HUMAN-ADMIN")
    task_list = request(url, admin_token, "GET", "/api/v1/tasks")["tasks"]
    distributed_tasks = [t for t in task_list if t["project"] == TASK_PROJECT]
    if len(distributed_tasks) != len(AGENTS):
        raise AssertionError(f"expected {len(AGENTS)} distributed tasks, found {len(distributed_tasks)}")
    if {task["assigned_to"] for task in distributed_tasks} != set(AGENTS):
        raise AssertionError("cache-aware dispatch did not use each registered worker exactly once")
    leases = json.loads(Path(lease_file).read_text(encoding="utf-8"))
    lease_by_task = {item["task_id"]: item for item in leases}
    if set(lease_by_task) != {task["id"] for task in distributed_tasks}:
        raise AssertionError("worker reservation records do not match dispatched tasks")
    task_verifications = []
    for task in distributed_tasks:
        expected = execute(task["payload"])
        submitted = task.get("result") or {}
        if task["status"] != "submitted" or submitted.get("ok") is not True:
            raise AssertionError(f"task {task['id']} was not successfully submitted: {task}")
        if submitted.get("worker") != task["assigned_to"] or submitted.get("output") != expected:
            raise AssertionError(f"task {task['id']} result/worker mismatch: {submitted}")
        checked = request(url, admin_token, "POST", f"/api/v1/tasks/{task['id']}/verify", {"accepted": True})
        if checked["status"] != "completed":
            raise AssertionError(f"task {task['id']} did not reach completed: {checked}")
        lease = lease_by_task[task["id"]]
        if lease["worker_name"] != task["assigned_to"]:
            raise AssertionError("task assignment does not match reserved worker")
        released = request(
            url, admin_token, "POST",
            f"/api/v1/workers/leases/{lease['lease_id']}/release",
            {"lease_token": lease["lease_token"]},
        )
        if released.get("status") != "released":
            raise AssertionError(f"worker capacity was not released: {released}")
        task_verifications.append({"id": task["id"], "worker": task["assigned_to"],
                                   "operation": task["payload"]["operation"],
                                   "status": checked["status"], "lease_released": True,
                                   "llc_bytes": lease["llc_bytes"],
                                   "architecture": lease["architecture"],
                                   "benchmark_score": lease["benchmark_score"],
                                   "result": submitted["output"]})
    Path(lease_file).unlink(missing_ok=True)
    worker_profiles = request(url, admin_token, "GET", "/api/v1/workers")["workers"]
    runner_by_worker = {
        item["name"]: item.get("capabilities", {}).get("runner_id", "unknown")
        for item in worker_profiles
    }
    result = {
        "status": "pass",
        "transport": "MatrixFlow authenticated TLS/MuxTunnel IPv4 TUN overlay",
        "server_worker": "worker-01",
        "worker_runners": {name: runner_by_worker.get(name, "unknown") for name in AGENTS},
        "root_posts": len(roots),
        "threaded_replies": len(replies),
        "durable_posts": len(agent_posts),
        "dispatch_barrier_posts": len(barrier_posts),
        "total_board_posts": len(posts),
        "audit_events": audit_count,
        "remote_tasks_created": len(distributed_tasks),
        "remote_tasks_verified": len(task_verifications),
        "worker_reservations_released": len(task_verifications),
        "dispatch_policy": "largest eligible L3 first; measured CPU microbenchmark, RTT, and cost as secondary rank",
        "remote_task_results": task_verifications,
        "posts": posts,
    }
    Path(report).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "BBS_DISTRIBUTED_VERIFICATION_PASS",
                      "root_posts": len(roots), "threaded_replies": len(replies),
                      "dispatch_barrier_posts": len(barrier_posts),
                      "verified_tasks": len(task_verifications),
                      "released_worker_leases": len(task_verifications),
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
    t = sub.add_parser("create-tasks")
    t.add_argument("--url", default="http://127.0.0.1:8787")
    t.add_argument("--run-id", required=True)
    t.add_argument("--sha", required=True)
    t.add_argument("--lease-file", required=True)
    t.add_argument("--timeout", type=int, default=240)
    v = sub.add_parser("verify")
    v.add_argument("--db", required=True)
    v.add_argument("--report", required=True)
    v.add_argument("--run-id", required=True)
    v.add_argument("--sha", required=True)
    v.add_argument("--url", default="http://127.0.0.1:8787")
    v.add_argument("--lease-file", required=True)
    args = parser.parse_args()
    if args.mode == "seed":
        seed(args.db, args.run_id, args.sha)
    elif args.mode == "create-tasks":
        create_tasks(args.url, args.run_id, args.sha, args.lease_file, args.timeout)
    elif args.mode == "agent":
        agent(args)
    else:
        verify(args.db, args.report, args.run_id, args.sha, args.url, args.lease_file)


if __name__ == "__main__":
    main()
