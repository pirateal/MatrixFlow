"""Authenticated multi-worker MatrixFlow Agent Fabric relay.

Extends the existing reverse-link WebSocket pattern: workers authenticate with
GitHub Actions OIDC, the operator uses a random private session-path credential,
and the controller routes bounded typed events. Memory/feedback are journaled in
SQLite for the lifetime of the coordinator process. Nothing sends game input.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import websockets

from agent_protocol import make_event, validate_event

ROLES = ("vision", "spatial", "reasoning", "planner")
TIERS = ("primary", "standby")
REQUIRED = set(ROLES)
WORKFLOW_REF = os.environ["GITHUB_WORKFLOW_REF"]
RUN_ID = str(os.environ["GITHUB_RUN_ID"])
REPOSITORY = os.environ.get("GITHUB_REPOSITORY", "pirateal/MatrixFlow")
SESSION_PATH = "/" + os.environ["MF_FABRIC_PATH"].strip("/")
STOP_TOKEN = os.environ.get("MF_FABRIC_STOP_TOKEN", "test-only-stop-token")
STOP_EVENT = asyncio.Event()
OIDC_ISSUER = "https://token.actions.githubusercontent.com"
OIDC_JWKS_URL = OIDC_ISSUER + "/.well-known/jwks"
OIDC_JWKS = None
VALID_TOKENS: dict[str, float] = {}
LAST_REASONING_AT: dict[str, float] = {}
LAST_REASONING_SIGNATURE: dict[str, tuple] = {}
CLIENTS: dict[str, dict[str, dict[str, Any]]] = {
    role: {tier: {} for tier in TIERS} for role in ROLES
}
SEND_LOCKS: dict[str, asyncio.Lock] = {}
LOCK = asyncio.Lock()
PENDING: dict[str, dict[str, Any]] = {}
MAX_PENDING = 8
FRAME_TIMEOUT = 90.0
STARTED_AT = time.time()
METRICS = {
    "frames_received": 0, "frames_completed": 0, "frames_failed": 0,
    "reasoning_completed": 0, "proposals_created": 0, "actions_approved": 0,
    "feedback_received": 0, "worker_failovers": 0,
}
DB_PATH = Path(os.environ.get("MF_FABRIC_DB", "/tmp/mf-agent-fabric/state.sqlite3"))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def db() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def init_db() -> None:
    with db() as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("""CREATE TABLE IF NOT EXISTS observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
            frame_id TEXT NOT NULL, created REAL NOT NULL, summary TEXT,
            object_count INTEGER NOT NULL, objects_json TEXT NOT NULL,
            reasoning TEXT DEFAULT ''
        )""")
        con.execute("""CREATE INDEX IF NOT EXISTS observations_session
            ON observations(session_id, id DESC)""")
        con.execute("""CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
            frame_id TEXT, created REAL NOT NULL, outcome TEXT NOT NULL,
            note TEXT DEFAULT '', payload_json TEXT NOT NULL
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS proposals (
            proposal_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
            frame_id TEXT NOT NULL, created REAL NOT NULL, status TEXT NOT NULL,
            tool TEXT NOT NULL, arguments_json TEXT NOT NULL, payload_json TEXT NOT NULL
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS event_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL NOT NULL,
            session_id TEXT, task_id TEXT, event_type TEXT NOT NULL,
            source TEXT NOT NULL, destination TEXT NOT NULL, payload_json TEXT NOT NULL
        )""")


def record_event(event_type: str, source: str, destination: str,
                 session_id: str, task_id: str, payload: dict[str, Any]) -> None:
    # Image bytes and bearer credentials are deliberately never put in this journal.
    safe = {k: v for k, v in payload.items() if k not in {
        "image", "endpoint", "url", "token", "identity_token", "authorization",
        "credential", "password",
    }}
    text = json.dumps(safe, ensure_ascii=False, separators=(",", ":"))
    if len(text) > 64_000:
        text = text[:64_000]
    with db() as con:
        con.execute(
            "INSERT INTO event_log(created,session_id,task_id,event_type,source,destination,payload_json) VALUES(?,?,?,?,?,?,?)",
            (time.time(), session_id, task_id, event_type, source, destination, text),
        )
        con.execute("DELETE FROM event_log WHERE id NOT IN (SELECT id FROM event_log ORDER BY id DESC LIMIT 5000)")


def recent_memory(session_id: str, limit: int = 8) -> dict[str, Any]:
    with db() as con:
        rows = con.execute(
            "SELECT frame_id,created,summary,object_count,objects_json,reasoning FROM observations WHERE session_id=? ORDER BY id DESC LIMIT ?",
            (session_id, max(1, min(limit, 20))),
        ).fetchall()
        feedback = con.execute(
            "SELECT outcome,COUNT(*) AS n FROM feedback WHERE session_id=? GROUP BY outcome",
            (session_id,),
        ).fetchall()
    return {
        "recent_observations": [
            {"frame_id": r["frame_id"], "summary": r["summary"],
             "object_count": r["object_count"], "reasoning": r["reasoning"]}
            for r in reversed(rows)
        ],
        "feedback_counts": {r["outcome"]: r["n"] for r in feedback},
    }


def status_message() -> dict[str, Any]:
    modules = {}
    for role in ROLES:
        entries = []
        for tier in TIERS:
            entries.extend(CLIENTS[role][tier].values())
        ready = [item for item in entries if item.get("ready")]
        primary = [item for item in ready if item["tier"] == "primary"]
        standby = [item for item in ready if item["tier"] == "standby"]
        modules[role] = {
            "ready": bool(primary or standby),
            "connected": bool(entries),
            "model": ", ".join(sorted({str(x.get("model", "unknown")) for x in ready})) or "not ready",
            "last_seen": max((x.get("last_seen", 0) for x in entries), default=0),
            "capabilities": sorted({cap for x in ready for cap in x.get("capabilities", [])}),
            "primary_ready": len(primary),
            "standby_ready": len(standby),
            "active_tier": "primary" if primary else "standby" if standby else "offline",
        }
    return {"type": "module_status", "protocol": 2, "modules": modules,
            "controller": {"memory": "sqlite-wal", "event_protocol": 1, "tiers": list(TIERS)}}


async def send_ws(ws, message: dict) -> bool:
    try:
        await asyncio.wait_for(ws.send(json.dumps(message, separators=(",", ":"))), timeout=8)
        return True
    except (asyncio.TimeoutError, websockets.ConnectionClosed, OSError):
        return False


def live_workers(role: str) -> list[dict[str, Any]]:
    for tier in TIERS:
        peers = [p for p in CLIENTS[role][tier].values()
                 if p.get("ready") and not p["ws"].closed]
        if peers:
            # Active primaries always win; warm standbys are promoted by routing
            # only when no ready primary remains.
            return sorted(peers, key=lambda p: (p.get("inflight", 0), p["worker_id"]))
    return []


async def send_to(role: str, message: dict) -> bool:
    peers = live_workers(role)
    if not peers:
        return False
    for peer in peers:
        if await send_ws(peer["ws"], message):
            peer["inflight"] = max(0, peer.get("inflight", 0) + 1)
            return True
    return False


def complete_inflight(role: str) -> None:
    peers = live_workers(role)
    if peers:
        peers[0]["inflight"] = max(0, peers[0].get("inflight", 0) - 1)


def verify_worker_identity(token: str, role: str, tier: str) -> bool:
    global OIDC_JWKS
    if not isinstance(token, str) or not token or role not in ROLES or tier not in TIERS:
        return False
    fingerprint = hashlib.sha256(token.encode("utf-8")).hexdigest()
    cache_key = f"{fingerprint}:{role}:{tier}"
    if VALID_TOKENS.get(cache_key, 0) > time.time():
        return True
    try:
        import jwt
        if OIDC_JWKS is None:
            OIDC_JWKS = jwt.PyJWKClient(OIDC_JWKS_URL)
        signing_key = OIDC_JWKS.get_signing_key_from_jwt(token)
        audience = f"matrixflow-agent-fabric-{role}-{tier}-v1"
        claims = jwt.decode(
            token, signing_key.key, algorithms=["RS256"], audience=audience,
            issuer=OIDC_ISSUER,
            options={"require": ["exp", "iat", "iss", "aud", "sub"]},
        )
        if (
            claims.get("repository") != REPOSITORY
            or claims.get("workflow_ref") != WORKFLOW_REF
            or str(claims.get("run_id")) != RUN_ID
            or float(claims["exp"]) <= time.time()
        ):
            return False
        VALID_TOKENS[cache_key] = float(claims["exp"])
        return True
    except Exception as exc:
        print(f"OIDC_REJECT role={role} tier={tier} error={type(exc).__name__}", flush=True)
        return False


async def fail_pending(key: str, stage: str, reason: str) -> None:
    pending = PENDING.pop(key, None)
    if pending is None:
        return
    METRICS["frames_failed"] += 1
    await send_agent(pending["session_id"], {
        "type": "delivery_error", "frame_id": pending["frame_id"],
        "stage": stage, "reason": reason,
    })


async def send_agent(session_id: str, message: dict) -> bool:
    peer = CLIENTS["agent"].get(session_id) if "agent" in CLIENTS else None
    if peer is None or peer.closed:
        return False
    return await send_ws(peer, message)


async def health_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        request = await asyncio.wait_for(reader.readline(), timeout=2)
        headers = []
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=2)
            if line in (b"\r\n", b"\n", b""):
                break
            headers.append(line.decode("latin1").strip().casefold())
        if request.startswith(b"POST /shutdown "):
            expected = ("x-mf-fabric-stop: " + STOP_TOKEN).casefold()
            if expected not in headers:
                writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                await writer.drain()
                return
            for role in ROLES:
                for tier in TIERS:
                    for peer in list(CLIENTS[role][tier].values()):
                        await send_ws(peer["ws"], {"type": "server_shutdown"})
            for agent_peer in list(CLIENTS.get("agent", {}).values()):
                await send_ws(agent_peer, {"type": "server_shutdown"})
            STOP_EVENT.set()
            writer.write(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
            return
        roles = status_message()["modules"]
        primary_ready = all(roles[r]["primary_ready"] > 0 for r in ROLES)
        standby_ready = all(roles[r]["standby_ready"] > 0 for r in ROLES)
        state = "ready" if primary_ready and standby_ready else "booting"
        body = json.dumps({
            "status": state, "required_roles": sorted(REQUIRED),
            "primary_ready": {r: roles[r]["primary_ready"] for r in ROLES},
            "standby_ready": {r: roles[r]["standby_ready"] for r in ROLES},
            "modules": roles, "pending_tasks": len(PENDING),
            "metrics": METRICS, "uptime_seconds": round(time.time() - STARTED_AT, 1),
            "memory_store": str(DB_PATH.name),
        }).encode()
        status = b"200 OK" if state == "ready" else b"503 Service Unavailable"
        writer.write(
            b"HTTP/1.1 " + status + b"\r\nContent-Type: application/json\r\n"
            + b"Cache-Control: no-store\r\nConnection: close\r\nContent-Length: "
            + str(len(body)).encode() + b"\r\n\r\n" + body
        )
        await writer.drain()
    except Exception:
        pass
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


async def route_to_reasoning(pending: dict[str, Any], scene: dict[str, Any]) -> None:
    session_id = pending["session_id"]
    tracks = scene.get("objects") if isinstance(scene.get("objects"), list) else []
    signature = tuple(sorted(
        (str(o.get("track_id", "")), str(o.get("class", "")), str(o.get("relative_region", "")))
        for o in tracks if isinstance(o, dict)
    ))
    now = time.time()
    changed = signature != LAST_REASONING_SIGNATURE.get(session_id)
    elapsed = now - LAST_REASONING_AT.get(session_id, 0.0)
    # Avoid invoking the LLM for every camera frame. Run on meaningful scene changes
    # or at a 12-second refresh interval, while perception continues at frame rate.
    if not changed and elapsed < 12.0:
        await send_agent(session_id, {"type": "decision", "payload": {
            "frame_id": pending["frame_id"], "reasoning_status": "throttled",
            "summary": "No material track or region change; retained recent reasoning and updated scene memory.",
        }})
        PENDING.pop(session_id + ":" + str(pending["frame_id"]), None)
        return
    LAST_REASONING_AT[session_id] = now
    LAST_REASONING_SIGNATURE[session_id] = signature
    event = make_event(
        "reasoning_request", "spatial", "reasoning", session_id,
        str(pending["frame_id"]), str(pending["trace_id"]), pending["sequence"],
        {"scene": scene, "objective": pending.get("objective", ""),
         "memory": recent_memory(session_id)},
        priority=4, expires_after_ms=60_000,
    )
    pending["stage"] = "reasoning"
    if not await send_to("reasoning", event):
        # Keep perception useful even if optional AI reasoning is offline.
        await send_agent(session_id, {
            "type": "decision", "payload": {
                "frame_id": pending["frame_id"],
                "summary": "Reasoning worker is unavailable; showing verified perception only.",
                "reasoning_status": "unavailable",
            },
        })
        PENDING.pop(session_id + ":" + str(pending["frame_id"]), None)


async def route_to_planner(pending: dict[str, Any], scene: dict[str, Any],
                           reasoning: dict[str, Any]) -> None:
    event = make_event(
        "plan_request", "reasoning", "planner", pending["session_id"],
        str(pending["frame_id"]), str(pending["trace_id"]), pending["sequence"],
        {"scene": scene, "reasoning": reasoning,
         "objective": pending.get("objective", ""),
         "memory": recent_memory(pending["session_id"])},
        priority=4, expires_after_ms=60_000,
    )
    pending["stage"] = "planning"
    if not await send_to("planner", event):
        await send_agent(pending["session_id"], {
            "type": "decision", "payload": {
                "frame_id": pending["frame_id"], "planner_status": "unavailable",
                "summary": "Planning worker is unavailable; no action will be taken.",
            },
        })
        PENDING.pop(pending["session_id"] + ":" + str(pending["frame_id"]), None)


async def handle_agent_message(session_id: str, msg: dict) -> None:
    kind = msg.get("type")
    if kind == "status_request":
        await send_agent(session_id, status_message())
        return
    if kind == "ping":
        await send_agent(session_id, {"type": "pong", "time": time.time()})
        return
    if kind == "frame":
        frame_id = msg.get("frame_id")
        if frame_id is None or len(str(frame_id)) > 80 or not isinstance(msg.get("image"), str):
            await send_agent(session_id, {"type": "delivery_error", "frame_id": frame_id,
                                          "stage": "validation", "reason": "invalid_frame"})
            return
        key = session_id + ":" + str(frame_id)
        if key in PENDING or len(PENDING) >= MAX_PENDING:
            await send_agent(session_id, {"type": "delivery_error", "frame_id": frame_id,
                                          "stage": "queue", "reason": "duplicate_or_backpressure"})
            return
        pending = {
            "session_id": session_id, "frame_id": frame_id, "created": time.time(),
            "stage": "vision", "objective": str(msg.get("goal", ""))[:500],
            "trace_id": str(msg.get("trace_id") or key), "sequence": int(msg.get("frame_id") or 0),
        }
        PENDING[key] = pending
        METRICS["frames_received"] += 1
        if not await send_to("vision", msg):
            await fail_pending(key, "vision", "no_ready_vision_worker")
        return
    if kind == "operator_feedback":
        record = msg.get("payload") if isinstance(msg.get("payload"), dict) else msg
        outcome = str(record.get("outcome", "unclear"))
        if outcome not in {"prediction matched", "prediction incorrect", "unclear",
                           "matched", "incorrect"}:
            outcome = "unclear"
        with db() as con:
            con.execute(
                "INSERT INTO feedback(session_id,frame_id,created,outcome,note,payload_json) VALUES(?,?,?,?,?,?)",
                (session_id, str(record.get("frame_id") or ""),
                 time.time(), outcome, str(record.get("note", ""))[:1000],
                 json.dumps(record, ensure_ascii=False)[:32_000]),
            )
        METRICS["feedback_received"] += 1
        recent = recent_memory(session_id)
        event = make_event("operator_feedback", "agent", "planner", session_id,
                           str(record.get("frame_id") or "feedback"),
                           str(record.get("trace_id") or "feedback"), METRICS["feedback_received"],
                           {"outcome": outcome, "note": str(record.get("note", ""))[:1000],
                            "memory": recent}, priority=2, expires_after_ms=60_000)
        await send_to("planner", event)
        await send_agent(session_id, {"type": "feedback_result", "payload": {
            "status": "recorded", "outcome": outcome,
            "feedback_counts": recent.get("feedback_counts", {}),
            "effect": "evaluation_only_no_automatic_model_training",
        }})
        return
    if kind == "action_approval":
        proposal_id = str(msg.get("proposal_id", ""))
        decision = str(msg.get("decision", ""))
        with db() as con:
            proposal = con.execute(
                "SELECT * FROM proposals WHERE proposal_id=? AND session_id=?",
                (proposal_id, session_id),
            ).fetchone()
            if proposal is None or proposal["status"] != "pending":
                await send_agent(session_id, {"type": "action_result", "payload": {
                    "proposal_id": proposal_id, "status": "rejected",
                    "reason": "unknown_or_already_handled_proposal",
                }})
                return
            if decision == "reject":
                con.execute("UPDATE proposals SET status='rejected' WHERE proposal_id=?", (proposal_id,))
                await send_agent(session_id, {"type": "action_result", "payload": {
                    "proposal_id": proposal_id, "status": "rejected_by_operator",
                }})
                return
            if decision != "approve":
                await send_agent(session_id, {"type": "protocol_error", "reason": "invalid_action_decision"})
                return
            if proposal["tool"] not in {"focus_track", "bookmark_scene", "request_observation"}:
                con.execute("UPDATE proposals SET status='blocked' WHERE proposal_id=?", (proposal_id,))
                await send_agent(session_id, {"type": "action_result", "payload": {
                    "proposal_id": proposal_id, "status": "blocked", "reason": "tool_not_allowlisted",
                }})
                return
            con.execute("UPDATE proposals SET status='approved' WHERE proposal_id=?", (proposal_id,))
        payload = {
            "proposal_id": proposal_id, "tool": proposal["tool"],
            "arguments": json.loads(proposal["arguments_json"]),
            "frame_id": proposal["frame_id"], "session_id": session_id,
        }
        event = make_event("action_approval", "agent", "planner", session_id,
                           str(proposal["frame_id"]), proposal_id, 1, payload,
                           priority=1, expires_after_ms=30_000)
        if not await send_to("planner", event):
            await send_agent(session_id, {"type": "action_result", "payload": {
                "proposal_id": proposal_id, "status": "approved_not_executed",
                "reason": "planner_unavailable",
            }})
        else:
            METRICS["actions_approved"] += 1
        return
    if kind == "mf_event":
        try:
            event = validate_event(msg)
        except ValueError as exc:
            await send_agent(session_id, {"type": "protocol_error", "reason": str(exc)[:200]})
            return
        if event["source"] != "agent":
            await send_agent(session_id, {"type": "protocol_error", "reason": "agent_source_mismatch"})
            return
        event["session_id"] = session_id
        if not await send_to(event["destination"], event):
            await send_agent(session_id, {"type": "task_error", "payload": {
                "event_id": event["event_id"], "reason": "destination_unavailable",
            }})
        return
    await send_agent(session_id, {"type": "protocol_error", "reason": "unsupported_agent_message"})


async def handle_worker_message(role: str, tier: str, worker_id: str,
                                msg: dict) -> None:
    kind = msg.get("type")
    peer = CLIENTS[role][tier].get(worker_id)
    if peer is None:
        return
    peer["last_seen"] = time.time()
    if kind == "ready":
        peer["ready"] = True
        peer["model"] = str(msg.get("model", "unspecified"))[:100]
        peer["capabilities"] = [str(x)[:80] for x in msg.get("capabilities", [])[:40]]
        print(f"FABRIC_WORKER_READY role={role} tier={tier} model={peer['model']}", flush=True)
        if role == "planner":
            for agent_session in list(CLIENTS.get("agent", {})):
                await send_agent(agent_session, status_message())
        return

    if kind == "frame_received" and role == "vision":
        for key, pending in PENDING.items():
            if str(pending["frame_id"]) == str(msg.get("frame_id")):
                pending["stage"] = "vision_processing"
                await send_agent(pending["session_id"], {
                    "type": "frame_accepted", "frame_id": pending["frame_id"],
                    "stage": "vision_received",
                })
                break
        return

    if kind == "detections" and role == "vision":
        complete_inflight("vision")
        payload = msg.get("payload") or {}
        frame_id = str(payload.get("frame_id"))
        match = next(((k, v) for k, v in PENDING.items()
                      if str(v["frame_id"]) == frame_id), None)
        if match is None:
            return
        key, pending = match
        pending["stage"] = "spatial"
        if not await send_to("spatial", {"type": "detections", "payload": payload}):
            await fail_pending(key, "spatial", "no_ready_spatial_worker")
        return

    if kind == "frame_error" and role in {"vision", "spatial"}:
        frame_id = str(msg.get("frame_id"))
        match = next((k for k, v in PENDING.items() if str(v["frame_id"]) == frame_id), None)
        if match:
            await fail_pending(match, role, str(msg.get("reason", "worker_error"))[:200])
        return

    if kind == "scene_result" and role == "spatial":
        complete_inflight("spatial")
        payload = msg.get("payload") or {}
        frame_id = str(payload.get("frame_id"))
        match = next(((k, v) for k, v in PENDING.items()
                      if str(v["frame_id"]) == frame_id), None)
        if match is None:
            return
        key, pending = match
        pending["stage"] = "scene_complete"
        payload["session_id"] = pending["session_id"]
        payload["pipeline_ms"] = round((time.time() - pending["created"]) * 1000, 1)
        objects = payload.get("objects") if isinstance(payload.get("objects"), list) else []
        with db() as con:
            con.execute(
                "INSERT INTO observations(session_id,frame_id,created,summary,object_count,objects_json) VALUES(?,?,?,?,?,?)",
                (pending["session_id"], frame_id, time.time(),
                 str(payload.get("summary", ""))[:1000], len(objects),
                 json.dumps(objects[:200], ensure_ascii=False)[:64_000]),
            )
        record_event("scene_state", "spatial", "agent", pending["session_id"],
                     frame_id, {"summary": payload.get("summary"), "object_count": len(objects)})
        METRICS["frames_completed"] += 1
        await send_agent(pending["session_id"], {"type": "scene_result", "payload": payload})
        await route_to_reasoning(pending, payload)
        return

    if kind == "mf_event":
        try:
            event = validate_event(msg)
        except ValueError as exc:
            print(f"FABRIC_INVALID_EVENT role={role} error={exc}", flush=True)
            return
        if event["source"] != role:
            print(f"FABRIC_SOURCE_MISMATCH role={role}", flush=True)
            return
        session_id = event["session_id"]
        task_id = event["task_id"]
        match = next(((k, v) for k, v in PENDING.items()
                      if str(v["frame_id"]) == task_id and v["session_id"] == session_id), None)

        if role == "reasoning" and event["event_type"] == "reasoning_result":
            complete_inflight("reasoning")
            if match is None:
                return
            key, pending = match
            result = event["payload"]
            with db() as con:
                con.execute(
                    "UPDATE observations SET reasoning=? WHERE session_id=? AND frame_id=?",
                    (str(result.get("summary", ""))[:2500], session_id, task_id),
                )
            METRICS["reasoning_completed"] += 1
            await send_agent(session_id, {"type": "decision", "payload": {
                "frame_id": pending["frame_id"], "summary": result.get("summary", ""),
                "reasoning_status": result.get("status", "complete"),
                "uncertainty": result.get("uncertainty", []),
            }})
            await route_to_planner(pending, pending_scene_from_memory(session_id, task_id), result)
            return

        if role == "planner" and event["event_type"] == "agent_proposal":
            complete_inflight("planner")
            payload = event["payload"]
            proposal_id = str(payload.get("proposal_id", ""))
            tool = str(payload.get("tool", ""))
            arguments = payload.get("arguments") if isinstance(payload.get("arguments"), dict) else {}
            if not proposal_id or tool not in {"focus_track", "bookmark_scene", "request_observation"}:
                return
            with db() as con:
                con.execute(
                    "INSERT OR REPLACE INTO proposals(proposal_id,session_id,frame_id,created,status,tool,arguments_json,payload_json) VALUES(?,?,?,?,?,?,?,?)",
                    (proposal_id, session_id, task_id, time.time(), "pending", tool,
                     json.dumps(arguments), json.dumps(payload)[:24_000]),
                )
            METRICS["proposals_created"] += 1
            await send_agent(session_id, {"type": "agent_proposal", "payload": payload})
            PENDING.pop(session_id + ":" + str(task_id), None)
            return

        if role == "planner" and event["event_type"] == "action_result":
            complete_inflight("planner")
            await send_agent(session_id, {"type": "action_result", "payload": event["payload"]})
            with db() as con:
                con.execute("UPDATE proposals SET status='executed' WHERE proposal_id=?",
                            (str(event["payload"].get("proposal_id", "")),))
            return

        if role == "planner" and event["event_type"] == "feedback_result":
            complete_inflight("planner")
            await send_agent(session_id, {"type": "feedback_result", "payload": event["payload"]})
            return

        if role == "planner" and event["event_type"] == "reasoning_result":
            await send_agent(session_id, {"type": "decision", "payload": event["payload"]})
            return


def pending_scene_from_memory(session_id: str, frame_id: str) -> dict[str, Any]:
    with db() as con:
        row = con.execute(
            "SELECT summary,object_count,objects_json,reasoning FROM observations WHERE session_id=? AND frame_id=? ORDER BY id DESC LIMIT 1",
            (session_id, frame_id),
        ).fetchone()
    if row is None:
        return {"frame_id": frame_id, "objects": []}
    return {"frame_id": frame_id, "summary": row["summary"],
            "object_count": row["object_count"], "objects": json.loads(row["objects_json"])}


async def watchdog() -> None:
    while True:
        await asyncio.sleep(5)
        now = time.time()
        for key, pending in list(PENDING.items()):
            if now - pending["created"] > FRAME_TIMEOUT:
                await fail_pending(key, pending.get("stage", "pipeline"), "task_deadline_exceeded")


async def handler(ws):
    role = None
    tier = None
    worker_id = None
    registered = False
    session_id = None
    try:
        path = getattr(ws, "path", "").split("?", 1)[0].rstrip("/")
        if path != SESSION_PATH:
            await ws.close(code=1008, reason="invalid session path")
            return
        hello = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
        role = str(hello.get("role", ""))
        protocol = int(hello.get("protocol", 0))
        if protocol not in {1, 2}:
            await ws.close(code=1008, reason="unsupported protocol")
            return
        if role == "agent":
            if session_id is not None:
                await ws.close(code=1008, reason="invalid agent")
                return
            session_id = str(hello.get("session_id") or f"agent-{int(time.time())}")
            if session_id in CLIENTS.setdefault("agent", {}):
                await ws.close(code=1013, reason="agent session already connected")
                return
            CLIENTS["agent"][session_id] = ws
        elif role in ROLES:
            tier = str(hello.get("tier", ""))
            worker_id = str(hello.get("worker_id", ""))[:100]
            if tier not in TIERS or not worker_id:
                await ws.close(code=1008, reason="worker tier or id missing")
                return
            if not verify_worker_identity(str(hello.get("identity_token", "")), role, tier):
                await ws.close(code=1008, reason="worker authentication failed")
                return
            async with LOCK:
                if worker_id in CLIENTS[role][tier]:
                    await ws.close(code=1013, reason="worker id already connected")
                    return
                CLIENTS[role][tier][worker_id] = {
                    "ws": ws, "worker_id": worker_id, "role": role, "tier": tier,
                    "ready": False, "model": "loading", "capabilities": [],
                    "last_seen": time.time(), "inflight": 0,
                }
            registered = True
        else:
            await ws.close(code=1008, reason="unknown role")
            return

        await send_ws(ws, {"type": "registered", "role": role, "protocol": 2,
                           "session_id": session_id, "tier": tier})
        print(f"FABRIC_CONNECTED role={role} tier={tier or 'operator'}", flush=True)
        if role == "agent":
            await send_agent(session_id, status_message())
        else:
            for agent_session in list(CLIENTS.get("agent", {})):
                await send_agent(agent_session, status_message())

        async for raw in ws:
            if len(raw) > 18 * 1024 * 1024:
                await send_ws(ws, {"type": "protocol_error", "reason": "message_too_large"})
                continue
            try:
                msg = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                await send_ws(ws, {"type": "protocol_error", "reason": "invalid_json"})
                continue
            if role == "agent":
                await handle_agent_message(session_id, msg)
            else:
                await handle_worker_message(role, tier, worker_id, msg)

    except (asyncio.TimeoutError, websockets.ConnectionClosed):
        pass
    except Exception as exc:
        print(f"FABRIC_HANDLER_ERROR role={role} error={type(exc).__name__}: {str(exc)[:180]}", flush=True)
    finally:
        if role == "agent" and session_id is not None:
            if CLIENTS.get("agent", {}).get(session_id) is ws:
                CLIENTS["agent"].pop(session_id, None)
            for key, pending in list(PENDING.items()):
                if pending.get("session_id") == session_id:
                    PENDING.pop(key, None)
        elif registered and role in ROLES and tier and worker_id:
            async with LOCK:
                peer = CLIENTS[role][tier].get(worker_id)
                if peer and peer.get("ws") is ws:
                    CLIENTS[role][tier].pop(worker_id, None)
                    if tier == "primary" and live_workers(role):
                        METRICS["worker_failovers"] += 1
            print(f"FABRIC_DISCONNECTED role={role} tier={tier}", flush=True)
            for agent_session in list(CLIENTS.get("agent", {})):
                await send_agent(agent_session, status_message())


async def main() -> None:
    init_db()
    health = await asyncio.start_server(health_handler, "127.0.0.1", 8766)
    watchdog_task = asyncio.create_task(watchdog())
    try:
        async with websockets.serve(
            handler, "127.0.0.1", 8765, max_size=20 * 1024 * 1024,
            max_queue=16, ping_interval=20, ping_timeout=20,
            close_timeout=5, compression=None,
        ):
            print("MF_AGENT_FABRIC_READY port=8765 health=8766 protocol=2 oidc=session-path", flush=True)
            async with health:
                await STOP_EVENT.wait()
    finally:
        watchdog_task.cancel()
        await asyncio.gather(watchdog_task, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(main())
