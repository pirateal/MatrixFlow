import asyncio
import hashlib
import hmac
import json
import os
import time

import websockets

ROLES = {"agent", "vision", "spatial", "scene", "reasoning", "feedback"}
WORKER_ROLES = ROLES - {"agent"}
REQUIRED = {"vision", "spatial"}
CLIENTS = {}
READY = {}
READY_META = {}
LAST_SEEN = {}
SEND_LOCKS = {role: asyncio.Lock() for role in ROLES}
LOCK = asyncio.Lock()
PENDING = {}
MAX_PENDING = 4
FRAME_TIMEOUT = 60.0
STARTED_AT = time.time()
METRICS = {"frames_received": 0, "frames_completed": 0, "frames_failed": 0}
SESSION_PATH = "/" + os.environ["MF_EI_PATH"].strip("/")
RUN_ID = str(os.environ["GITHUB_RUN_ID"])
WORKFLOW_REF = os.environ.get(
    "GITHUB_WORKFLOW_REF",
    "pirateal/MatrixFlow/.github/workflows/matrixflow-embodied-live-url-auth.yml@refs/heads/embodied-live-url-auth",
)
OIDC_AUDIENCE_PREFIX = "matrixflow-dayz-"
OIDC_ISSUER = "https://token.actions.githubusercontent.com"
OIDC_JWKS_URL = OIDC_ISSUER + "/.well-known/jwks"
OIDC_JWKS = None
VALID_TOKENS = {}


def status_message():
    modules = {}
    for role in sorted(WORKER_ROLES):
        connected = bool(CLIENTS.get(role) and not CLIENTS[role].closed)
        modules[role] = {
            "ready": bool(READY.get(role)) and connected,
            "connected": connected,
            "model": READY_META.get(role, {}).get("model"),
            "last_seen": LAST_SEEN.get(role),
            "capabilities": READY_META.get(role, {}).get("capabilities", []),
        }
    return {"type": "module_status", "protocol": 1, "modules": modules}


def verify_worker_identity(token, role):
    global OIDC_JWKS
    if not isinstance(token, str) or not token or role not in WORKER_ROLES:
        return False
    fingerprint = hashlib.sha256(token.encode("utf-8")).hexdigest()
    cached_expiry = VALID_TOKENS.get(fingerprint)
    if cached_expiry is not None and cached_expiry > time.time():
        return True
    try:
        import jwt
        if OIDC_JWKS is None:
            OIDC_JWKS = jwt.PyJWKClient(OIDC_JWKS_URL)
        signing_key = OIDC_JWKS.get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            audience=OIDC_AUDIENCE_PREFIX + role + "-v1",
            issuer=OIDC_ISSUER,
            options={"require": ["exp", "iat", "iss", "aud", "sub"]},
        )
        valid = (
            claims.get("repository") == "pirateal/MatrixFlow"
            and claims.get("workflow_ref") == WORKFLOW_REF
            and str(claims.get("run_id")) == RUN_ID
        )
        if not valid or float(claims["exp"]) <= time.time():
            return False
        VALID_TOKENS[fingerprint] = float(claims["exp"])
        return True
    except Exception as exc:
        print(f"OIDC_REJECT role={role} error={type(exc).__name__}: {str(exc)[:160]}", flush=True)
        return False


def authenticate_hello(hello, role):
    if role == "agent":
        # The random 256-bit session path is the temporary bearer credential.
        return True
    return verify_worker_identity(hello.get("identity_token"), role)


async def send_to(role, message):
    ws = CLIENTS.get(role)
    if ws is None or ws.closed:
        return False
    try:
        async with SEND_LOCKS[role]:
            if ws.closed:
                return False
            await asyncio.wait_for(ws.send(json.dumps(message, separators=(",", ":"))), timeout=5)
        return True
    except (asyncio.TimeoutError, websockets.ConnectionClosed, OSError):
        return False


async def send_agent_status():
    await send_to("agent", status_message())


async def fail_frame(frame_id, stage, reason):
    pending = PENDING.pop(str(frame_id), None)
    if pending is not None:
        METRICS["frames_failed"] += 1
        await send_to("agent", {
            "type": "delivery_error", "frame_id": pending["frame_id"],
            "stage": stage, "reason": reason,
        })


async def health_handler(reader, writer):
    try:
        await asyncio.wait_for(reader.readline(), timeout=2)
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=2)
            if line in (b"\r\n", b"\n", b""):
                break
        ready = sorted(role for role in REQUIRED if READY.get(role) and CLIENTS.get(role) and not CLIENTS[role].closed)
        obj = {
            "status": "ready" if set(ready) == REQUIRED else "booting",
            "required": sorted(REQUIRED), "ready": ready,
            "missing": sorted(REQUIRED - set(ready)),
            "modules": status_message()["modules"],
            "pending_frames": len(PENDING), "metrics": METRICS,
            "uptime_seconds": round(time.time() - STARTED_AT, 1),
        }
        body = json.dumps(obj).encode()
        status = b"200 OK" if obj["status"] == "ready" else b"503 Service Unavailable"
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


async def watchdog():
    while True:
        await asyncio.sleep(5)
        now = time.time()
        expired = [
            (key, value) for key, value in list(PENDING.items())
            if now - value["created"] > FRAME_TIMEOUT
        ]
        for key, value in expired:
            await fail_frame(key, value.get("stage", "pipeline"), "stage_timeout")


async def handler(ws):
    role = None
    registered = False
    try:
        path = getattr(ws, "path", "").split("?", 1)[0].rstrip("/")
        if path != SESSION_PATH:
            await ws.close(code=1008, reason="invalid session path")
            return

        hello = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
        role = hello.get("role")
        if hello.get("protocol") != 1 or role not in ROLES:
            await ws.close(code=1008, reason="unsupported protocol or role")
            return
        if not authenticate_hello(hello, role):
            await ws.close(code=1008, reason="authentication failed")
            print(f"RELAY_AUTH_REJECT role={role}", flush=True)
            return

        async with LOCK:
            previous = CLIENTS.get(role)
            if previous is not None and not previous.closed:
                await ws.close(code=1013, reason="role already connected; retry shortly")
                return
            CLIENTS[role] = ws
            registered = True
            LAST_SEEN[role] = time.time()
            if role in WORKER_ROLES:
                READY.pop(role, None)
                READY_META.pop(role, None)

        await send_to(role, {
            "type": "registered", "role": role, "protocol": 1,
            "server_time": time.time(), "capabilities": ["status", "frame_lifecycle", "role_auth"],
        })
        print(f"RELAY_CONNECTED role={role}", flush=True)
        await send_agent_status()

        async for raw in ws:
            if len(raw) > 18 * 1024 * 1024:
                await send_to(role, {"type": "protocol_error", "reason": "message_too_large"})
                continue
            try:
                msg = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                await send_to(role, {"type": "protocol_error", "reason": "invalid_json"})
                continue
            kind = msg.get("type")
            LAST_SEEN[role] = time.time()

            if kind == "ping":
                await send_to(role, {"type": "pong", "time": time.time(), "role": role})
                continue
            if kind == "status_request" and role == "agent":
                await send_to(role, status_message())
                continue
            if kind == "ready" and role in WORKER_ROLES:
                READY[role] = True
                READY_META[role] = {
                    "model": str(msg.get("model", "unspecified"))[:100],
                    "client": str(msg.get("client", "worker"))[:100],
                    "capabilities": [
                        str(item)[:80] for item in msg.get("capabilities", [])
                        if isinstance(item, (str, int, float))
                    ][:32],
                }
                print(f"RELAY_MODULE_READY role={role} model={READY_META[role]['model']}", flush=True)
                await send_agent_status()
                continue

            if kind == "frame" and role == "agent":
                frame_id = msg.get("frame_id")
                if frame_id is None or len(str(frame_id)) > 80 or not isinstance(msg.get("image"), str):
                    await send_to("agent", {"type": "delivery_error", "frame_id": frame_id, "stage": "validation", "reason": "invalid_frame"})
                    continue
                key = str(frame_id)
                if key in PENDING:
                    await send_to("agent", {"type": "delivery_error", "frame_id": frame_id, "stage": "validation", "reason": "duplicate_frame_id"})
                    continue
                if len(PENDING) >= MAX_PENDING:
                    await send_to("agent", {"type": "delivery_error", "frame_id": frame_id, "stage": "queue", "reason": "backpressure"})
                    continue
                vision = CLIENTS.get("vision")
                if vision is None or vision.closed or not READY.get("vision"):
                    await send_to("agent", {"type": "delivery_error", "frame_id": frame_id, "stage": "vision", "reason": "vision_worker_not_ready"})
                    continue
                PENDING[key] = {"frame_id": frame_id, "created": time.time(), "stage": "queued"}
                METRICS["frames_received"] += 1
                if not await send_to("vision", msg):
                    await fail_frame(key, "vision", "worker_send_failed")
                continue

            if kind == "frame_received" and role == "vision":
                key = str(msg.get("frame_id"))
                pending = PENDING.get(key)
                if pending:
                    pending["stage"] = "vision_processing"
                    await send_to("agent", {"type": "frame_accepted", "frame_id": pending["frame_id"], "stage": "vision_received"})
                continue

            if kind == "frame_error" and role in REQUIRED:
                await fail_frame(msg.get("frame_id"), role, str(msg.get("reason", "worker_error"))[:300])
                continue

            if kind == "detections" and role == "vision":
                payload = msg.get("payload") or {}
                key = str(payload.get("frame_id"))
                pending = PENDING.get(key)
                if not pending:
                    print(f"RELAY_DROP late_detections frame={key}", flush=True)
                    continue
                spatial = CLIENTS.get("spatial")
                if spatial is None or spatial.closed or not READY.get("spatial"):
                    await fail_frame(key, "spatial", "spatial_worker_not_ready")
                    continue
                pending["stage"] = "spatial_processing"
                if not await send_to("spatial", {"type": "detections", "payload": payload}):
                    await fail_frame(key, "spatial", "worker_send_failed")
                continue

            if kind == "scene_result" and role == "spatial":
                payload = msg.get("payload") or {}
                key = str(payload.get("frame_id"))
                pending = PENDING.pop(key, None)
                if not pending:
                    print(f"RELAY_DROP late_scene_result frame={key}", flush=True)
                    continue
                payload["pipeline_ms"] = round((time.time() - pending["created"]) * 1000, 1)
                METRICS["frames_completed"] += 1
                await send_to("agent", {"type": "scene_result", "payload": payload})
                continue

    except (asyncio.TimeoutError, websockets.ConnectionClosed):
        pass
    except Exception as exc:
        print(f"RELAY_HANDLER_ERROR role={role} error={type(exc).__name__}: {exc}", flush=True)
    finally:
        if registered:
            async with LOCK:
                if CLIENTS.get(role) is ws:
                    CLIENTS.pop(role, None)
                if role in WORKER_ROLES:
                    READY.pop(role, None)
                    READY_META.pop(role, None)
            print(f"RELAY_DISCONNECTED role={role}", flush=True)
            if role == "vision":
                for key, pending in list(PENDING.items()):
                    if pending.get("stage") in {"queued", "vision_processing"}:
                        await fail_frame(key, "vision", "vision_worker_disconnected")
            elif role == "spatial":
                for key, pending in list(PENDING.items()):
                    if pending.get("stage") == "spatial_processing":
                        await fail_frame(key, "spatial", "spatial_worker_disconnected")
            elif role == "agent":
                PENDING.clear()
            await send_agent_status()


async def main():
    health = await asyncio.start_server(health_handler, "127.0.0.1", 8766)
    watchdog_task = asyncio.create_task(watchdog())
    try:
        async with websockets.serve(
            handler, "127.0.0.1", 8765, max_size=20 * 1024 * 1024,
            max_queue=8, ping_interval=20, ping_timeout=20, close_timeout=5,
            compression=None,
        ):
            print("MF_EI_RELAY_READY port=8765 health=8766 protocol=1 auth=random-session-path+worker-oidc", flush=True)
            async with health:
                await asyncio.Future()
    finally:
        watchdog_task.cancel()
        await asyncio.gather(watchdog_task, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(main())
