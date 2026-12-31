import asyncio
import json
import os
import time

import websockets

CLIENTS = {}
READY = {}
LOCK = asyncio.Lock()
SEND_LOCKS = {role: asyncio.Lock() for role in ("agent", "vision", "spatial")}
EXPECTED_PATH = "/" + os.environ["MF_EI_PATH"].strip("/")
REQUIRED = {"vision", "spatial"}


def status_message():
    return {
        "type": "module_status",
        "protocol": 1,
        "modules": {
            role: {
                "ready": bool(READY.get(role)),
                "connected": bool(CLIENTS.get(role) and not CLIENTS[role].closed),
            }
            for role in sorted(REQUIRED)
        },
    }


async def send_to(role, message):
    async with LOCK:
        ws = CLIENTS.get(role)
    if ws is None or ws.closed:
        return False
    try:
        async with SEND_LOCKS[role]:
            if ws.closed:
                return False
            await ws.send(json.dumps(message))
        return True
    except websockets.ConnectionClosed:
        return False


async def send_agent_status():
    async with LOCK:
        message = status_message()
    await send_to("agent", message)


async def health_handler(reader, writer):
    try:
        await asyncio.wait_for(reader.readline(), timeout=2)
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=2)
            if line in (b"\r\n", b"\n", b""):
                break
        async with LOCK:
            ready = sorted(role for role in REQUIRED if READY.get(role))
        obj = {
            "status": "ready" if set(ready) == REQUIRED else "booting",
            "required": sorted(REQUIRED), "ready": ready,
            "missing": sorted(REQUIRED - set(ready)),
        }
        body = json.dumps(obj).encode()
        status = b"200 OK" if obj["status"] == "ready" else b"503 Service Unavailable"
        writer.write(
            b"HTTP/1.1 " + status + b"\r\nContent-Type: application/json\r\n"
            + b"Connection: close\r\nContent-Length: " + str(len(body)).encode()
            + b"\r\n\r\n" + body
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


async def handler(ws):
    role = None
    try:
        path = getattr(ws, "path", "").split("?", 1)[0].rstrip("/")
        if path != EXPECTED_PATH:
            await ws.close(code=1008, reason="invalid session URL")
            return

        hello = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
        role = hello.get("role")
        if role not in {"agent", "vision", "spatial"}:
            await ws.close(code=1008, reason="invalid role")
            return

        async with LOCK:
            previous = CLIENTS.get(role)
            if previous is not None and not previous.closed:
                await ws.close(code=1013, reason="role already connected; retry shortly")
                return
            CLIENTS[role] = ws

        await ws.send(json.dumps({
            "type": "registered", "role": role, "protocol": 1,
            "server_time": time.time(),
        }))
        print(f"RELAY_CONNECTED role={role}", flush=True)
        await send_agent_status()

        async for raw in ws:
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await ws.send(json.dumps({"type": "protocol_error", "reason": "invalid_json"}))
                continue

            if msg.get("type") == "ping":
                await ws.send(json.dumps({
                    "type": "pong", "time": time.time(),
                    "role": role,
                }))
                continue

            if msg.get("type") == "status_request" and role == "agent":
                await ws.send(json.dumps(status_message()))
                continue

            if msg.get("type") == "ready" and role in REQUIRED:
                async with LOCK:
                    READY[role] = True
                print(f"RELAY_MODULE_READY role={role} model={msg.get('model')}", flush=True)
                await send_agent_status()
                continue

            if msg.get("type") == "frame" and role == "agent":
                async with LOCK:
                    vision = CLIENTS.get("vision")
                    vision_ready = bool(READY.get("vision"))
                if vision is None or vision.closed or not vision_ready:
                    await send_to("agent", {
                        "type": "delivery_error", "frame_id": msg.get("frame_id"),
                        "stage": "vision", "reason": "vision_worker_not_ready",
                    })
                else:
                    await vision.send(json.dumps(msg))
                    await send_to("agent", {
                        "type": "frame_accepted", "frame_id": msg.get("frame_id"),
                    })
                continue

            if msg.get("type") == "detections" and role == "vision":
                async with LOCK:
                    spatial = CLIENTS.get("spatial")
                    spatial_ready = bool(READY.get("spatial"))
                if spatial is None or spatial.closed or not spatial_ready:
                    print("RELAY_DROP detections: spatial unavailable", flush=True)
                else:
                    await send_to("spatial", {
                        "type": "detections", "payload": msg.get("payload", {}),
                    })
                continue

            if msg.get("type") == "scene_result" and role == "spatial":
                async with LOCK:
                    agent = CLIENTS.get("agent")
                if agent is not None and not agent.closed:
                    await send_to("agent", msg)
                continue

    except (asyncio.TimeoutError, websockets.ConnectionClosed):
        pass
    finally:
        if role:
            async with LOCK:
                if CLIENTS.get(role) is ws:
                    CLIENTS.pop(role, None)
                if role in REQUIRED:
                    READY.pop(role, None)
            print(f"RELAY_DISCONNECTED role={role}", flush=True)
            await send_agent_status()


async def main():
    health = await asyncio.start_server(health_handler, "127.0.0.1", 8766)
    async with websockets.serve(
        handler, "127.0.0.1", 8765, max_size=20 * 1024 * 1024,
        ping_interval=20, ping_timeout=20, close_timeout=5,
    ):
        print("MF_EI_RELAY_READY port=8765 health=8766", flush=True)
        async with health:
            await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
