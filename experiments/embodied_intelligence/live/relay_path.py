import asyncio
import json
import os

import websockets

CLIENTS = {}
READY = {}
LOCK = asyncio.Lock()
EXPECTED_PATH = "/" + os.environ["MF_EI_PATH"].strip("/")
REQUIRED = {"vision", "spatial"}


async def health_handler(reader, writer):
    try:
        request = await asyncio.wait_for(reader.readline(), timeout=2)
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=2)
            if line in (b"\r\n", b"\n", b""):
                break
        async with LOCK:
            ready = sorted(role for role in REQUIRED if READY.get(role))
        body_obj = {
            "status": "ready" if set(ready) == REQUIRED else "booting",
            "required": sorted(REQUIRED),
            "ready": ready,
            "missing": sorted(REQUIRED - set(ready))
        }
        body = json.dumps(body_obj).encode()
        status = b"200 OK" if body_obj["status"] == "ready" else b"503 Service Unavailable"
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
        if getattr(ws, "path", "").split("?", 1)[0].rstrip("/") != EXPECTED_PATH:
            await ws.close(code=1008, reason="invalid session URL")
            return

        hello = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
        role = hello.get("role")
        if role not in {"agent", "vision", "spatial"}:
            await ws.close(code=1008, reason="invalid role")
            return

        async with LOCK:
            previous = CLIENTS.get(role)
            if previous is not None and not previous.closed:
                await ws.close(code=1008, reason="role already connected")
                return
            CLIENTS[role] = ws

        await ws.send(json.dumps({"type": "registered", "role": role}))
        print(f"RELAY_CONNECTED role={role}", flush=True)

        if role == "agent":
            async with LOCK:
                snapshot = {
                    "type": "module_status", "modules": {
                        name: {"ready": bool(READY.get(name))}
                        for name in sorted(REQUIRED)
                    }
                }
            await ws.send(json.dumps(snapshot))

        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("type") == "ready" and role in REQUIRED:
                async with LOCK:
                    READY[role] = True
                    agent = CLIENTS.get("agent")
                event = {
                    "type": "module_status", "role": role,
                    "ready": True, "model": msg.get("model")
                }
                print(f"RELAY_MODULE_READY role={role} model={msg.get('model')}", flush=True)
                if agent is not None and not agent.closed:
                    await agent.send(json.dumps(event))
                continue

            target = msg.get("to")
            if target:
                async with LOCK:
                    peer = CLIENTS.get(target)
                if peer is not None and not peer.closed:
                    await peer.send(json.dumps(msg))
            elif role == "spatial" and msg.get("type") == "scene_result":
                async with LOCK:
                    agent = CLIENTS.get("agent")
                if agent is not None and not agent.closed:
                    await agent.send(json.dumps(msg))
            elif role == "vision" and msg.get("type") == "detections":
                async with LOCK:
                    spatial = CLIENTS.get("spatial")
                if spatial is not None and not spatial.closed:
                    await spatial.send(json.dumps({
                        "type": "detections", "payload": msg.get("payload", {})
                    }))
    except (asyncio.TimeoutError, websockets.ConnectionClosed, json.JSONDecodeError):
        pass
    finally:
        if role:
            async with LOCK:
                if CLIENTS.get(role) is ws:
                    CLIENTS.pop(role, None)
                if role in REQUIRED:
                    READY.pop(role, None)
            print(f"RELAY_DISCONNECTED role={role}", flush=True)


async def main():
    health = await asyncio.start_server(health_handler, "127.0.0.1", 8766)
    async with websockets.serve(
        handler, "127.0.0.1", 8765,
        max_size=20 * 1024 * 1024, ping_interval=20
    ):
        print("MF_EI_RELAY_READY port=8765 health=8766", flush=True)
        async with health:
            await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
