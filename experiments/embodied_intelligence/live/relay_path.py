import asyncio
import json
import os

import websockets

CLIENTS = {}
LOCK = asyncio.Lock()
EXPECTED_PATH = "/" + os.environ["MF_EI_PATH"].strip("/")


async def handler(ws):
    role = None
    try:
        # The randomly generated URL path is the one-run access credential.
        if getattr(ws, "path", "").split("?", 1)[0].rstrip("/") != EXPECTED_PATH:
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
                await ws.close(code=1008, reason="role already connected")
                return
            CLIENTS[role] = ws

        await ws.send(json.dumps({"type": "registered", "role": role}))

        async for raw in ws:
            msg = json.loads(raw)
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
                        "type": "detections",
                        "payload": msg.get("payload", {})
                    }))
    except (asyncio.TimeoutError, websockets.ConnectionClosed, json.JSONDecodeError):
        pass
    finally:
        if role:
            async with LOCK:
                if CLIENTS.get(role) is ws:
                    CLIENTS.pop(role, None)


async def main():
    async with websockets.serve(
        handler, "127.0.0.1", 8765,
        max_size=20 * 1024 * 1024,
        ping_interval=20
    ):
        print("MF_EI_RELAY_READY port=8765", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
