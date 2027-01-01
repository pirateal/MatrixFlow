#!/usr/bin/env python3
"""Carry an end-to-end SSH TCP stream over an authenticated WebSocket.

The SSH daemon must listen on 127.0.0.1 only. This bridge does not parse,
terminate, or decrypt SSH; it forwards binary WebSocket messages unchanged.
"""
from __future__ import annotations

import asyncio
import hmac
import os
import sys
from typing import Any


def is_authorized(header_value: str | None, token: str) -> bool:
    """Constant-time check for the bridge's short-lived bearer token."""
    expected = f"Bearer {token}"
    return bool(token) and hmac.compare_digest(header_value or "", expected)


async def bridge_connection(ws: Any, token: str, slots: asyncio.Semaphore) -> None:
    if not is_authorized(ws.request.headers.get("Authorization"), token):
        await ws.close(code=1008, reason="unauthorized")
        return

    # Bound concurrent SSH streams so the temporary runner cannot be flooded.
    try:
        await asyncio.wait_for(slots.acquire(), timeout=0.1)
    except TimeoutError:
        await ws.close(code=1013, reason="bridge busy")
        return

    writer: asyncio.StreamWriter | None = None
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection("127.0.0.1", 22), timeout=10
        )

        async def websocket_to_ssh() -> None:
            async for message in ws:
                if not isinstance(message, bytes):
                    await ws.close(code=1003, reason="binary frames required")
                    return
                writer.write(message)
                await writer.drain()

        async def ssh_to_websocket() -> None:
            while True:
                chunk = await reader.read(32768)
                if not chunk:
                    return
                await ws.send(chunk)

        tasks = {
            asyncio.create_task(websocket_to_ssh()),
            asyncio.create_task(ssh_to_websocket()),
        }
        _done, pending = await asyncio.wait(
            tasks, return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
        await asyncio.gather(*done, return_exceptions=True)
        await asyncio.gather(*pending, return_exceptions=True)
    except (asyncio.TimeoutError, ConnectionError, OSError):
        try:
            await ws.close(code=1011, reason="local SSH unavailable")
        except Exception:
            pass
    finally:
        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
        slots.release()


async def main() -> None:
    token = os.environ.get("MATRIXFLOW_SSH_BRIDGE_TOKEN", "")
    if len(token) < 32:
        raise SystemExit("MATRIXFLOW_SSH_BRIDGE_TOKEN must contain at least 32 characters")

    try:
        from websockets.asyncio.server import serve
    except ImportError as exc:
        raise SystemExit("Install websockets>=14,<16 to run the SSH bridge") from exc

    slots = asyncio.Semaphore(4)

    async def handler(ws: Any) -> None:
        await bridge_connection(ws, token, slots)

    async with serve(
        handler,
        "127.0.0.1",
        8092,
        max_size=1024 * 1024,
        max_queue=16,
        ping_interval=20,
        ping_timeout=20,
        compression=None,
    ):
        print("MatrixFlow SSH WebSocket bridge listening on 127.0.0.1:8092", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
