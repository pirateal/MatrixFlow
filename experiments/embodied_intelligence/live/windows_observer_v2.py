import argparse
import asyncio
import base64
import io
import json
import os
import random
import time

import mss
from PIL import Image
import pygetwindow as gw
import websockets


def emit(kind, **fields):
    print("MF_EVENT=" + json.dumps({"event": kind, **fields}, separators=(",", ":"), allow_nan=False), flush=True)


def choose_window(title):
    matches = [
        w for w in gw.getAllWindows()
        if w.title.strip() and w.width > 100 and w.height > 100
        and not getattr(w, "isMinimized", False)
        and title.casefold() in w.title.casefold()
    ]
    if not matches:
        raise RuntimeError("The selected window is no longer visible. Refresh the window list.")
    return max(matches, key=lambda w: w.width * w.height)


def capture_region(window):
    hwnd = getattr(window, "_hWnd", None)
    if hwnd:
        import ctypes

        class RECT(ctypes.Structure):
            _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                        ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        rect, origin = RECT(), POINT(0, 0)
        user32 = ctypes.windll.user32
        if user32.GetClientRect(hwnd, ctypes.byref(rect)) and user32.ClientToScreen(hwnd, ctypes.byref(origin)):
            width, height = rect.right - rect.left, rect.bottom - rect.top
            if width > 0 and height > 0:
                return {"left": origin.x, "top": origin.y, "width": width, "height": height}
    return {"left": window.left, "top": window.top, "width": window.width, "height": window.height}


def module_snapshot(message):
    modules = message.get("modules", {})
    states = {}
    for role in ("vision", "spatial"):
        state = modules.get(role, {})
        states[role] = {
            "ready": bool(state.get("ready")) and bool(state.get("connected", True)),
            "connected": bool(state.get("connected", False)),
            "model": state.get("model"),
        }
    emit("modules", modules=states)
    return all(states[r]["ready"] for r in ("vision", "spatial"))


async def connect(url, agent_token):
    emit("connection", state="connecting")
    ws = await websockets.connect(
        url, max_size=20 * 1024 * 1024, ping_interval=15,
        ping_timeout=15, open_timeout=12, close_timeout=5,
        max_queue=8, compression=None,
    )
    try:
        emit("connection", state="handshake")
        await ws.send(json.dumps({
            "type": "hello", "protocol": 1, "role": "agent",
            "client": "matrixflow-dayz-observer-v2", "auth_token": agent_token,
        }))
        reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=12))
        if reply.get("type") != "registered" or reply.get("role") != "agent":
            raise RuntimeError("Relay rejected the protocol handshake: " + repr(reply))
        emit("connection", state="connected", protocol=reply.get("protocol"))
        await ws.send(json.dumps({"type": "status_request", "protocol": 1}))
        return ws
    except Exception:
        await ws.close()
        raise


async def wait_for_result(ws, frame_id, sent_at):
    deadline = asyncio.get_running_loop().time() + 45
    accepted = False
    while True:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise asyncio.TimeoutError("No scene result received within 45 seconds")
        raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
        msg = json.loads(raw)
        kind = msg.get("type")
        if kind == "module_status":
            module_snapshot(msg)
        elif kind == "frame_accepted" and msg.get("frame_id") == frame_id:
            accepted = True
            emit("frame", state="accepted", frame_id=frame_id)
        elif kind == "delivery_error" and msg.get("frame_id") == frame_id:
            raise RuntimeError("Frame delivery failed at " + str(msg.get("stage")) + ": " + str(msg.get("reason")))
        elif kind == "scene_result":
            payload = msg.get("payload") or {}
            if payload.get("frame_id") != frame_id:
                continue
            elapsed_ms = round((asyncio.get_running_loop().time() - sent_at) * 1000, 1)
            emit(
                "result", frame_id=frame_id, latency_ms=elapsed_ms,
                object_count=int(payload.get("object_count", 0)),
                summary=payload.get("summary", ""),
                objects=payload.get("objects", []),
                screen_size=payload.get("screen_size", []),
                accepted=accepted,
            )
            return


async def observe(args):
    if not args.url.startswith("wss://"):
        raise ValueError("The endpoint must be a complete wss:// URL.")
    agent_token = os.environ.get("MF_EI_AGENT_TOKEN", "")
    if len(agent_token) < 32:
        raise RuntimeError("Enter the repository's MF_EI_AGENT_TOKEN in the client before connecting.")
    window = choose_window(args.window_title)
    emit("client", version=2, window=window.title, interval=args.interval, quality=args.quality, max_width=args.max_width)
    attempt = 0
    frame_id = 0
    while True:
        attempt += 1
        try:
            async with mss.MSS() as sct:
                ws = await connect(args.url, agent_token)
                try:
                    while True:
                        window = choose_window(args.window_title)
                        region = capture_region(window)
                        if region["width"] <= 0 or region["height"] <= 0:
                            raise RuntimeError("Selected window has an invalid capture region.")
                        shot = sct.grab(region)
                        image = Image.frombytes("RGB", shot.size, shot.rgb)
                        original_size = image.size
                        image.thumbnail((args.max_width, args.max_width))
                        buf = io.BytesIO()
                        image.save(buf, format="JPEG", quality=args.quality, optimize=True)
                        frame_id += 1
                        sent_at = asyncio.get_running_loop().time()
                        emit("frame", state="sending", frame_id=frame_id, width=image.width, height=image.height)
                        await ws.send(json.dumps({
                            "type": "frame", "protocol": 1, "frame_id": frame_id,
                            "source_window": window.title, "source_size": list(original_size),
                            "image": base64.b64encode(buf.getvalue()).decode("ascii"),
                        }))
                        await wait_for_result(ws, frame_id, sent_at)
                        await asyncio.sleep(args.interval)
                finally:
                    await ws.close()
        except asyncio.CancelledError:
            raise
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            emit("connection", state="retrying", attempt=attempt, error=f"{type(exc).__name__}: {exc}")
            await asyncio.sleep(min(30.0, 2.0 * (2 ** min(attempt - 1, 4))) + random.uniform(0.0, 1.0))


def main():
    parser = argparse.ArgumentParser(description="MatrixFlow DayZ observation client v2")
    parser.add_argument("--url", required=True)
    parser.add_argument("--window-title", required=True)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--quality", type=int, default=72)
    parser.add_argument("--max-width", type=int, default=1280)
    args = parser.parse_args()
    args.interval = max(0.5, min(15.0, args.interval))
    args.quality = max(40, min(90, args.quality))
    args.max_width = max(640, min(1920, args.max_width))
    try:
        asyncio.run(observe(args))
    except KeyboardInterrupt:
        emit("client", state="stopped")


if __name__ == "__main__":
    main()
