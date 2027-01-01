import argparse
import asyncio
import base64
import ctypes
import io
import json
import random
import subprocess
import time

import mss
from PIL import Image
import pygetwindow as gw
import websockets


def emit(status, detail=""):
    suffix = (" " + detail) if detail else ""
    print(f"MF_STATUS={status}{suffix}", flush=True)


def conductor_speak(message):
    print(f"CONDUCTOR: {message}", flush=True)
    encoded = base64.b64encode(message.encode("utf-8")).decode("ascii")
    command = (
        "$t=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('"
        + encoded
        + "')); $v=New-Object -ComObject SAPI.SpVoice; [void]$v.Speak($t)"
    )
    try:
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception as exc:
        print(f"CONDUCTOR_TTS_UNAVAILABLE: {exc}", flush=True)


def choose_window(title_filter=None):
    windows = [
        w for w in gw.getAllWindows()
        if w.title.strip() and w.width > 100 and w.height > 100
        and not getattr(w, "isMinimized", False)
    ]
    if title_filter:
        matches = [w for w in windows if title_filter.lower() in w.title.lower()]
        if not matches:
            raise RuntimeError(f"No visible window title contains {title_filter!r}.")
        return max(matches, key=lambda w: w.width * w.height)
    if not windows:
        raise RuntimeError("No visible application windows found.")
    print("\nVisible windows:")
    for i, w in enumerate(windows):
        print(f"  [{i}] {w.title} ({w.width}x{w.height})")
    while True:
        try:
            selected = int(input("\nEnter the number of the browser/game window: ").strip())
            if 0 <= selected < len(windows):
                return windows[selected]
        except ValueError:
            pass
        print("Please enter one of the listed numbers.")


def window_region(window):
    hwnd = getattr(window, "_hWnd", None)
    if hwnd:
        user32 = ctypes.windll.user32

        class RECT(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long),
            ]

        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        rect = RECT()
        if user32.GetClientRect(hwnd, ctypes.byref(rect)):
            origin = POINT(0, 0)
            if user32.ClientToScreen(hwnd, ctypes.byref(origin)):
                width, height = rect.right - rect.left, rect.bottom - rect.top
                if width > 0 and height > 0:
                    return {"left": origin.x, "top": origin.y, "width": width, "height": height}
    return {
        "left": window.left, "top": window.top,
        "width": window.width, "height": window.height,
    }


def handle_module_status(message, announced):
    if message.get("type") != "module_status":
        return
    modules = message.get("modules", {})
    for role in ("vision", "spatial"):
        state = modules.get(role, {})
        ready = bool(state.get("ready")) and bool(state.get("connected", True))
        print(
            f"MF_MODULE={role} ready={str(ready).lower()} "
            f"connected={str(bool(state.get('connected', ready))).lower()}",
            flush=True,
        )
        if ready and role not in announced:
            announced.add(role)
            conductor_speak(f"The {role} module is connected and ready.")
        if not ready and role in announced:
            announced.remove(role)
            conductor_speak(f"Warning. The {role} module has disconnected.")
    if all(
        modules.get(role, {}).get("ready") and modules.get(role, {}).get("connected", True)
        for role in ("vision", "spatial")
    ):
        if "all" not in announced:
            announced.add("all")
            emit("MODULES_READY", "vision=ready spatial=ready")
            conductor_speak(
                "All MatrixFlow perception modules are online. "
                "I am coordinating live observation. Game movement remains under local human control."
            )
    else:
        announced.discard("all")
        emit("WAITING_FOR_MODULES")


async def connect_and_register(url):
    emit("CONNECTING", "Opening secure WebSocket")
    ws = await websockets.connect(
        url, max_size=20 * 1024 * 1024, ping_interval=15,
        ping_timeout=15, open_timeout=12, close_timeout=5,
    )
    try:
        emit("HANDSHAKE", "Sending protocol hello")
        await ws.send(json.dumps({
            "type": "hello", "protocol": 1, "role": "agent",
            "client": "matrixflow-windows-observer",
        }))
        raw = await asyncio.wait_for(ws.recv(), timeout=12)
        registration = json.loads(raw)
        if registration.get("type") != "registered" or registration.get("role") != "agent":
            raise RuntimeError(f"Relay rejected handshake: {registration}")
        emit("RELAY_CONNECTED", f"protocol={registration.get('protocol', 'legacy')}")
        await ws.send(json.dumps({"type": "status_request", "protocol": 1}))
        return ws
    except Exception:
        await ws.close()
        raise


async def receive_scene(ws, frame_id, announced):
    deadline = asyncio.get_running_loop().time() + 45
    accepted = False
    while True:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise asyncio.TimeoutError("No scene result within 45 seconds")
        raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
        message = json.loads(raw)
        kind = message.get("type")
        if kind == "module_status":
            handle_module_status(message, announced)
        elif kind == "frame_accepted" and message.get("frame_id") == frame_id:
            accepted = True
            emit("FRAME_DELIVERED", f"frame={frame_id}; vision worker accepted it")
        elif kind == "delivery_error" and message.get("frame_id") == frame_id:
            raise RuntimeError(
                f"Frame {frame_id} delivery failed at {message.get('stage')}: "
                f"{message.get('reason')}"
            )
        elif kind == "scene_result":
            payload = message.get("payload", {})
            if payload.get("frame_id") != frame_id:
                continue
            emit("FRAME_RESULT", f"frame={frame_id} objects={payload.get('object_count', 0)}")
            return payload


async def observe_session(url, window, interval):
    announced = set()
    async with mss.MSS() as sct:
        ws = await connect_and_register(url)
        try:
            conductor_speak("Relay handshake successful. Checking remote perception modules.")
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=5)
                initial = json.loads(raw)
                handle_module_status(initial, announced)
            except asyncio.TimeoutError:
                emit("MODULE_STATUS_PENDING", "No readiness snapshot received yet")

            frame_id = 0
            while True:
                region = window_region(window)
                if region["width"] <= 0 or region["height"] <= 0:
                    raise RuntimeError("Selected window is unavailable or minimized")
                shot = sct.grab(region)
                img = Image.frombytes("RGB", shot.size, shot.rgb)
                original_size = img.size
                img.thumbnail((1280, 720))
                buffer = io.BytesIO()
                img.save(buffer, format="JPEG", quality=75)
                frame_id += 1
                emit("FRAME_SENDING", f"frame={frame_id} size={img.width}x{img.height}")
                await ws.send(json.dumps({
                    "type": "frame", "protocol": 1, "frame_id": frame_id,
                    "source_window": window.title, "source_size": list(original_size),
                    "image": base64.b64encode(buffer.getvalue()).decode("ascii"),
                }))
                payload = await receive_scene(ws, frame_id, announced)
                print(f"\n--- Frame {frame_id} | {window.title} ---", flush=True)
                print(json.dumps(payload, indent=2), flush=True)
                await asyncio.sleep(interval)
        finally:
            await ws.close()


async def main():
    parser = argparse.ArgumentParser(
        description="MatrixFlow Windows screenshot observer (read-only)"
    )
    parser.add_argument("--url", required=True, help="Complete one-time wss:// URL")
    parser.add_argument("--window-title", required=True)
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()

    if not args.url.startswith("wss://"):
        raise ValueError("The endpoint must start with wss://")
    window = choose_window(args.window_title)
    print(f"Selected window: {window.title}", flush=True)
    print("Keep the selected window visible and unobstructed. Ctrl+C stops capture.", flush=True)

    attempt = 0
    while True:
        attempt += 1
        try:
            emit("CONNECTING", f"attempt={attempt}")
            await observe_session(args.url, window, args.interval)
        except asyncio.CancelledError:
            raise
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            emit("RETRYING", f"{type(exc).__name__}: {exc}")
            print("CONDUCTOR: Connection interrupted. I will retry automatically.", flush=True)
            await asyncio.sleep(min(20, 2 + attempt * 2) + random.uniform(0, 1))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nObserver stopped by user.", flush=True)
