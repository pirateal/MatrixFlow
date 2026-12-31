import argparse
import asyncio
import base64
import ctypes
import io
import json
import subprocess

import mss
from PIL import Image
import pygetwindow as gw
import websockets



def conductor_speak(message):
    """Use Windows' built-in SAPI voice; no extra Python package is required."""
    print(f"CONDUCTOR: {message}", flush=True)
    encoded = base64.b64encode(message.encode("utf-8")).decode("ascii")
    command = (
        "$t=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('"
        + encoded
        + "')); $v=New-Object -ComObject SAPI.SpVoice; [void]$v.Speak($t)"
    )
    try:
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=12, check=False
        )
    except Exception as exc:
        print(f"CONDUCTOR_TTS_UNAVAILABLE: {exc}", flush=True)


def handle_module_status(message, announced):
    if message.get("type") != "module_status":
        return
    if "modules" in message:
        modules = message["modules"]
        for role in ("vision", "spatial"):
            if modules.get(role, {}).get("ready") and role not in announced:
                announced.add(role)
                conductor_speak("The " + role + " module is booted and ready.")
        if all(modules.get(role, {}).get("ready") for role in ("vision", "spatial")):
            if "all" not in announced:
                announced.add("all")
                conductor_speak(
                    "All MatrixFlow perception modules are online. "
                    "I am coordinating live observation. Game movement remains under local human control."
                )
    elif message.get("ready") and message.get("role") in ("vision", "spatial"):
        role = message["role"]
        if role not in announced:
            announced.add(role)
            conductor_speak("The " + role + " module is booted and ready.")
        if {"vision", "spatial"}.issubset(announced) and "all" not in announced:
            announced.add("all")
            conductor_speak(
                "All MatrixFlow perception modules are online. "
                "I am coordinating live observation. Game movement remains under local human control."
            )


async def receive_scene(ws, announced):
    deadline = asyncio.get_running_loop().time() + 25
    while True:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise asyncio.TimeoutError
        message = json.loads(await asyncio.wait_for(ws.recv(), timeout=remaining))
        handle_module_status(message, announced)
        if message.get("type") == "scene_result":
            return message


def choose_window(title_filter=None):
    windows = [
        w for w in gw.getAllWindows()
        if w.title.strip() and w.width > 100 and w.height > 100
        and not getattr(w, "isMinimized", False)
    ]
    if title_filter:
        matches = [
            w for w in windows if title_filter.lower() in w.title.lower()
        ]
        if not matches:
            raise RuntimeError(
                f"No visible window title contains {title_filter!r}."
            )
        return max(matches, key=lambda w: w.width * w.height)

    if not windows:
        raise RuntimeError("No visible application windows found.")

    print("\nVisible windows:")
    for i, w in enumerate(windows):
        print(f"  [{i}] {w.title}  ({w.width}x{w.height})")

    while True:
        raw = input("\nEnter the number of the browser/game window: ").strip()
        try:
            selected = int(raw)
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
                ("right", ctypes.c_long), ("bottom", ctypes.c_long)
            ]

        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        rect = RECT()
        if user32.GetClientRect(hwnd, ctypes.byref(rect)):
            origin = POINT(0, 0)
            if user32.ClientToScreen(hwnd, ctypes.byref(origin)):
                width = rect.right - rect.left
                height = rect.bottom - rect.top
                if width > 0 and height > 0:
                    return {
                        "left": origin.x, "top": origin.y,
                        "width": width, "height": height
                    }

    return {
        "left": window.left, "top": window.top,
        "width": window.width, "height": window.height
    }


async def main():
    parser = argparse.ArgumentParser(
        description="MatrixFlow Windows game-window observer (read-only)"
    )
    parser.add_argument(
        "--url", required=True,
        help="complete temporary wss:// address, including its private session path"
    )
    parser.add_argument(
        "--window-title",
        help="select the visible window containing this title text"
    )
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument(
        "--list-windows", action="store_true",
        help="list visible windows and exit"
    )
    args = parser.parse_args()

    if args.list_windows:
        for i, window in enumerate(gw.getAllWindows()):
            if window.title.strip():
                print(
                    f"[{i}] {window.title} "
                    f"({window.width}x{window.height})"
                )
        return

    window = choose_window(args.window_title)
    print(f"Selected window: {window.title}")
    region = window_region(window)
    print(
        f"Capture region: {region['width']}x{region['height']} "
        f"at ({region['left']}, {region['top']})"
    )
    print(
        "Keep the game visible and unobstructed. "
        "Ctrl+C stops capture."
    )

    with mss.MSS() as sct:
        async with websockets.connect(
            args.url, max_size=20 * 1024 * 1024, ping_interval=20
        ) as ws:
            await ws.send(json.dumps({"role": "agent"}))
            registration = json.loads(await ws.recv())
            if registration.get("type") != "registered":
                raise RuntimeError(f"Unexpected relay response: {registration}")
            print("Relay:", registration, flush=True)
            conductor_speak(
                "MatrixFlow observer connected. I am checking the remote modules now."
            )
            announced = set()
            try:
                initial = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                handle_module_status(initial, announced)
            except asyncio.TimeoutError:
                print("CONDUCTOR: Waiting for module readiness updates.", flush=True)
            frame = 0

            while True:
                region = window_region(window)
                if region["width"] <= 0 or region["height"] <= 0:
                    print("Selected window unavailable; waiting...")
                    await asyncio.sleep(1)
                    continue

                shot = sct.grab(region)
                img = Image.frombytes("RGB", shot.size, shot.rgb)
                original_size = img.size
                img.thumbnail((1280, 720))

                buffer = io.BytesIO()
                img.save(buffer, format="JPEG", quality=78)
                frame += 1

                await ws.send(json.dumps({
                    "to": "vision",
                    "type": "frame",
                    "frame_id": frame,
                    "source_window": window.title,
                    "source_size": list(original_size),
                    "image": base64.b64encode(
                        buffer.getvalue()
                    ).decode("ascii")
                }))

                try:
                    response = await receive_scene(ws, announced)
                    print(f"\n--- Frame {frame} | {window.title} ---")
                    print(json.dumps(response.get("payload", response), indent=2))
                except asyncio.TimeoutError:
                    print(f"Frame {frame}: no scene response within 25 seconds.")

                await asyncio.sleep(args.interval)


if __name__ == "__main__":
    asyncio.run(main())
