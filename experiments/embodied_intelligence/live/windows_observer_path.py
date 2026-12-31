import argparse
import asyncio
import base64
import ctypes
import io
import json

import mss
from PIL import Image
import pygetwindow as gw
import websockets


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
        help="temporary wss:// hostname from the GitHub Actions run"
    )
    parser.add_argument(
        "--token", required=True,
        help="private MF_EI_ACCESS_TOKEN; never publish or log this value"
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

    # MSS uses a synchronous context manager, not async with.
    with mss.MSS() as sct:
        async with websockets.connect(
            args.url, max_size=20 * 1024 * 1024, ping_interval=20
        ) as ws:
            await ws.send(json.dumps({"role": "agent", "token": args.token}))
            print("Relay:", await ws.recv())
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
                    response = json.loads(
                        await asyncio.wait_for(ws.recv(), timeout=25)
                    )
                    print(f"\n--- Frame {frame} | {window.title} ---")
                    print(json.dumps(
                        response.get("payload", response), indent=2
                    ))
                except asyncio.TimeoutError:
                    print(
                        f"Frame {frame}: no scene response "
                        "within 25 seconds."
                    )

                await asyncio.sleep(args.interval)


if __name__ == "__main__":
    asyncio.run(main())
