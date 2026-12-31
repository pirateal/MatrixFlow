from __future__ import annotations

import asyncio
import json
import queue
import random
import threading
import time

import websockets

from .protocol import validate_endpoint


class MatrixFlowRelayClient:
    """Bounded asynchronous sender for the existing MatrixFlow Agent Fabric protocol."""

    def __init__(self, endpoint: str, session_id: str, client_name: str = "matrixflow-daisy-ros2-v1"):
        self.endpoint = validate_endpoint(endpoint)
        self.session_id = str(session_id)
        self.client_name = str(client_name)
        self._frames: queue.Queue[dict] = queue.Queue(maxsize=2)
        self._events: queue.Queue[dict] = queue.Queue(maxsize=128)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.dropped_frames = 0
        self._inflight: asyncio.Semaphore | None = None
        self._pending_frame_ids: set[str] = set()

    def _event(self, event: dict) -> None:
        try:
            self._events.put_nowait(dict(event))
        except queue.Full:
            try:
                self._events.get_nowait()
                self._events.put_nowait(dict(event))
            except queue.Empty:
                pass

    def pop_events(self, limit: int = 32) -> list[dict]:
        result = []
        for _ in range(max(1, min(256, int(limit)))):
            try:
                result.append(self._events.get_nowait())
            except queue.Empty:
                break
        return result

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._thread_main, name="DaisyROS2Relay", daemon=True)
        self._thread.start()

    def submit_frame(self, frame: dict) -> None:
        try:
            self._frames.put_nowait(dict(frame))
        except queue.Full:
            try:
                self._frames.get_nowait()
            except queue.Empty:
                pass
            self.dropped_frames += 1
            try:
                self._frames.put_nowait(dict(frame))
            except queue.Full:
                self.dropped_frames += 1

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(max(0.1, timeout))

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._run())
        except Exception as exc:
            self._event({"type": "bridge_status", "state": "FAILED", "reason": type(exc).__name__})

    async def _sender(self, websocket) -> None:
        while not self._stop.is_set():
            try:
                frame = await asyncio.to_thread(self._frames.get, True, 0.5)
            except queue.Empty:
                continue
            if self._inflight is None:
                raise RuntimeError("Frame gate has not been initialized.")
            try:
                await asyncio.wait_for(self._inflight.acquire(), timeout=60.0)
            except asyncio.TimeoutError as exc:
                self._event({
                    "type": "bridge_status", "state": "FRAME_RESPONSE_TIMEOUT",
                    "dropped_frames": self.dropped_frames,
                })
                raise RuntimeError("No MatrixFlow scene response arrived within 60 seconds.") from exc
            frame_key = str(frame.get("frame_id"))
            self._pending_frame_ids.add(frame_key)
            try:
                await websocket.send(json.dumps(frame, separators=(",", ":"), allow_nan=False))
            except Exception:
                if frame_key in self._pending_frame_ids:
                    self._pending_frame_ids.remove(frame_key)
                    self._inflight.release()
                raise

    async def _receiver(self, websocket) -> None:
        async for raw in websocket:
            try:
                message = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                self._event({"type": "bridge_protocol_warning", "reason": "malformed_json"})
                continue
            if isinstance(message, dict):
                kind = message.get("type")
                payload = message.get("payload") if isinstance(message.get("payload"), dict) else {}
                frame_id = payload.get("frame_id") if kind == "scene_result" else message.get("frame_id")
                if frame_id is not None and kind in {"scene_result", "delivery_error"}:
                    frame_key = str(frame_id)
                    if frame_key in self._pending_frame_ids and self._inflight is not None:
                        self._pending_frame_ids.remove(frame_key)
                        self._inflight.release()
                self._event(message)

    async def _session(self, websocket) -> None:
        await websocket.send(json.dumps({
            "type": "hello",
            "protocol": 1,
            "role": "agent",
            "client": self.client_name,
            "session_id": self.session_id,
        }, separators=(",", ":")))
        reply = json.loads(await asyncio.wait_for(websocket.recv(), timeout=15))
        if reply.get("type") != "registered" or reply.get("role") != "agent":
            raise RuntimeError("MatrixFlow relay did not accept the ROS 2 agent handshake.")
        await websocket.send(json.dumps({"type": "status_request", "protocol": 1}))
        self._inflight = asyncio.Semaphore(1)
        self._pending_frame_ids.clear()
        self._event({"type": "bridge_status", "state": "CONNECTED"})
        sender = asyncio.create_task(self._sender(websocket))
        receiver = asyncio.create_task(self._receiver(websocket))
        stop_watch = asyncio.create_task(self._wait_for_stop())
        tasks = {sender, receiver, stop_watch}
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        if stop_watch in done or self._stop.is_set():
            return
        for task in done:
            if task is stop_watch:
                continue
            exception = task.exception()
            if exception:
                raise exception
        raise RuntimeError("MatrixFlow relay session ended.")

    async def _wait_for_stop(self) -> None:
        while not self._stop.is_set():
            await asyncio.sleep(0.1)

    async def _run(self) -> None:
        attempt = 0
        while not self._stop.is_set():
            try:
                async with websockets.connect(
                    self.endpoint,
                    open_timeout=15,
                    close_timeout=3,
                    ping_interval=15,
                    ping_timeout=15,
                    max_size=20 * 1024 * 1024,
                    max_queue=16,
                    compression=None,
                ) as websocket:
                    attempt = 0
                    await self._session(websocket)
            except Exception as exc:
                if self._stop.is_set():
                    break
                attempt += 1
                self._event({
                    "type": "bridge_status",
                    "state": "RECONNECTING",
                    "reason": type(exc).__name__,
                    "attempt": attempt,
                    "dropped_frames": self.dropped_frames,
                })
                delay = min(30.0, 2.0 * (2 ** min(attempt, 4))) + random.uniform(0.0, 0.5)
                deadline = time.monotonic() + delay
                while not self._stop.is_set() and time.monotonic() < deadline:
                    await asyncio.sleep(min(0.1, deadline - time.monotonic()))
        self._event({"type": "bridge_status", "state": "STOPPED"})
