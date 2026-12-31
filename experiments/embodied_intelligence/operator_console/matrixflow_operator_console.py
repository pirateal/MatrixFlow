from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import random
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import mss
import pygetwindow as gw
import websockets
from PIL import Image, ImageDraw

from PyQt6.QtCore import QThread, Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPlainTextEdit, QPushButton, QSplitter,
    QTabWidget, QTableWidget, QTableWidgetItem, QTextEdit, QVBoxLayout,
    QWidget,
)

from obs_capture import OBSWebSocketCapture
from display_capture import FrameHealth, capture_display, list_displays
from dxgi_capture import DxcamCapture, discover_dxgi_outputs

from console_protocol import (
    feedback_record, module_rows, normalize_endpoint, object_row, redact_endpoint,
)


APP_NAME = "MatrixFlow Agent Operator Console"
PROTOCOL_VERSION = 1
MAX_FRAME_WIDTH = 1600
MAX_FRAME_BYTES = 12 * 1024 * 1024


def emit_log(signal, message: str) -> None:
    signal.emit(str(message))


def visible_windows() -> list:
    windows = []
    for window in gw.getAllWindows():
        title = str(getattr(window, "title", "") or "").strip()
        width = int(getattr(window, "width", 0) or 0)
        height = int(getattr(window, "height", 0) or 0)
        if title and width > 100 and height > 100 and not getattr(window, "isMinimized", False):
            windows.append(window)
    return sorted(windows, key=lambda item: str(item.title).casefold())


def capture_region(window) -> dict:
    hwnd = getattr(window, "_hWnd", None)
    if hwnd:
        try:
            import ctypes

            class RECT(ctypes.Structure):
                _fields_ = [
                    ("left", ctypes.c_long), ("top", ctypes.c_long),
                    ("right", ctypes.c_long), ("bottom", ctypes.c_long),
                ]

            class POINT(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

            rect, origin = RECT(), POINT(0, 0)
            user32 = ctypes.windll.user32
            if user32.GetClientRect(hwnd, ctypes.byref(rect)) and user32.ClientToScreen(hwnd, ctypes.byref(origin)):
                width, height = rect.right - rect.left, rect.bottom - rect.top
                if width > 0 and height > 0:
                    return {"left": origin.x, "top": origin.y, "width": width, "height": height}
        except Exception:
            pass
    return {
        "left": int(window.left), "top": int(window.top),
        "width": int(window.width), "height": int(window.height),
    }


def encode_jpeg(image: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=True)
    data = buffer.getvalue()
    if len(data) > MAX_FRAME_BYTES:
        raise ValueError(f"Encoded frame too large ({len(data)} bytes). Lower JPEG quality or resolution.")
    return data


def draw_tracks(image: Image.Image, objects: list[dict]) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    for obj in objects[:200]:
        box = obj.get("bbox")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = (int(float(value)) for value in box)
        except (TypeError, ValueError):
            continue
        label = str(obj.get("track_id") or obj.get("class") or "object")
        confidence = obj.get("confidence")
        text = f"{label} {float(confidence):.2f}" if isinstance(confidence, (int, float)) else label
        draw.rectangle((x1, y1, x2, y2), outline=(50, 220, 120), width=3)
        draw.rectangle((x1, max(0, y1 - 19), x1 + min(320, len(text) * 8 + 8), y1), fill=(20, 90, 55))
        draw.text((x1 + 4, max(0, y1 - 18)), text, fill=(255, 255, 255))
    return annotated


class ObserverWorker(QThread):
    connection_changed = pyqtSignal(str, str)
    worker_status = pyqtSignal(dict)
    preview_ready = pyqtSignal(bytes)
    scene_ready = pyqtSignal(dict)
    agent_message = pyqtSignal(dict)
    log_message = pyqtSignal(str)

    def __init__(self, endpoint: str, window_title: str, goal: str, interval: float,
                 quality: int, max_width: int, session_id: str | None = None,
                 capture_mode: str = "window", obs_url: str = "ws://127.0.0.1:4455",
                 obs_password: str = "", obs_source: str = "DayZ Game Capture",
                 display_index: int = 1, dxgi_device_index: int = 0,
                 dxgi_output_index: int = 0):
        super().__init__()
        self.endpoint = endpoint
        self.window_title = window_title
        self.goal = str(goal or "").strip()[:500]
        self.interval = interval
        self.quality = quality
        self.max_width = max_width
        self.capture_mode = capture_mode
        self.obs_url = obs_url
        self.obs_password = obs_password
        self.obs_source = obs_source
        self.display_index = int(display_index)
        self.dxgi_device_index = int(dxgi_device_index)
        self.dxgi_output_index = int(dxgi_output_index)
        self._frame_health = FrameHealth()
        self._stop_event = threading.Event()
        self._frame_id = 0
        self._attempt = 0
        self.session_id = session_id or str(uuid.uuid4())
        self._loop = None
        self._outgoing = None

    def send_command(self, message: dict) -> bool:
        loop, queue = self._loop, self._outgoing
        if loop is None or queue is None or loop.is_closed():
            return False
        try:
            loop.call_soon_threadsafe(queue.put_nowait, dict(message))
            return True
        except RuntimeError:
            return False

    def stop(self) -> None:
        self._stop_event.set()

    def _stopping(self) -> bool:
        return self._stop_event.is_set()

    async def _pause(self, seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, seconds)
        while not self._stopping():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            await asyncio.sleep(min(0.2, remaining))

    def _safe_error(self, exc: Exception) -> str:
        return redact_endpoint(f"{type(exc).__name__}: {exc}", self.endpoint)

    async def _connect(self):
        self.connection_changed.emit("CONNECTING", "Opening secure WebSocket")
        ws = await websockets.connect(
            self.endpoint,
            max_size=20 * 1024 * 1024,
            ping_interval=15,
            ping_timeout=15,
            open_timeout=15,
            close_timeout=5,
            max_queue=16,
            compression=None,
        )
        try:
            self.connection_changed.emit("HANDSHAKE", "Checking relay protocol")
            await ws.send(json.dumps({
                "type": "hello", "protocol": PROTOCOL_VERSION,
                "role": "agent", "client": "matrixflow-agent-operator-v3",
                "session_id": self.session_id,
            }))
            reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=15))
            if reply.get("type") != "registered" or reply.get("role") != "agent":
                raise RuntimeError("Relay did not accept the agent handshake.")
            await ws.send(json.dumps({"type": "status_request", "protocol": PROTOCOL_VERSION}))
            self.connection_changed.emit("CONNECTED", "Relay handshake accepted")
            return ws
        except Exception:
            await ws.close()
            raise

    async def _handle_message(self, message: dict, frame_id: int, sent_at: float,
                              captured_image: Image.Image | None):
        kind = message.get("type")
        if kind == "module_status":
            self.worker_status.emit(message)
            return None
        if kind in {"agent_proposal", "action_proposal", "decision", "feedback_result", "action_result", "task_error"}:
            self.agent_message.emit(message)
            return None
        if kind == "frame_accepted" and message.get("frame_id") == frame_id:
            self.log_message.emit(f"Relay accepted frame {frame_id} for perception.")
            return None
        if kind == "delivery_error" and message.get("frame_id") == frame_id:
            self.log_message.emit(
                f"Frame {frame_id} was rejected at {message.get('stage', 'unknown')}: "
                f"{message.get('reason', 'unspecified')}"
            )
            return {"delivery_error": message}
        if kind == "scene_result":
            payload = message.get("payload") or {}
            if payload.get("frame_id") != frame_id:
                return None
            payload = dict(payload)
            payload["client_latency_ms"] = round((time.monotonic() - sent_at) * 1000, 1)
            payload["received_at"] = datetime.now().astimezone().isoformat()
            if captured_image is not None:
                annotated = draw_tracks(captured_image, payload.get("objects") or [])
                self.preview_ready.emit(encode_jpeg(annotated, 82))
            self.scene_ready.emit(payload)
            return {"scene_result": payload}
        if kind == "protocol_error":
            self.log_message.emit(f"Relay protocol warning: {message.get('reason', 'unknown')}")
        return None

    async def _wait_for_result(self, ws, frame_id: int, sent_at: float,
                               captured_image: Image.Image):
        deadline = time.monotonic() + 50.0
        while not self._stopping():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError(f"Frame {frame_id} exceeded its 50-second deadline.")
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=min(1.0, remaining))
            except asyncio.TimeoutError:
                continue
            try:
                message = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                self.log_message.emit("Ignored a malformed relay message.")
                continue
            outcome = await self._handle_message(message, frame_id, sent_at, captured_image)
            if outcome and "scene_result" in outcome:
                return outcome["scene_result"]
            if outcome and "delivery_error" in outcome:
                return None
        return None

    async def _session(self, ws, screen, obs_capture=None, dxgi_capture=None):
        async def command_sender():
            while not self._stopping():
                command = await self._outgoing.get()
                await ws.send(json.dumps(command, separators=(",", ":")))

        sender_task = asyncio.create_task(command_sender())
        try:
            await self._observe_loop(ws, screen, obs_capture, dxgi_capture)
        finally:
            sender_task.cancel()
            await asyncio.gather(sender_task, return_exceptions=True)

    async def _emit_obs_preview(self, obs_capture):
        """Show one local OBS frame before depending on the remote MatrixFlow relay."""
        image = await obs_capture.capture(self.max_width, self.quality)
        frame_bytes = encode_jpeg(image, self.quality)
        self.preview_ready.emit(frame_bytes)
        # A 1x1 luminance sample gives a compact diagnostic without storing the frame.
        mean_luminance = int(image.convert("L").resize((1, 1)).getpixel((0, 0)))
        note = "near-black; inspect the OBS canvas/source" if mean_luminance <= 2 else "pixels received"
        self.log_message.emit(
            f"OBS local screenshot: {image.width}x{image.height}, "
            f"average luminance {mean_luminance}/255 ({note})."
        )

    async def _emit_display_preview(self, screen):
        image, meta = capture_display(screen, self.display_index, self.max_width)
        self.preview_ready.emit(encode_jpeg(image, self.quality))
        health = self._frame_health.inspect(image)
        self.log_message.emit(
            f"Local display preview: Display {self.display_index}, "
            f"{meta['display_size'][0]}x{meta['display_size'][1]}, health={health['state']}, "
            f"mean luminance={health['mean_luminance']}/255."
        )

    async def _emit_dxgi_preview(self, dxgi_capture):
        image = None
        for _ in range(10):
            image = dxgi_capture.capture(self.max_width, new_frame_only=False)
            if image is not None:
                break
            await asyncio.sleep(0.1)
        if image is None:
            raise RuntimeError("DXGI did not return an initial frame. Check the selected GPU/output and game rendering.")
        self.preview_ready.emit(encode_jpeg(image, self.quality))
        health = self._frame_health.inspect(image)
        output = dxgi_capture.output
        self.log_message.emit(
            f"DXGI local preview: GPU {self.dxgi_device_index}/Output {self.dxgi_output_index}, "
            f"{output.width}x{output.height}, health={health['state']}, "
            f"mean luminance={health['mean_luminance']}/255."
        )

    async def _observe_loop(self, ws, screen, obs_capture=None, dxgi_capture=None):
        while not self._stopping():
            if self.capture_mode == "dxgi":
                if dxgi_capture is None or dxgi_capture.camera is None:
                    raise RuntimeError("DXGI capture adapter is unavailable.")
                image = dxgi_capture.capture(self.max_width, new_frame_only=True)
                if image is None:
                    self.log_message.emit("DXGI has no newly presented frame; waiting instead of forwarding a stale image.")
                    await self._pause(0.2)
                    continue
                output = dxgi_capture.output
                source_size = (output.width, output.height)
                source_window = f"DXGI:GPU{self.dxgi_device_index}/Output{self.dxgi_output_index}"
                health = self._frame_health.inspect(image)
                if health["state"] != "OK":
                    self.log_message.emit(f"DXGI frame health warning: {health['state']}.")
            elif self.capture_mode == "display":
                image, display_meta = capture_display(screen, self.display_index, self.max_width)
                source_size = tuple(display_meta['display_size'])
                source_window = f"Display {self.display_index}"
                health = self._frame_health.inspect(image)
                if health['state'] != "OK":
                    self.log_message.emit(f"Display capture health warning: {health['state']}.")
            elif self.capture_mode == "obs":
                if obs_capture is None:
                    raise RuntimeError("OBS capture adapter is unavailable.")
                image = await obs_capture.capture(self.max_width, self.quality)
                source_size = image.size
                source_window = "OBS:" + self.obs_source
            else:
                matches = [
                    window for window in visible_windows()
                    if self.window_title.casefold() in str(window.title).casefold()
                ]
                if not matches:
                    raise RuntimeError("Selected window disappeared or was minimized.")
                window = max(matches, key=lambda item: int(item.width) * int(item.height))
                region = capture_region(window)
                if region["width"] <= 0 or region["height"] <= 0:
                    raise RuntimeError("Selected window has an invalid capture area.")
                shot = screen.grab(region)
                image = Image.frombytes("RGB", shot.size, shot.rgb)
                image.thumbnail((self.max_width, self.max_width), Image.Resampling.LANCZOS)
                source_size = (int(shot.width), int(shot.height))
                source_window = str(window.title)[:160]
            source_kinds = {
                "window": "window",
                "display": "display",
                "dxgi": "display",
                "obs": "game_capture",
            }
            capture_backends = {
                "window": "mss-window",
                "display": "mss-display",
                "dxgi": "dxcam-dxgi",
                "obs": "obs-websocket",
            }
            source_metadata = {
                "schema": "matrixflow.observation.source.v1",
                "source_kind": source_kinds.get(self.capture_mode, "unknown"),
                "source_name": source_window[:160],
                "capture_backend": capture_backends.get(self.capture_mode, "unknown"),
                "captured_at": datetime.now().astimezone().isoformat(),
                "source_width": int(source_size[0]),
                "source_height": int(source_size[1]),
                "encoded_width": int(image.width),
                "encoded_height": int(image.height),
            }
            if self.capture_mode == "display":
                source_metadata["display_index"] = self.display_index
            elif self.capture_mode == "dxgi":
                source_metadata["gpu_device_index"] = self.dxgi_device_index
                source_metadata["gpu_output_index"] = self.dxgi_output_index
            frame_bytes = encode_jpeg(image, self.quality)
            self.preview_ready.emit(frame_bytes)

            self._frame_id += 1
            frame_id = self._frame_id
            sent_at = time.monotonic()
            frame = {
                "type": "frame",
                "protocol": PROTOCOL_VERSION,
                "frame_id": frame_id,
                "session_id": self.session_id,
                "trace_id": f"{self.session_id}:{frame_id}",
                "source_window": source_window[:160],
                "source_size": [int(source_size[0]), int(source_size[1])],
                "source_metadata": source_metadata,
                "goal": self.goal,
                "image": base64.b64encode(frame_bytes).decode("ascii"),
            }
            await ws.send(json.dumps(frame, separators=(",", ":")))
            result = await self._wait_for_result(ws, frame_id, sent_at, image)
            if result is None:
                self.log_message.emit(f"Frame {frame_id} produced no complete scene result.")
            if not self._stopping():
                await self._pause(self.interval)

    async def _run_async(self):
        self._loop = asyncio.get_running_loop()
        self._outgoing = asyncio.Queue(maxsize=64)
        with mss.mss() as screen:
            obs_capture = None
            dxgi_capture = None
            if self.capture_mode == "dxgi":
                dxgi_capture = DxcamCapture(
                    self.dxgi_device_index, self.dxgi_output_index, target_fps=30,
                )
            if self.capture_mode == "obs":
                obs_capture = OBSWebSocketCapture(
                    self.obs_url, self.obs_password, self.obs_source,
                )
            while not self._stopping():
                ws = None
                try:
                    self._attempt += 1
                    if self.capture_mode == "display":
                        # Verify local monitor capture before depending on the remote relay.
                        await self._emit_display_preview(screen)
                    if dxgi_capture is not None:
                        dxgi_capture.open()
                        await self._emit_dxgi_preview(dxgi_capture)
                    if obs_capture is not None:
                        await obs_capture.connect()
                        # Render a local diagnostic frame before trying the remote relay.
                        # This lets the operator verify OBS capture even while the server
                        # endpoint is queued, offline, or reconnecting.
                        await self._emit_obs_preview(obs_capture)
                    ws = await self._connect()
                    self._attempt = 0
                    await self._session(ws, screen, obs_capture, dxgi_capture)
                    if self._stopping():
                        break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if self._stopping():
                        break
                    message = self._safe_error(exc)
                    self.connection_changed.emit("RECONNECTING", message)
                    self.log_message.emit("Connection/session interrupted: " + message)
                    delay = min(30.0, 2.0 * (2 ** min(self._attempt, 4))) + random.uniform(0.0, 1.0)
                    await self._pause(delay)
                finally:
                    if ws is not None:
                        try:
                            await ws.close()
                        except Exception:
                            pass
                    if obs_capture is not None:
                        await obs_capture.close()
                    if dxgi_capture is not None:
                        dxgi_capture.close()
        self.connection_changed.emit("STOPPED", "Observation stopped locally")

    def run(self):
        try:
            asyncio.run(self._run_async())
        except Exception as exc:
            self.connection_changed.emit("FAILED", self._safe_error(exc))
            self.log_message.emit("Observer stopped: " + self._safe_error(exc))


class MatrixFlowOperatorConsole(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME + " v3")
        self.resize(1480, 940)
        self.worker: ObserverWorker | None = None
        self.latest_scene: dict = {}
        self.latest_pixmap: QPixmap | None = None
        self.session_id = str(uuid.uuid4())
        self.session_path: Path | None = None
        self.event_count = 0
        self.pending_proposals = {}
        self._build_ui()
        self.on_capture_mode_changed()
        self.refresh_windows()
        self.refresh_displays()

    def _build_ui(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #111720; color: #e7edf5; }
            QGroupBox { border: 1px solid #344252; border-radius: 8px; margin-top: 10px; padding: 10px; font-weight: 700; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QLineEdit, QComboBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit, QTableWidget {
                background: #192431; color: #e7edf5; border: 1px solid #3c4d60; border-radius: 5px; padding: 5px;
            }
            QPushButton { background: #245b87; border: 0; border-radius: 6px; padding: 8px 14px; color: white; font-weight: 700; }
            QPushButton:disabled { background: #343e49; color: #8995a2; }
            QHeaderView::section { background: #263647; color: #f0f4f8; padding: 6px; border: 0; }
            QTabWidget::pane { border: 1px solid #344252; border-radius: 7px; }
            QTabBar::tab { background: #1c2835; padding: 10px 18px; margin-right: 3px; }
            QTabBar::tab:selected { background: #245b87; }
        """)
        root = QWidget()
        outer = QVBoxLayout(root)

        header = QHBoxLayout()
        title = QLabel("MATRIXFLOW  /  AGENT OPERATOR CONSOLE")
        title.setStyleSheet("font-size: 22px; font-weight: 900; letter-spacing: 1px;")
        header.addWidget(title)
        header.addStretch(1)
        self.connection_label = QLabel("OFFLINE")
        self.connection_label.setStyleSheet("font-size: 15px; font-weight: 900; color: #e2ad55;")
        header.addWidget(self.connection_label)
        outer.addLayout(header)
        subtitle = QLabel(
            "Live perception · multi-worker health · agent proposals · human feedback · local session recording"
        )
        subtitle.setStyleSheet("color: #aab9c8;")
        outer.addWidget(subtitle)

        connection = QGroupBox("Session connection")
        form = QGridLayout(connection)
        form.addWidget(QLabel("Temporary session endpoint"), 0, 0)
        self.endpoint = QLineEdit()
        self.endpoint.setEchoMode(QLineEdit.EchoMode.Password)
        self.endpoint.setPlaceholderText("Paste the complete wss:// endpoint from the private workflow artifact")
        form.addWidget(self.endpoint, 0, 1, 1, 4)
        self.show_endpoint = QPushButton("Show")
        self.show_endpoint.setCheckable(True)
        self.show_endpoint.toggled.connect(
            lambda visible: self.endpoint.setEchoMode(
                QLineEdit.EchoMode.Normal if visible else QLineEdit.EchoMode.Password
            )
        )
        form.addWidget(self.show_endpoint, 0, 5)
        form.addWidget(QLabel("Capture window"), 1, 0)
        self.window_box = QComboBox()
        form.addWidget(self.window_box, 1, 1, 1, 3)
        refresh = QPushButton("Refresh windows")
        refresh.clicked.connect(self.refresh_windows)
        form.addWidget(refresh, 1, 4)
        self.start_button = QPushButton("START OBSERVATION")
        self.start_button.clicked.connect(self.start_observation)
        form.addWidget(self.start_button, 1, 5)
        form.addWidget(QLabel("Session objective"), 3, 0)
        self.goal = QLineEdit()
        self.goal.setText("Observe the scene, track visible objects and report notable changes. Do not control the game.")
        self.goal.setMaxLength(500)
        form.addWidget(self.goal, 3, 1, 1, 4)
        form.addWidget(QLabel("Frame interval"), 2, 0)
        self.interval = QDoubleSpinBox()
        self.interval.setRange(0.5, 15.0)
        self.interval.setSingleStep(0.5)
        self.interval.setValue(2.0)
        self.interval.setSuffix(" s")
        form.addWidget(self.interval, 2, 1)
        form.addWidget(QLabel("JPEG quality"), 2, 2)
        self.quality = QDoubleSpinBox()
        self.quality.setDecimals(0)
        self.quality.setRange(40, 90)
        self.quality.setValue(72)
        form.addWidget(self.quality, 2, 3)
        form.addWidget(QLabel("Max width"), 2, 4)
        self.max_width = QComboBox()
        self.max_width.addItems(["960", "1280", "1600"])
        self.max_width.setCurrentText("1280")
        form.addWidget(self.max_width, 2, 5)
        self.stop_button = QPushButton("STOP")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_observation)
        form.addWidget(self.stop_button, 3, 5)
        form.addWidget(QLabel("Capture source"), 4, 0)
        self.capture_mode = QComboBox()
        self.capture_mode.addItem("Window (desktop pixels)", "window")
        self.capture_mode.addItem("Dedicated display (MSS)", "display")
        self.capture_mode.addItem("DXGI capture (select GPU + output)", "dxgi")
        self.capture_mode.addItem("OBS Game Capture (occlusion-resistant)", "obs")
        self.capture_mode.currentIndexChanged.connect(self.on_capture_mode_changed)
        form.addWidget(self.capture_mode, 4, 1)
        form.addWidget(QLabel("OBS source name"), 4, 2)
        self.obs_source = QLineEdit("DayZ Game Capture")
        form.addWidget(self.obs_source, 4, 3)
        form.addWidget(QLabel("OBS password"), 5, 0)
        self.obs_password = QLineEdit()
        self.obs_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.obs_password.setPlaceholderText("Local OBS WebSocket password")
        form.addWidget(self.obs_password, 5, 1, 1, 2)
        form.addWidget(QLabel("OBS address"), 5, 3)
        self.obs_url = QLineEdit("ws://127.0.0.1:4455")
        form.addWidget(self.obs_url, 5, 4, 1, 2)
        form.addWidget(QLabel("Display to capture"), 6, 0)
        self.display_box = QComboBox()
        form.addWidget(self.display_box, 6, 1, 1, 3)
        refresh_displays = QPushButton("Refresh displays")
        refresh_displays.clicked.connect(self.refresh_displays)
        form.addWidget(refresh_displays, 6, 4)
        form.addWidget(QLabel("DXGI GPU / output"), 7, 0)
        self.dxgi_output_box = QComboBox()
        form.addWidget(self.dxgi_output_box, 7, 1, 1, 3)
        refresh_dxgi = QPushButton("Discover DXGI GPUs")
        refresh_dxgi.clicked.connect(self.refresh_dxgi_outputs)
        form.addWidget(refresh_dxgi, 7, 4)
        outer.addWidget(connection)

        metrics = QHBoxLayout()
        self.frame_metric = self._metric("Frames", "0")
        self.latency_metric = self._metric("Pipeline latency", "—")
        self.object_metric = self._metric("Visible objects", "—")
        self.worker_metric = self._metric("Ready workers", "0")
        self.session_metric = self._metric("Session log", "Not recording")
        for metric in (self.frame_metric, self.latency_metric, self.object_metric,
                       self.worker_metric, self.session_metric):
            metrics.addWidget(metric, 1)
        outer.addLayout(metrics)

        self.tabs = QTabWidget()
        self.live_tab = QWidget()
        live_layout = QVBoxLayout(self.live_tab)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        preview_group = QGroupBox("Annotated live view")
        preview_layout = QVBoxLayout(preview_group)
        self.preview = QLabel("Waiting for first captured frame")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(640, 420)
        self.preview.setStyleSheet("background: #080d12; color: #8292a3; border: 1px solid #344252;")
        preview_layout.addWidget(self.preview, 1)
        self.scene_summary = QLabel("Scene summary will appear when the remote spatial worker returns a result.")
        self.scene_summary.setWordWrap(True)
        preview_layout.addWidget(self.scene_summary)
        splitter.addWidget(preview_group)

        detections_group = QGroupBox("Tracked detections")
        detections_layout = QVBoxLayout(detections_group)
        self.detections_table = QTableWidget(0, 7)
        self.detections_table.setHorizontalHeaderLabels(
            ["Track ID", "Class", "Confidence", "Region", "Screen centre", "Motion", "Age"]
        )
        self.detections_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.detections_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.detections_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        detections_layout.addWidget(self.detections_table)
        splitter.addWidget(detections_group)
        splitter.setSizes([760, 560])
        live_layout.addWidget(splitter)
        self.tabs.addTab(self.live_tab, "Live view")

        self.agents_tab = QWidget()
        agents_layout = QVBoxLayout(self.agents_tab)
        self.agent_table = QTableWidget(0, 5)
        self.agent_table.setHorizontalHeaderLabels(["Worker role", "Model / service", "State", "Last heartbeat", "Capabilities"])
        self.agent_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.agent_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        agents_layout.addWidget(self.agent_table)
        self.agent_note = QLabel(
            "Fabric roles: vision, spatial, reasoning and planner. Each role reports active-primary and warm-standby availability; memory and feedback evaluation are coordinated by the controller."
        )
        self.agent_note.setWordWrap(True)
        self.agent_note.setStyleSheet("color: #aab9c8;")
        agents_layout.addWidget(self.agent_note)
        self.tabs.addTab(self.agents_tab, "AI workers")

        self.decisions_tab = QWidget()
        decisions_layout = QVBoxLayout(self.decisions_tab)
        self.proposal_table = QTableWidget(0, 4)
        self.proposal_table.setHorizontalHeaderLabels(["Time", "Type", "Frame", "Proposal / details"])
        self.proposal_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.proposal_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        decisions_layout.addWidget(self.proposal_table)
        proposal_controls = QHBoxLayout()
        self.approve_proposal_button = QPushButton("APPROVE SELECTED — SANDBOX ONLY")
        self.approve_proposal_button.clicked.connect(lambda: self.decide_selected_proposal("approve"))
        proposal_controls.addWidget(self.approve_proposal_button)
        self.reject_proposal_button = QPushButton("REJECT SELECTED")
        self.reject_proposal_button.clicked.connect(lambda: self.decide_selected_proposal("reject"))
        proposal_controls.addWidget(self.reject_proposal_button)
        decisions_layout.addLayout(proposal_controls)
        safety_note = QLabel(
            "Approval executes only allowlisted simulator tools in the MatrixFlow sandbox. "
            "It cannot move the game character, inject keyboard/mouse input or control Windows."
        )
        safety_note.setWordWrap(True)
        safety_note.setStyleSheet("color: #e2ad55;")
        decisions_layout.addWidget(safety_note)
        self.tabs.addTab(self.decisions_tab, "Agent decisions")

        self.feedback_tab = QWidget()
        feedback_layout = QVBoxLayout(self.feedback_tab)
        feedback_help = QLabel(
            "Label the latest observation to create a local feedback record. These annotations are saved for later evaluation; they do not train a model automatically."
        )
        feedback_help.setWordWrap(True)
        feedback_layout.addWidget(feedback_help)
        self.latest_scene_label = QLabel("No scene result received yet.")
        self.latest_scene_label.setWordWrap(True)
        feedback_layout.addWidget(self.latest_scene_label)
        feedback_form = QFormLayout()
        self.outcome_box = QComboBox()
        self.outcome_box.addItems([
            "not reviewed", "prediction matched", "prediction incorrect", "unclear",
        ])
        feedback_form.addRow("Assessment", self.outcome_box)
        self.feedback_note = QTextEdit()
        self.feedback_note.setPlaceholderText("What did the AI miss or interpret correctly?")
        self.feedback_note.setMaximumHeight(140)
        feedback_form.addRow("Operator note", self.feedback_note)
        feedback_layout.addLayout(feedback_form)
        feedback_buttons = QHBoxLayout()
        self.save_feedback_button = QPushButton("SAVE LOCAL FEEDBACK")
        self.save_feedback_button.clicked.connect(self.save_feedback)
        feedback_buttons.addWidget(self.save_feedback_button)
        self.open_log_button = QPushButton("CHOOSE SESSION LOG")
        self.open_log_button.clicked.connect(self.choose_session_log)
        feedback_buttons.addWidget(self.open_log_button)
        feedback_layout.addLayout(feedback_buttons)
        self.session_file_label = QLabel("Session log has not been created.")
        self.session_file_label.setWordWrap(True)
        feedback_layout.addWidget(self.session_file_label)
        self.tabs.addTab(self.feedback_tab, "Feedback")

        self.diagnostics_tab = QWidget()
        diagnostics_layout = QVBoxLayout(self.diagnostics_tab)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(3000)
        diagnostics_layout.addWidget(self.log)
        self.tabs.addTab(self.diagnostics_tab, "Diagnostics")
        outer.addWidget(self.tabs, 1)

        footer = QLabel(
            "Read-only observer · endpoint is a private bearer credential and is never saved in the session log · "
            "no keyboard/mouse injection, game-memory access, game-file modification or anti-cheat bypass"
        )
        footer.setWordWrap(True)
        footer.setStyleSheet("color: #91a0af; font-size: 10px;")
        outer.addWidget(footer)
        self.setCentralWidget(root)

    def _metric(self, title: str, value: str) -> QWidget:
        panel = QGroupBox(title)
        layout = QVBoxLayout(panel)
        value_label = QLabel(value)
        value_label.setStyleSheet("font-size: 18px; font-weight: 900;")
        layout.addWidget(value_label)
        panel.value_label = value_label
        return panel

    def _set_metric(self, panel: QWidget, value: str):
        panel.value_label.setText(str(value))

    def on_capture_mode_changed(self):
        mode = self.capture_mode.currentData()
        use_obs = mode == "obs"
        use_display = mode == "display"
        use_dxgi = mode == "dxgi"
        self.window_box.setEnabled(mode == "window")
        self.display_box.setEnabled(use_display)
        self.dxgi_output_box.setEnabled(use_dxgi)
        self.obs_source.setEnabled(use_obs)
        self.obs_password.setEnabled(use_obs)
        self.obs_url.setEnabled(use_obs)
        if use_obs:
            self.log_message("OBS mode uses the named OBS source; configure Game Capture in OBS first.")
        elif use_display:
            self.log_message("MSS display mode captures the selected monitor; keep DayZ on that display in borderless mode.")
        elif use_dxgi:
            self.log_message("DXGI mode selects an explicit GPU adapter and output. Install requirements-dxgi.txt and discover outputs.")

    def refresh_windows(self):
        selected = self.window_box.currentData() if hasattr(self, "window_box") else None
        self.window_box.clear()
        try:
            windows = visible_windows()
            for window in windows:
                self.window_box.addItem(
                    f"{window.title}  ({window.width}×{window.height})",
                    str(window.title),
                )
            index = self.window_box.findData(selected)
            if index >= 0:
                self.window_box.setCurrentIndex(index)
            if not windows:
                self.log_message("No visible windows found. Open the target application and refresh.")
        except Exception as exc:
            self.log_message("Window enumeration failed: " + str(exc))

    def refresh_displays(self):
        selected = self.display_box.currentData() if hasattr(self, "display_box") else None
        self.display_box.clear()
        try:
            for display in list_displays():
                self.display_box.addItem(display.label, display.index)
            index = self.display_box.findData(selected)
            if index >= 0:
                self.display_box.setCurrentIndex(index)
            if self.display_box.count() == 0:
                self.log_message("No physical displays detected by MSS.")
        except Exception as exc:
            self.log_message("Display enumeration failed: " + str(exc))

    def refresh_dxgi_outputs(self):
        selected = self.dxgi_output_box.currentData() if hasattr(self, "dxgi_output_box") else None
        self.dxgi_output_box.clear()
        try:
            inventory = discover_dxgi_outputs()
            device_names = {device.index: device.name for device in inventory.devices}
            for output in inventory.outputs:
                gpu = device_names.get(output.device_index, f"GPU {output.device_index}")
                label = (
                    f"{gpu} — Output {output.output_index} "
                    f"({output.width}x{output.height})"
                    + (" · primary" if output.primary else "")
                )
                self.dxgi_output_box.addItem(
                    label, (output.device_index, output.output_index),
                )
            index = self.dxgi_output_box.findData(selected)
            if index >= 0:
                self.dxgi_output_box.setCurrentIndex(index)
            self.log_message(
                f"DXGI discovery: {len(inventory.devices)} GPU(s), "
                f"{len(inventory.outputs)} output(s)."
            )
        except Exception as exc:
            self.log_message("DXGI discovery failed: " + str(exc))

    def _start_session_log(self):
        directory = Path.home() / "Documents" / "MatrixFlowSessions"
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_path = directory / f"session_{stamp}_{self.session_id[:8]}.jsonl"
        self.session_path.write_text("", encoding="utf-8")
        self._set_metric(self.session_metric, "Recording locally")
        self.session_file_label.setText(str(self.session_path))

    def _append_record(self, record: dict):
        if self.session_path is None:
            self._start_session_log()
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        with self.session_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        self.event_count += 1

    def start_observation(self):
        if self.worker is not None and self.worker.isRunning():
            return
        try:
            endpoint = normalize_endpoint(self.endpoint.text())
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid endpoint", str(exc))
            return
        capture_mode = str(self.capture_mode.currentData() or "window")
        window_title = self.window_box.currentData()
        if capture_mode == "window" and not window_title:
            QMessageBox.warning(self, "No window selected", "Select a visible capture window first.")
            return
        if capture_mode == "display" and self.display_box.currentData() is None:
            QMessageBox.warning(self, "No display selected", "Refresh displays and select a physical monitor.")
            return
        dxgi_target = self.dxgi_output_box.currentData()
        if capture_mode == "dxgi" and not dxgi_target:
            QMessageBox.warning(self, "No DXGI output selected", "Install the optional DXcam dependency, then click Discover DXGI GPUs.")
            return
        if capture_mode == "obs" and not self.obs_source.text().strip():
            QMessageBox.warning(self, "No OBS source", "Enter the exact OBS Game Capture source name.")
            return
        self.session_id = str(uuid.uuid4())
        self.latest_scene = {}
        self.event_count = 0
        self._start_session_log()
        self.worker = ObserverWorker(
            endpoint=endpoint,
            window_title=str(window_title),
            session_id=self.session_id,
            goal=self.goal.text(),
            interval=float(self.interval.value()),
            quality=int(self.quality.value()),
            max_width=int(self.max_width.currentText()),
            capture_mode=capture_mode,
            obs_url=self.obs_url.text().strip(),
            obs_password=self.obs_password.text(),
            obs_source=self.obs_source.text().strip(),
            display_index=int(self.display_box.currentData() or 1),
            dxgi_device_index=int(dxgi_target[0]) if dxgi_target else 0,
            dxgi_output_index=int(dxgi_target[1]) if dxgi_target else 0,
        )
        self.worker.connection_changed.connect(self.on_connection)
        self.worker.worker_status.connect(self.on_worker_status)
        self.worker.preview_ready.connect(self.on_preview)
        self.worker.scene_ready.connect(self.on_scene)
        self.worker.agent_message.connect(self.on_agent_message)
        self.worker.log_message.connect(self.log_message)
        self.worker.start()
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.log_message(
            "Starting read-only OBS Game Capture: " + self.obs_source.text().strip()
            if capture_mode == "obs" else (
                f"Starting MSS display capture: Display {self.display_box.currentData()}"
                if capture_mode == "display" else (
                    f"Starting DXGI capture: GPU {dxgi_target[0]} / Output {dxgi_target[1]}"
                    if capture_mode == "dxgi" else f"Starting read-only observation of window: {window_title}"
                )
            )
        )

    def stop_observation(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            if not self.worker.wait(3500):
                self.log_message("Observer is still closing its WebSocket; wait for STOPPED.")
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def on_connection(self, state: str, detail: str):
        self.connection_label.setText(state)
        self.log_message(f"Connection: {state} — {detail}")
        if state in {"STOPPED", "FAILED"}:
            self.start_button.setEnabled(True)
            self.stop_button.setEnabled(False)

    def on_worker_status(self, status: dict):
        rows = module_rows(status)
        self.agent_table.setRowCount(0)
        for data in rows:
            row = self.agent_table.rowCount()
            self.agent_table.insertRow(row)
            values = [
                data["role"], data["model"], data["state"],
                str(data.get("last_seen") or "not reported"),
                data.get("capabilities", "not reported"),
            ]
            for col, value in enumerate(values):
                self.agent_table.setItem(row, col, QTableWidgetItem(value))
        ready = sum(1 for item in rows if item["state"] == "READY")
        self._set_metric(self.worker_metric, f"{ready}/{len(rows)}")
        self.log_message(f"Worker registry update: {ready} of {len(rows)} reported workers ready.")

    def on_preview(self, image_bytes: bytes):
        image = QImage.fromData(image_bytes, "JPEG")
        if image.isNull():
            return
        self.latest_pixmap = QPixmap.fromImage(image)
        self._scale_preview()

    def _scale_preview(self):
        if self.latest_pixmap is not None and not self.preview.size().isEmpty():
            self.preview.setPixmap(self.latest_pixmap.scaled(
                self.preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._scale_preview()

    def on_scene(self, payload: dict):
        self.latest_scene = payload
        frame_id = payload.get("frame_id")
        objects = payload.get("objects") or []
        latency = payload.get("pipeline_ms", payload.get("client_latency_ms", "—"))
        self._set_metric(self.frame_metric, str(frame_id if frame_id is not None else "—"))
        self._set_metric(self.latency_metric, f"{latency} ms")
        self._set_metric(self.object_metric, str(payload.get("object_count", len(objects))))
        self.scene_summary.setText(str(payload.get("summary") or "Scene processed; no summary supplied."))
        self.latest_scene_label.setText(
            f"Latest frame: {frame_id} · {len(objects)} tracked objects\n"
            + f"Objective: {payload.get('goal') or self.goal.text()}\n"
            + str(payload.get("summary") or "No scene description.")
        )
        self.detections_table.setRowCount(0)
        for obj in objects[:200]:
            row = self.detections_table.rowCount()
            self.detections_table.insertRow(row)
            for col, value in enumerate(object_row(obj)):
                self.detections_table.setItem(row, col, QTableWidgetItem(value))
        record = {
            "type": "scene_observation",
            "timestamp": payload.get("received_at") or datetime.now().astimezone().isoformat(),
            "session_id": self.session_id,
            "frame_id": frame_id,
            "pipeline_ms": payload.get("pipeline_ms"),
            "client_latency_ms": payload.get("client_latency_ms"),
            "screen_size": payload.get("screen_size"),
            "goal": payload.get("goal", self.goal.text()),
            "summary": payload.get("summary"),
            "object_count": payload.get("object_count", len(objects)),
            "objects": objects,
        }
        try:
            self._append_record(record)
        except Exception as exc:
            self.log_message("Could not record observation: " + str(exc))
        self.log_message(
            f"Frame {frame_id}: {len(objects)} objects · pipeline {latency} ms · "
            f"{payload.get('summary', '')}"
        )

    def on_agent_message(self, message: dict):
        kind = str(message.get("type") or "agent_event")
        payload = message.get("payload", message)
        if not isinstance(payload, dict):
            payload = {"value": payload}
        proposal_id = str(payload.get("proposal_id", ""))
        if kind == "agent_proposal" and proposal_id:
            self.pending_proposals[proposal_id] = payload
        elif kind == "action_result" and proposal_id:
            self.pending_proposals.pop(proposal_id, None)
        row = self.proposal_table.rowCount()
        self.proposal_table.insertRow(row)
        values = [
            datetime.now().astimezone().strftime("%H:%M:%S"),
            kind,
            str(payload.get("frame_id", "—")),
            json.dumps(payload, ensure_ascii=False)[:1800],
        ]
        for col, value in enumerate(values):
            item = QTableWidgetItem(value)
            if proposal_id:
                item.setData(Qt.ItemDataRole.UserRole, proposal_id)
            self.proposal_table.setItem(row, col, item)
        self.log_message(f"Agent message received: {kind}")
        try:
            self._append_record({
                "type": "agent_message", "timestamp": datetime.now().astimezone().isoformat(),
                "session_id": self.session_id, "message": message,
            })
        except Exception as exc:
            self.log_message("Could not record agent message: " + str(exc))

    def decide_selected_proposal(self, decision: str):
        row = self.proposal_table.currentRow()
        item = self.proposal_table.item(row, 0) if row >= 0 else None
        proposal_id = item.data(Qt.ItemDataRole.UserRole) if item else None
        proposal = self.pending_proposals.get(str(proposal_id)) if proposal_id else None
        if not proposal:
            QMessageBox.information(self, "No pending proposal", "Select a pending agent proposal first.")
            return
        if self.worker is None or not self.worker.isRunning():
            QMessageBox.warning(self, "Not connected", "Connect to the MatrixFlow fabric before approving or rejecting.")
            return
        if decision == "approve" and not proposal.get("requires_approval", True):
            QMessageBox.warning(self, "Invalid proposal", "This proposal does not meet the approval policy.")
            return
        command = {"type": "action_approval", "proposal_id": str(proposal_id),
                   "decision": decision}
        if self.worker.send_command(command):
            self.log_message(f"Operator {decision} sent for proposal {proposal_id}.")
        else:
            QMessageBox.warning(self, "Command not queued", "The WebSocket command queue is not available.")

    def save_feedback(self):
        if not self.latest_scene:
            QMessageBox.information(self, "No observation yet", "Wait for a scene result before labelling it.")
            return
        record = feedback_record(
            self.session_id, self.latest_scene,
            self.outcome_box.currentText(), self.feedback_note.toPlainText(),
        )
        try:
            self._append_record(record)
        except Exception as exc:
            QMessageBox.critical(self, "Feedback not saved", str(exc))
            return
        remote_sent = bool(self.worker and self.worker.isRunning()
                           and self.worker.send_command({"type": "operator_feedback", "payload": record}))
        self.feedback_note.clear()
        self.log_message(
            f"Saved feedback for frame {record.get('frame_id')}: {record['outcome']} "
            + ("and queued it to the server." if remote_sent else "locally only; server is not connected.")
        )
        QMessageBox.information(
            self, "Feedback saved",
            "The annotation is safely recorded locally. "
            + ("It was also queued for the MatrixFlow feedback evaluator." if remote_sent
               else "It was not sent remotely because the live connection is unavailable."),
        )

    def choose_session_log(self):
        filename, _ = QFileDialog.getSaveFileName(
            self, "Choose a session log", str(self.session_path or Path.home()),
            "JSON Lines (*.jsonl);;All files (*.*)",
        )
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() != ".jsonl":
            path = path.with_suffix(".jsonl")
        self.session_path = path
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")
        self.session_file_label.setText(str(path))
        self._set_metric(self.session_metric, "Recording locally")
        self.log_message("Session log path changed to: " + str(path))

    def log_message(self, message: str):
        self.log.appendPlainText(f"[{datetime.now().astimezone().strftime('%H:%M:%S')}] {message}")

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(3500)
        event.accept()


def main():
    parser = argparse.ArgumentParser(description=APP_NAME + " v3")
    parser.add_argument("--self-test", action="store_true", help="Run helper and import checks, then exit.")
    args = parser.parse_args()
    if args.self_test:
        from console_protocol import normalize_endpoint
        normalize_endpoint("wss://example.invalid/test")
        print("operator-console import/self-test passed")
        return 0
    app = QApplication(sys.argv)
    window = MatrixFlowOperatorConsole()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
