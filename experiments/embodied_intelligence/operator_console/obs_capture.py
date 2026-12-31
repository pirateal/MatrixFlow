from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import uuid
from urllib.parse import urlparse

import websockets
from PIL import Image
from io import BytesIO


class OBSWebSocketError(RuntimeError):
    """OBS WebSocket connection or request failure."""


def obs_authentication(password: str, salt: str, challenge: str) -> str:
    """Build the OBS WebSocket v5 challenge-response authentication value."""
    secret = base64.b64encode(
        hashlib.sha256((password + salt).encode("utf-8")).digest()
    ).decode("ascii")
    return base64.b64encode(
        hashlib.sha256((secret + challenge).encode("utf-8")).digest()
    ).decode("ascii")


def validate_obs_url(url: str) -> str:
    parsed = urlparse(str(url).strip())
    if parsed.scheme != "ws" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("OBS WebSocket must use a local ws://127.0.0.1 or ws://localhost address.")
    if parsed.username or parsed.password:
        raise ValueError("Do not embed credentials in the OBS WebSocket URL.")
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise ValueError("OBS WebSocket URL must not contain a path, query or fragment.")
    if parsed.port is None:
        raise ValueError("Specify the OBS WebSocket port, normally 4455.")
    return url


class OBSWebSocketCapture:
    """Read-only screenshots from an OBS source via the OBS WebSocket v5 API."""

    def __init__(self, url: str = "ws://127.0.0.1:4455", password: str = "",
                 source_name: str = "DayZ Game Capture", timeout: float = 8.0):
        self.url = validate_obs_url(url)
        self.password = str(password or "")
        self.source_name = str(source_name or "").strip()
        if not self.source_name:
            raise ValueError("An OBS source name is required.")
        self.timeout = max(1.0, float(timeout))
        self._ws = None
        self._identified = False

    async def connect(self):
        if self._ws is not None and self._identified:
            return
        self._ws = await websockets.connect(
            self.url, open_timeout=self.timeout, close_timeout=3,
            ping_interval=15, ping_timeout=15, max_size=4 * 1024 * 1024,
        )
        try:
            hello = json.loads(await asyncio.wait_for(self._ws.recv(), self.timeout))
            if hello.get("op") != 0:
                raise OBSWebSocketError("OBS did not send a WebSocket Hello (protocol v5).")
            data = hello.get("d") or {}
            identify = {"op": 1, "d": {"rpcVersion": 1}}
            auth = data.get("authentication")
            if auth:
                if not self.password:
                    raise OBSWebSocketError("OBS WebSocket authentication is enabled; enter its password.")
                identify["d"]["authentication"] = obs_authentication(
                    self.password, str(auth.get("salt", "")),
                    str(auth.get("challenge", "")),
                )
            await self._ws.send(json.dumps(identify, separators=(",", ":")))
            identified = json.loads(await asyncio.wait_for(self._ws.recv(), self.timeout))
            if identified.get("op") != 2:
                reason = (identified.get("d") or {}).get("message", "OBS rejected the connection.")
                raise OBSWebSocketError(str(reason))
            self._identified = True
        except Exception:
            await self.close()
            raise

    async def capture(self, max_width: int = 1600, quality: int = 80) -> Image.Image:
        await self.connect()
        request_id = str(uuid.uuid4())
        request = {
            "op": 6,
            "d": {
                "requestType": "GetSourceScreenshot",
                "requestId": request_id,
                "requestData": {
                    "sourceName": self.source_name,
                    "imageFormat": "jpg",
                    "imageWidth": int(max(320, min(3840, max_width))),
                    "imageCompressionQuality": int(max(40, min(100, quality))),
                },
            },
        }
        await self._ws.send(json.dumps(request, separators=(",", ":")))
        deadline = asyncio.get_running_loop().time() + self.timeout
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise OBSWebSocketError("Timed out waiting for OBS source screenshot.")
            message = json.loads(await asyncio.wait_for(self._ws.recv(), remaining))
            if message.get("op") != 7:
                continue
            data = message.get("d") or {}
            if data.get("requestId") != request_id:
                continue
            status = data.get("requestStatus") or {}
            if not status.get("result"):
                raise OBSWebSocketError(str(status.get("comment") or "OBS screenshot request failed."))
            image_data = (data.get("responseData") or {}).get("imageData", "")
            if not isinstance(image_data, str) or "," not in image_data:
                raise OBSWebSocketError("OBS returned an invalid screenshot payload.")
            encoded = image_data.split(",", 1)[1]
            try:
                raw = base64.b64decode(encoded, validate=True)
                image = Image.open(BytesIO(raw)).convert("RGB")
                image.load()
                return image
            except Exception as exc:
                raise OBSWebSocketError("Could not decode the OBS screenshot.") from exc

    async def close(self):
        ws, self._ws = self._ws, None
        self._identified = False
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.close()
