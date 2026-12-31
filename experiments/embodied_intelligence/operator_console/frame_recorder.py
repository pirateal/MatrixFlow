from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from io import BytesIO

from PIL import Image


class FrameRecorder:
    """Append-only local image archive with SHA-256 verification metadata."""

    def __init__(self, archive_dir: str | Path, max_bytes: int = 2 * 1024**3):
        self.archive_dir = Path(archive_dir).expanduser().resolve()
        self.frames_dir = self.archive_dir / "frames"
        self.manifest_path = self.archive_dir / "manifest.jsonl"
        self.max_bytes = max(1, int(max_bytes))
        self._lock = threading.Lock()
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        if self.frames_dir.resolve().parent != self.archive_dir:
            raise ValueError("Frame directory must not resolve outside the archive folder")
        self._bytes_written = sum(
            item.stat().st_size for item in self.frames_dir.glob("*.jpg") if item.is_file()
        )

    @property
    def bytes_written(self) -> int:
        with self._lock:
            return self._bytes_written

    def record(
        self,
        frame_id: int,
        image_bytes: bytes,
        source_kind: str,
        source_name: str,
        captured_at: str | None = None,
        health: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(frame_id, int) or frame_id < 0:
            raise ValueError("frame_id must be a non-negative integer")
        if not isinstance(image_bytes, (bytes, bytearray)) or not image_bytes:
            raise ValueError("image_bytes must contain an encoded image")
        payload = bytes(image_bytes)
        digest = hashlib.sha256(payload).hexdigest()
        try:
            with Image.open(BytesIO(payload)) as image:
                image_format = str(image.format or "").upper()
                width, height = image.size
                image.verify()
        except Exception as exc:
            raise ValueError("image_bytes is not a valid image") from exc
        if image_format not in {"JPEG", "JPG"}:
            raise ValueError("Only JPEG frames are supported in this archive version")
        if width <= 0 or height <= 0:
            raise ValueError("image has invalid dimensions")

        filename = f"frame_{frame_id:08d}_{time.time_ns()}_{digest[:12]}.jpg"
        final_path = self.frames_dir / filename
        temp_path = self.frames_dir / (filename + ".tmp")
        record = {
            "schema": "matrixflow.observation.frame.v1",
            "sequence": frame_id,
            "captured_at": captured_at or datetime.now(timezone.utc).astimezone().isoformat(),
            "source": {
                "kind": str(source_kind)[:48],
                "name": str(source_name)[:160],
            },
            "image": {
                "file": f"frames/{filename}",
                "encoding": "jpeg",
                "mime_type": "image/jpeg",
                "width": int(width),
                "height": int(height),
                "bytes": len(payload),
                "sha256": digest,
            },
            "health": dict(health or {}),
        }
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"

        with self._lock:
            if self._bytes_written + len(payload) > self.max_bytes:
                raise OSError(
                    f"Recording limit reached ({self.max_bytes} bytes). "
                    "Stop recording or choose a larger storage limit."
                )
            try:
                with temp_path.open("xb") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_path, final_path)
                with self.manifest_path.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(line)
                    handle.flush()
                    os.fsync(handle.fileno())
            except Exception:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                try:
                    final_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            self._bytes_written += len(payload)
        return record


def load_manifest(archive_dir: str | Path, max_records: int = 200_000) -> list[dict[str, Any]]:
    root = Path(archive_dir).expanduser().resolve()
    manifest = root / "manifest.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"No manifest.jsonl found in {root}")
    records: list[dict[str, Any]] = []
    with manifest.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            if len(records) >= max_records:
                raise ValueError(f"Archive exceeds the {max_records} record safety limit")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in manifest line {line_number}") from exc
            if not isinstance(record, dict) or record.get("schema") != "matrixflow.observation.frame.v1":
                raise ValueError(f"Unsupported record on manifest line {line_number}")
            records.append(record)
    return records


def read_verified_frame(archive_dir: str | Path, record: dict[str, Any]) -> bytes:
    root = Path(archive_dir).expanduser().resolve()
    relative = Path(str((record.get("image") or {}).get("file") or ""))
    if relative.is_absolute() or not relative.parts or any(part in {"..", "."} for part in relative.parts):
        raise ValueError("Archive frame path is not a safe relative path")
    path = (root / relative).resolve()
    if root not in path.parents or not path.is_file():
        raise FileNotFoundError("Referenced frame does not exist inside this archive")
    payload = path.read_bytes()
    expected = str((record.get("image") or {}).get("sha256") or "")
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Frame checksum mismatch; archive image may be damaged")
    return payload
