"""Distributed mathematical fractal image generation over the existing Hypercloud pool.

Workers return bounded 128x128 grayscale pixel tiles. The controller independently
recomputes each tile, colourizes the verified pixels, and writes a standard PNG.
No model weights, arbitrary code, or large image buffers cross the worker RPC.
"""
from __future__ import annotations

import base64
import colorsys
import hashlib
import json
import math
import struct
import time
import zlib
from pathlib import Path
from typing import Any

try:
    from .compute_benchmarks import reference_compute_output
except ImportError:
    from compute_benchmarks import reference_compute_output


def build_image_suite(
    image_width: int = 2048,
    image_height: int = 2048,
    tile_size: int = 128,
    max_iter: int = 180,
) -> list[dict[str, Any]]:
    if type(image_width) is not int or not 128 <= image_width <= 2048:
        raise ValueError("image_width must be an integer in 128..2048")
    if type(image_height) is not int or not 128 <= image_height <= 2048:
        raise ValueError("image_height must be an integer in 128..2048")
    if type(tile_size) is not int or tile_size != 128:
        raise ValueError("tile_size must be 128 for bounded worker results")
    if type(max_iter) is not int or not 16 <= max_iter <= 255:
        raise ValueError("max_iter must be an integer in 16..255")
    tasks = []
    for y0 in range(0, image_height, tile_size):
        for x0 in range(0, image_width, tile_size):
            width = min(tile_size, image_width - x0)
            height = min(tile_size, image_height - y0)
            task_id = f"image-mandelbrot-x{x0}-y{y0}"
            tasks.append({
                "task_id": task_id,
                "capability": "image.fractal_tile",
                "payload": {
                    "image_width": image_width, "image_height": image_height,
                    "x0": x0, "y0": y0, "width": width, "height": height,
                    "max_iter": max_iter,
                },
                "max_attempts": 3,
            })
    return tasks


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def assemble_fractal_png(
    image_width: int,
    image_height: int,
    tiles: list[dict[str, Any]],
    max_iter: int,
) -> bytes:
    """Assemble verified iteration-count tiles into a colour RGB PNG."""
    canvas = bytearray(image_width * image_height)
    covered = bytearray(image_width * image_height)
    for tile in tiles:
        x0, y0, width, height = tile["tile"]
        raw = base64.b64decode(tile["pixels_b64"], validate=True)
        if len(raw) != width * height:
            raise ValueError("fractal tile pixel count mismatch")
        if hashlib.sha256(raw).hexdigest() != tile["pixel_sha256"]:
            raise ValueError("fractal tile digest mismatch")
        for row in range(height):
            dst = (y0 + row) * image_width + x0
            src = row * width
            canvas[dst:dst + width] = raw[src:src + width]
            covered[dst:dst + width] = b"\x01" * width
    if not all(covered):
        raise ValueError("fractal image has missing tile pixels")

    palette = []
    for value in range(max_iter + 1):
        if value >= max_iter:
            palette.append((0, 0, 0))
        else:
            hue = (0.68 + (value / max_iter) * 0.92) % 1.0
            rgb = colorsys.hsv_to_rgb(hue, 0.92, 0.98)
            palette.append(tuple(int(channel * 255) for channel in rgb))

    scanlines = bytearray()
    for y in range(image_height):
        scanlines.append(0)
        row = canvas[y * image_width:(y + 1) * image_width]
        for value in row:
            scanlines.extend(palette[min(value, max_iter)])
    ihdr = struct.pack(">2I5B", image_width, image_height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(scanlines), level=9))
        + _png_chunk(b"IEND", b"")
    )


def run_image_campaign(
    manager,
    *,
    timeout_seconds: float = 900.0,
    image_width: int = 2048,
    image_height: int = 2048,
    tile_size: int = 128,
    max_iter: int = 180,
    image_path: str | Path = "hypercloud-fractal.png",
    report_path: str | Path = "hypercloud-image-report.json",
) -> dict[str, Any]:
    """Run a verified eight-worker image job through existing HardwarePool leases."""
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    initial = manager.snapshot()
    online = [w for w in initial["workers"] if w["status"] == "online"]
    if len(online) != 8 or initial["pool"]["active_online"] != 4 or initial["pool"]["standby_online"] != 4:
        raise RuntimeError("image campaign requires eight online workers in a 4-active/4-standby pool")

    entries = build_image_suite(image_width, image_height, tile_size, max_iter)
    target_workers = {w["worker_id"] for w in online}
    scale_at = time.time()
    manager.set_active_capacity(8)
    try:
        deadline_ready = time.monotonic() + min(30.0, timeout_seconds)
        while time.monotonic() < deadline_ready:
            snap = manager.snapshot()
            ack = {w["worker_id"] for w in snap["workers"]
                   if w["status"] == "online" and w["role"] == "active"
                   and w["last_seen"] >= scale_at + 0.05}
            if ack == target_workers:
                break
            time.sleep(0.25)
        else:
            raise TimeoutError("all eight workers did not acknowledge image-job promotion")

        expected = {
            item["task_id"]: reference_compute_output({
                "protocol_version": 1, "task_id": item["task_id"],
                "capability": item["capability"], "payload": item["payload"],
            }) for item in entries
        }
        submitted_at = time.time()
        ordered = sorted(target_workers)
        for index, item in enumerate(entries):
            requirements = {"initial_worker_id": ordered[index]} if index < 8 else None
            manager.submit(
                item["task_id"], item["capability"], item["payload"],
                requirements=requirements, max_attempts=3, now=submitted_at,
            )

        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            states = [manager.task(item["task_id"]) for item in entries]
            failed = [task["task_id"] for task in states if task["status"] == "failed"]
            if failed:
                raise RuntimeError("image tasks exhausted retries: " + ", ".join(failed[:8]))
            if all(task["status"] == "completed" for task in states):
                break
            time.sleep(0.4)
        else:
            pending = [task["task_id"] for task in states if task["status"] != "completed"]
            raise TimeoutError("image campaign timed out; pending: " + ", ".join(pending[:12]))

        tile_outputs = []
        worker_stats: dict[str, dict[str, Any]] = {}
        compute_seconds = 0.0
        for item in entries:
            task = manager.task(item["task_id"])
            result = task["result"]
            if not isinstance(result, dict) or result.get("status") != "success":
                raise AssertionError("worker returned no successful image tile: " + item["task_id"])
            output = result.get("output")
            if output != expected[item["task_id"]]:
                raise AssertionError("independent image tile verification failed: " + item["task_id"])
            if len(json.dumps(output, separators=(",", ":")).encode()) > 48 * 1024:
                raise AssertionError("image tile result exceeds safe RPC payload budget")
            tile_outputs.append(output)
            worker_id = result["worker_id"]
            stat = worker_stats.setdefault(worker_id, {
                "worker_id": worker_id,
                "architecture": manager.worker(worker_id)["architecture"],
                "tasks": 0, "compute_seconds": 0.0,
            })
            stat["tasks"] += 1
            stat["compute_seconds"] += float(result.get("compute_seconds", 0.0))
            compute_seconds += float(result.get("compute_seconds", 0.0))

        if len(worker_stats) != 8:
            raise AssertionError("image workload did not use all eight workers: " +
                                 json.dumps(sorted(target_workers - set(worker_stats))))
        png = assemble_fractal_png(image_width, image_height, tile_outputs, max_iter)
        image_path = Path(image_path)
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(png)
        image_sha = hashlib.sha256(png).hexdigest()
        report = {
            "schema_version": 1,
            "campaign": "matrixflow-hypercloud-fractal-image-v1",
            "formula": "Mandelbrot z(n+1)=z(n)^2+c",
            "image_width": image_width, "image_height": image_height,
            "tile_size": tile_size, "max_iterations": max_iter,
            "tasks_submitted": len(entries), "tasks_completed": len(entries),
            "tasks_verified": len(entries), "all_results_verified": True,
            "workers_expected": 8, "workers_used": len(worker_stats),
            "worker_distribution": worker_stats,
            "worker_compute_seconds_sum": round(compute_seconds, 6),
            "png_bytes": len(png), "png_sha256": image_sha,
            "image_path": str(image_path),
            "completed_at": time.time(),
        }
        Path(report_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return report
    finally:
        manager.set_active_capacity(4)
