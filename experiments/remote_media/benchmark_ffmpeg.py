#!/usr/bin/env python3
"""Reproducible CPU FFmpeg encode/decode baseline for MatrixFlow remote media.

Generates synthetic testsrc2 video, encodes it to H.264, then decodes it to
the null muxer. No external media or GPU is required.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


def run_timed(command: list[str]) -> float:
    start = time.perf_counter()
    subprocess.run(command, text=True, stdout=subprocess.PIPE,
                   stderr=subprocess.PIPE, check=True)
    return time.perf_counter() - start


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=15)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    if min(args.seconds, args.width, args.height, args.fps, args.threads) < 1:
        parser.error("all numeric options must be positive")

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg executable not found")
    frames = args.seconds * args.fps

    with tempfile.TemporaryDirectory(prefix="matrixflow-media-") as tmp:
        video = Path(tmp) / "synthetic-h264.mp4"
        encode_cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i",
            f"testsrc2=size={args.width}x{args.height}:rate={args.fps}",
            "-t", str(args.seconds), "-an", "-c:v", "libx264",
            "-preset", "ultrafast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-threads", str(args.threads), str(video),
        ]
        encode_seconds = run_timed(encode_cmd)

        decode_cmd = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-threads",
            str(args.threads), "-i", str(video), "-an", "-f", "null", "-",
        ]
        decode_seconds = run_timed(decode_cmd)

        result = {
            "benchmark": "matrixflow_remote_media_cpu_baseline",
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "ffmpeg": subprocess.run(
                [ffmpeg, "-version"], text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, check=True
            ).stdout.splitlines()[0],
            "codec": "H.264/libx264",
            "preset": "ultrafast",
            "threads_requested": args.threads,
            "width": args.width,
            "height": args.height,
            "fps": args.fps,
            "duration_seconds": args.seconds,
            "frames_expected": frames,
            "encoded_file_bytes": video.stat().st_size,
            "encode_wall_seconds": round(encode_seconds, 4),
            "encode_throughput_fps": round(frames / encode_seconds, 2),
            "decode_wall_seconds": round(decode_seconds, 4),
            "decode_throughput_fps": round(frames / decode_seconds, 2),
            "note": "CPU baseline only; not a browser, network, or GPU benchmark.",
        }
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
