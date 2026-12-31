from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import platform
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from display_capture import FrameHealth
from dxgi_capture import DxcamCapture, discover_dxgi_outputs


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * fraction))))
    return ordered[index]


def summarize_samples(
    *,
    duration_seconds: float,
    frame_times: list[float],
    capture_durations_ms: list[float],
    empty_polls: int,
    health_samples: list[dict[str, Any]],
    frame_size: tuple[int, int] | None,
) -> dict[str, Any]:
    elapsed = max(0.0, float(duration_seconds))
    intervals_ms = [
        (later - earlier) * 1000.0
        for earlier, later in zip(frame_times, frame_times[1:])
        if later >= earlier
    ]
    fresh_frames = len(frame_times)
    polls = fresh_frames + max(0, int(empty_polls))
    states = [str(item.get("state", "UNKNOWN")) for item in health_samples]
    return {
        "duration_seconds": round(elapsed, 3),
        "fresh_frames": fresh_frames,
        "fresh_fps": round(fresh_frames / elapsed, 2) if elapsed > 0 else 0.0,
        "polls": polls,
        "no_new_frame_polls": max(0, int(empty_polls)),
        "no_new_frame_percent": round(100.0 * empty_polls / polls, 2) if polls else 0.0,
        "capture_call_ms_p50": round(percentile(capture_durations_ms, 0.50) or 0.0, 3),
        "capture_call_ms_p95": round(percentile(capture_durations_ms, 0.95) or 0.0, 3),
        "frame_interval_ms_p50": round(percentile(intervals_ms, 0.50) or 0.0, 3),
        "frame_interval_ms_p95": round(percentile(intervals_ms, 0.95) or 0.0, 3),
        "black_frames": states.count("BLACK_FRAME"),
        "unchanged_warnings": states.count("UNCHANGED_FRAMES"),
        "last_frame_size": list(frame_size) if frame_size else None,
    }


def benchmark_output(
    *,
    device_index: int,
    output_index: int,
    output_label: str,
    duration: float = 10.0,
    warmup: float = 1.0,
    target_fps: int = 60,
    poll_hz: int = 240,
    max_width: int = 1280,
) -> dict[str, Any]:
    if duration < 1.0 or duration > 300.0:
        raise ValueError("duration must be between 1 and 300 seconds")
    if warmup < 0.0 or warmup > 30.0:
        raise ValueError("warmup must be between 0 and 30 seconds")
    target_fps = max(1, min(120, int(target_fps)))
    poll_hz = max(1, min(1000, int(poll_hz)))
    poll_interval = 1.0 / poll_hz
    capture = DxcamCapture(device_index, output_index, target_fps=target_fps)
    health = FrameHealth()
    frame_times: list[float] = []
    capture_durations: list[float] = []
    health_samples: list[dict[str, Any]] = []
    empty_polls = 0
    frame_size = None

    try:
        capture.open()
        warmup_end = time.perf_counter() + warmup
        while time.perf_counter() < warmup_end:
            capture.capture(max_width, new_frame_only=True)
            time.sleep(poll_interval)

        start = time.perf_counter()
        deadline = start + duration
        while time.perf_counter() < deadline:
            before = time.perf_counter()
            image = capture.capture(max_width, new_frame_only=True)
            after = time.perf_counter()
            capture_durations.append((after - before) * 1000.0)
            if image is None:
                empty_polls += 1
            else:
                frame_times.append(after)
                frame_size = image.size
                health_samples.append(health.inspect(image))
            remaining = poll_interval - (time.perf_counter() - before)
            if remaining > 0:
                time.sleep(remaining)
        actual_duration = time.perf_counter() - start
        summary = summarize_samples(
            duration_seconds=actual_duration,
            frame_times=frame_times,
            capture_durations_ms=capture_durations,
            empty_polls=empty_polls,
            health_samples=health_samples,
            frame_size=frame_size,
        )
        summary.update({
            "status": "ok" if frame_times else "no_fresh_frames",
            "device_index": int(device_index),
            "output_index": int(output_index),
            "output_label": str(output_label),
            "target_fps": target_fps,
            "poll_hz": poll_hz,
            "max_width": int(max_width),
        })
        return summary
    finally:
        capture.close()


def write_report(results: list[dict[str, Any]], output_dir: Path, metadata: dict[str, Any]) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "dxgi_benchmark.json"
    csv_path = output_dir / "dxgi_benchmark.csv"
    payload = {
        "schema": "matrixflow.dxgi.benchmark.v1",
        "created_at": datetime.now().astimezone().isoformat(),
        "environment": metadata,
        "results": results,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    columns = [
        "capture_state_label", "status", "device_index", "output_index", "output_label", "target_fps",
        "fresh_frames", "fresh_fps", "no_new_frame_percent",
        "capture_call_ms_p50", "capture_call_ms_p95",
        "frame_interval_ms_p50", "frame_interval_ms_p95",
        "black_frames", "unchanged_warnings", "last_frame_size", "error",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    return json_path, csv_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark fresh DXGI frames across the GPUs and monitor outputs detected by DXcam."
    )
    parser.add_argument("--list", action="store_true", help="List GPUs and outputs without benchmarking.")
    parser.add_argument("--device-index", type=int, help="Optional DXcam GPU device index.")
    parser.add_argument("--output-index", type=int, help="Optional DXcam output index.")
    parser.add_argument("--duration", type=float, default=10.0, help="Measurement duration per output (1-300 seconds).")
    parser.add_argument("--warmup", type=float, default=1.0, help="Warm-up duration per output (0-30 seconds).")
    parser.add_argument("--target-fps", type=int, default=60, help="DXcam capture-loop target (1-120).")
    parser.add_argument("--poll-hz", type=int, default=240, help="Maximum client poll frequency (1-1000).")
    parser.add_argument("--max-width", type=int, default=1280, help="Maximum returned image width.")
    parser.add_argument("--label", default="unspecified", help="Optional operator label, e.g. foreground, background, minimized.")
    parser.add_argument("--output-dir", type=Path, help="Report directory; defaults to Documents/MatrixFlowSessions.")
    args = parser.parse_args()

    try:
        inventory = discover_dxgi_outputs()
    except Exception as exc:
        print(f"DXGI discovery failed: {type(exc).__name__}: {exc}")
        return 2

    names = {device.index: device.name for device in inventory.devices}
    if args.list:
        for device in inventory.devices:
            print(f"GPU {device.index}: {device.name} | VRAM={device.dedicated_vram_mb} MiB | vendor={device.vendor_id}")
        for output in inventory.outputs:
            print(output.label)
        return 0

    outputs = [
        item for item in inventory.outputs
        if (args.device_index is None or item.device_index == args.device_index)
        and (args.output_index is None or item.output_index == args.output_index)
    ]
    if not outputs:
        print("No outputs matched the requested GPU/output filter.")
        return 2

    results = []
    for output in outputs:
        label = f"{names.get(output.device_index, 'GPU ' + str(output.device_index))} / {output.label}"
        print(f"\nBenchmarking {label} ...")
        try:
            result = benchmark_output(
                device_index=output.device_index,
                output_index=output.output_index,
                output_label=label,
                duration=args.duration,
                warmup=args.warmup,
                target_fps=args.target_fps,
                poll_hz=args.poll_hz,
                max_width=args.max_width,
            )
        except Exception as exc:
            result = {
                "status": "error",
                "device_index": output.device_index,
                "output_index": output.output_index,
                "output_label": label,
                "error": f"{type(exc).__name__}: {exc}",
            }
        result["capture_state_label"] = str(args.label)[:64]
        results.append(result)
        print(json.dumps(result, ensure_ascii=False))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or (
        Path.home() / "Documents" / "MatrixFlowSessions" / f"dxgi_benchmark_{stamp}"
    )
    metadata = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "dxcam": importlib.metadata.version("dxcam"),
        "target_fps": args.target_fps,
        "poll_hz": args.poll_hz,
        "duration_per_output_seconds": args.duration,
        "warmup_seconds": args.warmup,
        "max_width": args.max_width,
        "capture_state_label": str(args.label)[:64],
    }
    json_path, csv_path = write_report(results, output_dir, metadata)
    print(f"\nReports saved:\n  {json_path}\n  {csv_path}")
    return 0 if any(item.get("status") == "ok" for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
