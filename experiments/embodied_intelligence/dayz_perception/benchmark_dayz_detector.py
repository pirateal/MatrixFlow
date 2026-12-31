from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * fraction))))
    return ordered[index]


def summarize_inference(
    latencies_ms: list[float],
    class_counts: dict[str, int],
    *,
    warmup_images: int,
    images_available: int,
    device: str,
    image_size: int,
) -> dict[str, Any]:
    count = len(latencies_ms)
    mean_ms = statistics.fmean(latencies_ms) if count else 0.0
    return {
        "iterations": count,
        "images_available": int(images_available),
        "warmup_images": int(warmup_images),
        "device": str(device),
        "image_size": int(image_size),
        "latency_ms_mean": round(mean_ms, 3) if count else None,
        "latency_ms_p50": round(percentile(latencies_ms, 0.50), 3) if count else None,
        "latency_ms_p95": round(percentile(latencies_ms, 0.95), 3) if count else None,
        "throughput_images_per_second": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
        "detections_per_inference": round(sum(class_counts.values()) / count, 3) if count else 0.0,
        "detections_by_class": dict(sorted(class_counts.items())),
    }


def list_validation_images(dataset: Path, max_images: int) -> list[Path]:
    folder = dataset / "images" / "val"
    if not folder.is_dir():
        raise FileNotFoundError(f"Validation image folder not found: {folder}")
    files = sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
    )
    if not files:
        raise ValueError(f"No supported validation images found in {folder}")
    return files[:max(1, min(4096, int(max_images)))]


def _sync_accelerator(device: str) -> None:
    if str(device).strip().casefold() == "cpu":
        return
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _count_result_classes(result: Any, class_counts: dict[str, int]) -> None:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return
    classes = getattr(boxes, "cls", None)
    if classes is None:
        return
    try:
        values = classes.tolist()
    except Exception:
        values = list(classes)
    names = getattr(result, "names", {}) or {}
    for value in values:
        class_id = int(value)
        label = str(names.get(class_id, class_id)) if isinstance(names, dict) else str(class_id)
        class_counts[label] = class_counts.get(label, 0) + 1


def write_report(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "detector_benchmark.json"
    csv_path = output_dir / "detector_benchmark.csv"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = report.get("summary") or {}
    row = {
        "weights": report.get("weights"),
        "dataset": report.get("dataset"),
        "created_at": report.get("created_at"),
        **{key: value for key, value in summary.items() if key != "detections_by_class"},
        "detections_by_class": json.dumps(summary.get("detections_by_class", {}), ensure_ascii=False),
    }
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return json_path, csv_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark a local DayZ detector on held-out validation images; defaults to CPU."
    )
    parser.add_argument("weights", help="Existing local checkpoint file, e.g. runs/dayz_npc/dayz_npc_v1/weights/best.pt")
    parser.add_argument("dataset", help="YOLO dataset containing images/val and data.yaml")
    parser.add_argument("--device", default="cpu", help="cpu by default; use 0 for the first CUDA GPU")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=64)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    weights = Path(args.weights).expanduser().resolve()
    dataset = Path(args.dataset).expanduser().resolve()
    if not weights.is_file():
        parser.error(f"Checkpoint not found: {weights}. This benchmark never downloads weights.")
    if not (dataset / "data.yaml").is_file():
        parser.error(f"Dataset data.yaml not found: {dataset / 'data.yaml'}")
    if not 320 <= args.imgsz <= 2048:
        parser.error("--imgsz must be between 320 and 2048")
    if not 0.01 <= args.conf <= 0.99:
        parser.error("--conf must be between 0.01 and 0.99")
    if not 0 <= args.warmup <= 1000 or not 1 <= args.iterations <= 10000:
        parser.error("warmup must be 0-1000 and iterations must be 1-10000")

    try:
        from PIL import Image
        import numpy as np
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Pillow, NumPy and Ultralytics are required. Install optional requirements-training.txt "
            "after reviewing LICENSING.md."
        ) from exc

    paths = list_validation_images(dataset, args.max_images)
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(np.asarray(image.convert("RGB")))

    model = YOLO(str(weights))
    device = str(args.device)
    latencies: list[float] = []
    class_counts: dict[str, int] = {}

    def infer(index: int, measure: bool) -> None:
        sample = images[index % len(images)]
        _sync_accelerator(device)
        start = time.perf_counter()
        results = model.predict(
            source=sample,
            imgsz=args.imgsz,
            conf=args.conf,
            device=device,
            verbose=False,
            stream=False,
        )
        _sync_accelerator(device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if results:
            _count_result_classes(results[0], class_counts)
        if measure:
            latencies.append(elapsed_ms)

    print(f"Checkpoint: {weights}")
    print(f"Validation images loaded: {len(images)}")
    print(f"Device: {device} (CPU is the default)")
    for index in range(args.warmup):
        infer(index, False)
    class_counts.clear()
    for index in range(args.iterations):
        infer(index, True)

    summary = summarize_inference(
        latencies,
        class_counts,
        warmup_images=args.warmup,
        images_available=len(images),
        device=device,
        image_size=args.imgsz,
    )
    report = {
        "schema": "matrixflow.dayz.detector-benchmark.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "weights": str(weights),
        "dataset": str(dataset),
        "confidence_threshold": args.conf,
        "summary": summary,
        "notes": [
            "This measures local image-to-detection inference, not the remote MatrixFlow relay or full pipeline.",
            "CPU is the default; GPU acceleration requires a compatible PyTorch/CUDA installation.",
            "The RX 570 is not assumed to be CUDA-capable. Select a device only after checking the local framework runtime.",
            "Validation performance does not establish generalisation to other DayZ maps, servers, weather or mods.",
        ],
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or (
        Path.home() / "Documents" / "MatrixFlowSessions" / f"dayz_detector_benchmark_{stamp}"
    )
    json_path, csv_path = write_report(report, output_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nReports saved:\n  {json_path}\n  {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
