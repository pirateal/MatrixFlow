from __future__ import annotations

import argparse
import json
from pathlib import Path

from annotation_store import export_yolo_dataset


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export manually labelled Daisy/DayZ frames as a YOLO detection dataset."
    )
    parser.add_argument("archive", help="Capture archive with manifest.jsonl and annotations.jsonl")
    parser.add_argument("output", help="New or empty output directory")
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument(
        "--group-size", type=int, default=30,
        help="Keep each contiguous block of this many frames in one split to reduce temporal leakage.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = export_yolo_dataset(
        Path(args.archive), Path(args.output),
        validation_ratio=args.validation_ratio,
        group_size=args.group_size,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))
    print(f"YOLO dataset exported to: {Path(args.output).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
