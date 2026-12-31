from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained DayZ detector on the YOLO validation split.")
    parser.add_argument("weights", help="Path to best.pt")
    parser.add_argument("dataset", help="Dataset folder containing data.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--project", default="runs/dayz_npc_eval")
    parser.add_argument("--name", default="validation")
    args = parser.parse_args()

    weights = Path(args.weights).expanduser().resolve()
    dataset = Path(args.dataset).expanduser().resolve()
    data_yaml = dataset / "data.yaml"
    if not weights.is_file():
        parser.error(f"Checkpoint not found: {weights}")
    if not data_yaml.is_file():
        parser.error(f"Dataset data.yaml not found: {data_yaml}")
    if not 320 <= args.imgsz <= 2048:
        parser.error("--imgsz must be between 320 and 2048")

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("Ultralytics is not installed; install optional training requirements after reviewing its license.")

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        plots=True,
        verbose=True,
    )

    def metric_value(name: str):
        value = getattr(getattr(metrics, "box", None), name, None)
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    save_dir = Path(getattr(metrics, "save_dir", args.project + "/" + args.name)).resolve()
    report = {
        "schema": "matrixflow.dayz.validation-report.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "weights": str(weights),
        "dataset": str(dataset),
        "split": "val",
        "device": args.device,
        "image_size": args.imgsz,
        "metrics": {
            "precision": metric_value("mp"),
            "recall": metric_value("mr"),
            "map50": metric_value("map50"),
            "map50_95": metric_value("map"),
        },
        "note": "Validation metrics are meaningful only when the dataset split is representative and temporally/group separated.",
    }
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "matrixflow_validation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
