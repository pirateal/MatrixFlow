from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train an optional Ultralytics YOLO detector from a Daisy DayZ dataset."
    )
    parser.add_argument("dataset", help="Folder containing data.yaml and images/{train,val}")
    parser.add_argument("--weights", default="yolov8n.pt", help="Base checkpoint name or local checkpoint path")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu", help="cpu by default; use 0 for first CUDA GPU")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default="runs/dayz_npc")
    parser.add_argument("--name", default="dayz_npc_v1")
    args = parser.parse_args()

    dataset = Path(args.dataset).expanduser().resolve()
    data_yaml = dataset / "data.yaml"
    if not data_yaml.is_file():
        parser.error(f"Dataset file not found: {data_yaml}")
    if not 1 <= args.epochs <= 1000:
        parser.error("--epochs must be between 1 and 1000")
    if not 320 <= args.imgsz <= 2048:
        parser.error("--imgsz must be between 320 and 2048")
    if not 1 <= args.batch <= 256:
        parser.error("--batch must be between 1 and 256")
    if not 0 <= args.workers <= 64:
        parser.error("--workers must be between 0 and 64")
    if not 0 <= args.patience <= 100:
        parser.error("--patience must be between 0 and 100")

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit(
            "Ultralytics is not installed. Install the optional requirements-training.txt "
            "only after reviewing the licensing terms."
        )

    print(f"Dataset: {data_yaml}")
    print(f"Device: {args.device}; epochs: {args.epochs}; image size: {args.imgsz}")
    print("Training does not start unless this script is explicitly run.")
    model = YOLO(args.weights)
    result = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        seed=args.seed,
        project=args.project,
        name=args.name,
        exist_ok=False,
        cache=False,
        plots=True,
        verbose=True,
    )

    trainer = getattr(model, "trainer", None)
    save_dir = Path(getattr(trainer, "save_dir", args.project + "/" + args.name)).resolve()
    best = save_dir / "weights" / "best.pt"
    last = save_dir / "weights" / "last.pt"
    metadata = {
        "schema": "matrixflow.dayz.training-run.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset),
        "base_weights": args.weights,
        "device": args.device,
        "epochs_requested": args.epochs,
        "image_size": args.imgsz,
        "batch": args.batch,
        "seed": args.seed,
        "best_checkpoint": str(best) if best.is_file() else None,
        "last_checkpoint": str(last) if last.is_file() else None,
        "license_notice": "Review the selected detector code, base weights and trained-model licensing before redistribution or deployment.",
    }
    (save_dir / "matrixflow_training_run.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))
    if not best.is_file():
        raise SystemExit("Training ended without producing weights/best.pt; inspect the Ultralytics run log.")
    print("Training completed. No checkpoint was deployed automatically.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
