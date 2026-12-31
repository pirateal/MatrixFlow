from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any


def _load_frame_manifest(archive: Path) -> list[dict[str, Any]]:
    path = archive / "manifest.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"No manifest.jsonl found in {archive}")
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            if len(records) >= 200_000:
                raise ValueError("Archive exceeds the 200000 frame safety limit")
            record = json.loads(line)
            if not isinstance(record, dict) or record.get("schema") != "matrixflow.observation.frame.v1":
                raise ValueError(f"Unsupported frame record on line {line_number}")
            records.append(record)
    return records


def _read_verified_frame(archive: Path, record: dict[str, Any]) -> bytes:
    image = record.get("image") or {}
    relative = Path(str(image.get("file") or ""))
    if relative.is_absolute() or not relative.parts or any(part in {"..", "."} for part in relative.parts):
        raise ValueError("Unsafe image path in capture manifest")
    path = (archive / relative).resolve()
    if archive not in path.parents or not path.is_file():
        raise FileNotFoundError("Frame is missing or outside the capture archive")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != str(image.get("sha256") or ""):
        raise ValueError("Frame checksum mismatch")
    return payload


CLASS_NAMES = (
    "player",
    "infected",
    "survivor_npc",
    "animal",
    "vehicle",
    "item",
    "structure",
    "other",
)
SCHEMA = "matrixflow.dayz.annotation.v1"


def validate_box(box: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(box, dict):
        raise ValueError("Each annotation box must be an object")
    class_id = int(box.get("class_id", -1))
    if class_id < 0 or class_id >= len(CLASS_NAMES):
        raise ValueError(f"class_id must be between 0 and {len(CLASS_NAMES) - 1}")
    bbox = box.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("bbox must contain normalized x1,y1,x2,y2 values")
    values = [float(value) for value in bbox]
    x1, y1, x2, y2 = values
    if not all(0.0 <= value <= 1.0 for value in values):
        raise ValueError("bbox coordinates must be normalized to [0,1]")
    if x2 - x1 < 0.002 or y2 - y1 < 0.002:
        raise ValueError("bbox must have positive area")
    return {
        "class_id": class_id,
        "class_name": CLASS_NAMES[class_id],
        "bbox": [round(value, 6) for value in values],
    }


def load_annotations(archive_dir: str | Path) -> dict[int, dict[str, Any]]:
    root = Path(archive_dir).expanduser().resolve()
    path = root / "annotations.jsonl"
    if not path.exists():
        return {}
    annotations: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid annotation JSON on line {line_number}") from exc
            if not isinstance(record, dict) or record.get("schema") != SCHEMA:
                raise ValueError(f"Unsupported annotation schema on line {line_number}")
            sequence = int(record.get("sequence", 0))
            if sequence < 1 or sequence in annotations:
                raise ValueError(f"Invalid or duplicate annotation sequence on line {line_number}")
            image_file = str(record.get("image_file", ""))
            rel = Path(image_file)
            if rel.is_absolute() or not rel.parts or any(part in {"..", "."} for part in rel.parts):
                raise ValueError(f"Unsafe image_file on line {line_number}")
            boxes = [validate_box(item) for item in record.get("boxes", [])]
            annotations[sequence] = {
                "schema": SCHEMA,
                "sequence": sequence,
                "image_file": image_file,
                "boxes": boxes,
            }
    return annotations


def save_annotations(archive_dir: str | Path, annotations: dict[int, dict[str, Any]]) -> Path:
    root = Path(archive_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / "annotations.jsonl"
    temporary = root / "annotations.jsonl.tmp"
    lines = []
    for sequence in sorted(annotations):
        record = annotations[sequence]
        image_file = str(record.get("image_file", ""))
        rel = Path(image_file)
        if rel.is_absolute() or not rel.parts or any(part in {"..", "."} for part in rel.parts):
            raise ValueError("Annotation image_file must be a safe relative path")
        boxes = [validate_box(item) for item in record.get("boxes", [])]
        clean = {
            "schema": SCHEMA,
            "sequence": int(sequence),
            "image_file": image_file,
            "boxes": boxes,
        }
        lines.append(json.dumps(clean, separators=(",", ":"), ensure_ascii=False))
    temporary.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    temporary.replace(path)
    return path


def export_yolo_dataset(
    archive_dir: str | Path,
    output_dir: str | Path,
    *,
    validation_ratio: float = 0.2,
    group_size: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    if not 0.05 <= float(validation_ratio) <= 0.5:
        raise ValueError("validation_ratio must be between 0.05 and 0.5")
    if int(group_size) < 1:
        raise ValueError("group_size must be positive")

    archive = Path(archive_dir).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {output}")
    records = _load_frame_manifest(archive)
    by_sequence = {int(item["sequence"]): item for item in records}
    annotations = load_annotations(archive)
    selected = [annotations[key] for key in sorted(annotations) if key in by_sequence]
    if not selected:
        raise ValueError("No annotations match recorded frames in this archive")

    groups = sorted({(int(item["sequence"]) - 1) // int(group_size) for item in selected})
    if len(groups) < 2:
        raise ValueError(
            f"Need at least two temporal groups for a leakage-resistant split; "
            f"only {len(groups)} group(s) found. Reduce --group-size or annotate a longer recording."
        )
    shuffled = list(groups)
    random.Random(int(seed)).shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * float(validation_ratio)))
    validation_count = min(len(shuffled) - 1, validation_count)
    validation_groups = set(shuffled[:validation_count])
    split_by_sequence = {
        int(item["sequence"]): (
            "val" if ((int(item["sequence"]) - 1) // int(group_size)) in validation_groups else "train"
        )
        for item in selected
    }

    for split in ("train", "val"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    class_counts = {name: 0 for name in CLASS_NAMES}
    exported = {"train": 0, "val": 0}
    for annotation in selected:
        sequence = int(annotation["sequence"])
        manifest_record = by_sequence[sequence]
        image_bytes = _read_verified_frame(archive, manifest_record)
        split = split_by_sequence[sequence]
        image_name = f"frame_{sequence:08d}.jpg"
        (output / "images" / split / image_name).write_bytes(image_bytes)
        label_path = output / "labels" / split / f"frame_{sequence:08d}.txt"
        rows = []
        for box in annotation["boxes"]:
            clean = validate_box(box)
            x1, y1, x2, y2 = clean["bbox"]
            center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            width, height = x2 - x1, y2 - y1
            rows.append(
                f"{clean['class_id']} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}"
            )
            class_counts[clean["class_name"]] += 1
        label_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        exported[split] += 1

    yaml_names = ", ".join(f"'{name}'" for name in CLASS_NAMES)
    (output / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames: [" + yaml_names + "]\n",
        encoding="utf-8",
    )
    report = {
        "schema": "matrixflow.dayz.yolo-export.v1",
        "source_archive": str(archive),
        "group_size_frames": int(group_size),
        "validation_groups": sorted(validation_groups),
        "train_groups": sorted(set(groups) - validation_groups),
        "images": exported,
        "boxes_by_class": class_counts,
        "seed": int(seed),
    }
    (output / "export_manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
