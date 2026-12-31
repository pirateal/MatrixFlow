# Daisy DayZ NPC Perception Lab

This local toolchain converts recorded DayZ observation frames into a manually labelled dataset for NPC and object detector experiments. It does not need DayZ running while labelling, does not connect to the game and does not access game memory.

## Supported workflow

1. Record a dedicated display with the MatrixFlow Capture Preview. Enable **Record frames locally**.
2. Open the resulting capture archive in `npc_annotator.py`.
3. Draw boxes around visible entities and choose a label.
4. Save the annotations (the tool also saves after each edit).
5. Export to standard YOLO detection layout.
6. Train/evaluate a selected detector separately, with documented model licence and CPU inference profile.

## Label vocabulary

| ID | Class | Annotation guidance |
|---:|---|---|
| 0 | player | Clearly identifiable player character |
| 1 | infected | Clearly identifiable infected/zombie |
| 2 | survivor_npc | Clearly identifiable non-player human character |
| 3 | animal | Animal |
| 4 | vehicle | Vehicle |
| 5 | item | Visible loot or held item that is a target for the experiment |
| 6 | structure | Building or large structure |
| 7 | other | Visible target not covered by the categories above |

Only label what is visually supported. Do not guess an NPC identity from a small, occluded or ambiguous image. Skip uncertain boxes; use the class `other` only when a positive object is visible but its specific class cannot be determined. A frame with no target can be explicitly marked as a negative example.

## Windows usage

Extract the capture package or this lab folder and run:

```bat
py -3 -m pip install -r requirements.txt
py -3 npc_annotator.py
```

Open the folder containing `manifest.jsonl` and `frames\`. Left-drag on the image to draw a box. Click an existing box to select it, then delete it if needed. The class selector determines the label for new boxes. **Mark frame as no target** saves an empty label file for a genuine negative example.

Annotation data is saved to `annotations.jsonl` next to the capture manifest. It stores normalized coordinates, stable class IDs and relative frame paths.

## Export

From Windows CMD:

```bat
py -3 export_yolo_dataset.py "C:\path\to\capture_archive" "C:\path\to\new_yolo_dataset" --validation-ratio 0.2 --group-size 30 --seed 42
```

The output contains:

```text
data.yaml
export_manifest.json
images/train/
images/val/
labels/train/
labels/val/
```

Labels use YOLO normalized `class_id x_center y_center width height` format. Empty label files represent frames annotated with no target.

The default split holds each contiguous group of 30 frames together in either train or validation. This reduces temporal leakage from near-identical adjacent video frames appearing in both splits. For a short capture, lower `--group-size` so the archive contains at least two groups.

The exporter verifies every image SHA-256 against the capture manifest, refuses a non-empty output folder, and refuses unsafe relative image paths. It does not automatically download models or start training.

## Requirements

`requirements.txt` contains only the local GUI and image dependencies. Detector training dependencies are deliberately separate; the exporter produces a standard YOLO dataset without choosing a particular training stack.

## Current limits

- Boxes are manually labelled, not auto-labelled.
- There is no guarantee that a detector trained on one DayZ mod/server will generalize to another.
- This is a detection dataset, not NPC behaviour or identity recognition.
- Use separate capture sessions and map areas for evaluation. Do not randomly mix adjacent frames across the train/validation split.
- Future improvements: track-consistent annotation, video clip grouping, COCO export, detection evaluation, active-learning sampling and model/runtime benchmarking.
