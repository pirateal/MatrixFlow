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


## Optional detector training and evaluation

The capture/annotation/export workflow does **not** install a training framework. Once you have a sufficiently large and representative labelled dataset, the optional Ultralytics scripts can train and evaluate a detector.

Review `LICENSING.md` before installing the training dependency. Ultralytics is optional and pinned to 8.3.0 to match the current experimental Agent Fabric worker runtime.

CPU-first training example:

```bat
train_dayz_detector.bat "C:\path\to\new_yolo_dataset" --weights yolov8n.pt --epochs 50 --imgsz 640 --batch 8 --device cpu
```

On a compatible NVIDIA CUDA setup, explicitly choose the first GPU:

```bat
train_dayz_detector.bat "C:\path\to\new_yolo_dataset" --weights yolov8n.pt --epochs 50 --imgsz 640 --batch 8 --device 0
```

The default is CPU; the script does not select a GPU automatically. Lower the batch size if GPU memory is insufficient. Training outputs are created under `runs/dayz_npc/dayz_npc_v1` by default. The best checkpoint is `weights\best.pt`. Training is never started automatically.

Evaluate a checkpoint against the held-out validation split:

```bat
evaluate_dayz_detector.bat "C:\path\to\best.pt" "C:\path\to\new_yolo_dataset" --device cpu
```

When the checkpoint is ready for a worker, provision it as a local file in the vision worker environment and set:

```bash
MF_FABRIC_VISION_WEIGHTS=/path/to/best.pt
MF_FABRIC_VISION_MODEL_NAME=dayz-npc-v1
```

Those variables must be set on the vision worker only. The generic worker reads the checkpoint through `fabric/vision_model.py`; no frame transport or planner changes are required. The current GitHub Actions worker deployment does not yet automatically transfer locally trained checkpoints between sessions, so do not assume that setting is already provisioned on hosted workers.

A useful model is not established by training loss alone. Collect multiple game sessions, different maps/weather/lighting, diverse player/NPC distances, partial occlusion and negative/background frames. Keep whole sessions or contiguous capture groups out of training when evaluating generalisation.


## Benchmark a trained detector on the validation images

After training and evaluating a checkpoint, compare inference speed separately from detection quality. This benchmark loads only an existing local checkpoint and held-out images; it never downloads weights or starts training.

CPU-first example:

```bat
benchmark_dayz_detector.bat "C:\path\to\best.pt" "C:\path\to\new_yolo_dataset" --device cpu --iterations 100 --warmup 10
```

On a compatible NVIDIA CUDA installation, explicitly select GPU 0:

```bat
benchmark_dayz_detector.bat "C:\path\to\best.pt" "C:\path\to\new_yolo_dataset" --device 0 --iterations 100 --warmup 10
```

The report includes mean, p50 and p95 inference latency, images/second, detections per inference, and counts by class. JSON and CSV are saved under `Documents\MatrixFlowSessions`. This measures local image-to-detection inference only; it does not include the MatrixFlow network, spatial worker or reasoning latency. Compare it with the remote pipeline metrics separately.

The RTX 3060 can be selected through a compatible PyTorch CUDA installation. The RX 570 is AMD and must not be treated as a CUDA device; it remains a separate capture-output candidate unless a supported AMD compute runtime is deliberately configured. CPU is always the default and is the comparison baseline.
