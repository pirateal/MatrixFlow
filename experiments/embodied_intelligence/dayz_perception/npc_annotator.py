from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from annotation_store import (
    CLASS_NAMES, SCHEMA, _load_frame_manifest, _read_verified_frame,
    export_yolo_dataset, load_annotations, save_annotations,
)


class AnnotationCanvas(QWidget):
    boxes_changed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(800, 560)
        self.setMouseTracking(True)
        self.pixmap: QPixmap | None = None
        self.boxes: list[dict] = []
        self.selected = -1
        self.current_class_id = 0
        self.drag_start: tuple[float, float] | None = None
        self.drag_current: tuple[float, float] | None = None

    def set_frame(self, pixmap: QPixmap, boxes: list[dict]) -> None:
        self.pixmap = pixmap
        self.boxes = [dict(box) for box in boxes]
        self.selected = -1
        self.drag_start = None
        self.drag_current = None
        self.update()

    def image_rect(self) -> QRectF:
        if self.pixmap is None or self.pixmap.isNull():
            return QRectF()
        scale = min(
            self.width() / max(1, self.pixmap.width()),
            self.height() / max(1, self.pixmap.height()),
        )
        width = self.pixmap.width() * scale
        height = self.pixmap.height() * scale
        return QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height)

    def _to_normalized(self, point: QPointF) -> tuple[float, float] | None:
        rect = self.image_rect()
        if not rect.contains(point) or rect.width() <= 0 or rect.height() <= 0:
            return None
        x = (point.x() - rect.left()) / rect.width()
        y = (point.y() - rect.top()) / rect.height()
        return max(0.0, min(1.0, x)), max(0.0, min(1.0, y))

    def _box_rect(self, box: dict) -> QRectF:
        rect = self.image_rect()
        x1, y1, x2, y2 = box["bbox"]
        return QRectF(
            rect.left() + x1 * rect.width(),
            rect.top() + y1 * rect.height(),
            (x2 - x1) * rect.width(),
            (y2 - y1) * rect.height(),
        )

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0b1118"))
        rect = self.image_rect()
        if self.pixmap is None or self.pixmap.isNull():
            painter.setPen(QColor("#bac7d4"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Open a recorded capture archive")
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawPixmap(rect.toRect(), self.pixmap)
        for index, box in enumerate(self.boxes):
            pen = QPen(QColor("#42d392") if index == self.selected else QColor("#f2c15c"), 3)
            painter.setPen(pen)
            box_rect = self._box_rect(box)
            painter.drawRect(box_rect)
            name = CLASS_NAMES[int(box["class_id"])]
            label_rect = QRectF(box_rect.left(), max(rect.top(), box_rect.top() - 23), 190, 22)
            painter.fillRect(label_rect, QColor("#101820"))
            painter.setPen(QColor("#ffffff"))
            painter.drawText(label_rect, Qt.AlignmentFlag.AlignVCenter, name)
        if self.drag_start and self.drag_current:
            x1, y1 = self.drag_start
            x2, y2 = self.drag_current
            preview = {
                "bbox": [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
            }
            painter.setPen(QPen(QColor("#66b7ff"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(self._box_rect(preview))

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.pixmap is None:
            return
        point = self._to_normalized(event.position())
        if point is None:
            return
        x, y = point
        for index in reversed(range(len(self.boxes))):
            x1, y1, x2, y2 = self.boxes[index]["bbox"]
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.selected = index
                self.update()
                return
        self.selected = -1
        self.drag_start = point
        self.drag_current = point
        self.update()

    def mouseMoveEvent(self, event):
        if self.drag_start is None:
            return
        point = self._to_normalized(event.position())
        if point is not None:
            self.drag_current = point
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.drag_start is None:
            return
        point = self._to_normalized(event.position())
        if point is not None:
            x1, y1 = self.drag_start
            x2, y2 = point
            box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
            if box[2] - box[0] >= 0.002 and box[3] - box[1] >= 0.002:
                self.boxes.append({
                    "class_id": int(self.current_class_id),
                    "class_name": CLASS_NAMES[int(self.current_class_id)],
                    "bbox": box,
                })
                self.selected = len(self.boxes) - 1
                self.boxes_changed.emit()
        self.drag_start = None
        self.drag_current = None
        self.update()

    def delete_selected(self):
        if 0 <= self.selected < len(self.boxes):
            del self.boxes[self.selected]
            self.selected = -1
            self.boxes_changed.emit()
            self.update()

    def clear_boxes(self):
        self.boxes = []
        self.selected = -1
        self.boxes_changed.emit()
        self.update()


class DayZNpcAnnotator(QMainWindow):
    def __init__(self, archive_dir: str | None = None):
        super().__init__()
        self.setWindowTitle("MatrixFlow — DayZ NPC Perception Lab")
        self.resize(1280, 900)
        self.archive_dir: Path | None = None
        self.records: list[dict] = []
        self.annotations: dict[int, dict] = {}
        self.index = 0

        root = QWidget()
        layout = QVBoxLayout(root)
        controls = QHBoxLayout()
        open_button = QPushButton("Open capture archive")
        open_button.clicked.connect(self.open_archive)
        controls.addWidget(open_button)
        self.previous_button = QPushButton("Previous frame")
        self.previous_button.clicked.connect(lambda: self.show_frame(self.index - 1))
        controls.addWidget(self.previous_button)
        self.next_button = QPushButton("Next frame")
        self.next_button.clicked.connect(lambda: self.show_frame(self.index + 1))
        controls.addWidget(self.next_button)
        controls.addWidget(QLabel("NPC / object class"))
        self.class_box = QComboBox()
        self.class_box.addItems(list(CLASS_NAMES))
        self.class_box.currentIndexChanged.connect(self.set_class)
        controls.addWidget(self.class_box)
        self.delete_button = QPushButton("Delete selected box")
        self.delete_button.clicked.connect(self.canvas_delete_selected)
        controls.addWidget(self.delete_button)
        self.negative_button = QPushButton("Mark frame as no target")
        self.negative_button.clicked.connect(self.canvas_clear_boxes)
        controls.addWidget(self.negative_button)
        layout.addLayout(controls)

        self.canvas = AnnotationCanvas()
        self.canvas.boxes_changed.connect(self.save_current)
        layout.addWidget(self.canvas, 1)
        actions = QHBoxLayout()
        self.save_button = QPushButton("Save annotations")
        self.save_button.clicked.connect(self.save_current)
        actions.addWidget(self.save_button)
        export_button = QPushButton("Export YOLO dataset")
        export_button.clicked.connect(self.export_dataset)
        actions.addWidget(export_button)
        self.status = QLabel("Open a recorded DayZ capture archive. Boxes are saved locally to annotations.jsonl.")
        self.status.setWordWrap(True)
        layout.addLayout(actions)
        layout.addWidget(self.status)
        self.setCentralWidget(root)
        self._update_controls()
        if archive_dir:
            self.load_archive(Path(archive_dir))

    def set_class(self, index: int):
        self.canvas.current_class_id = max(0, min(len(CLASS_NAMES) - 1, int(index)))

    def open_archive(self):
        folder = QFileDialog.getExistingDirectory(self, "Open MatrixFlow frame archive")
        if folder:
            try:
                self.load_archive(Path(folder))
            except Exception as exc:
                QMessageBox.critical(self, "Archive error", f"{type(exc).__name__}: {exc}")

    def load_archive(self, folder: Path):
        records = _load_frame_manifest(folder.resolve())
        if not records:
            raise ValueError("Capture archive contains no frames")
        self.archive_dir = folder.resolve()
        self.records = records
        self.annotations = load_annotations(self.archive_dir)
        self.index = 0
        self.show_frame(0)

    def show_frame(self, index: int):
        if self.archive_dir is None or not self.records:
            return
        self.save_current()
        self.index = max(0, min(len(self.records) - 1, int(index)))
        record = self.records[self.index]
        sequence = int(record["sequence"])
        data = _read_verified_frame(self.archive_dir, record)
        image = QImage.fromData(data, "JPEG")
        if image.isNull():
            raise ValueError("Qt could not decode this archived JPEG")
        annotation = self.annotations.get(sequence) or {
            "schema": SCHEMA,
            "sequence": sequence,
            "image_file": (record.get("image") or {}).get("file", ""),
            "boxes": [],
        }
        self.canvas.set_frame(QPixmap.fromImage(image), annotation.get("boxes", []))
        self.status.setText(
            f"Frame {sequence} · {self.index + 1}/{len(self.records)} · "
            f"{image.width()}x{image.height()} · {len(self.canvas.boxes)} boxes · "
            f"annotations: {len(self.annotations)} frames · checksum verified"
        )
        self._update_controls()

    def save_current(self):
        if self.archive_dir is None or not self.records or self.canvas.pixmap is None:
            return
        record = self.records[self.index]
        sequence = int(record["sequence"])
        image_file = (record.get("image") or {}).get("file", "")
        self.annotations[sequence] = {
            "schema": SCHEMA,
            "sequence": sequence,
            "image_file": image_file,
            "boxes": [dict(box) for box in self.canvas.boxes],
        }
        try:
            save_annotations(self.archive_dir, self.annotations)
        except Exception as exc:
            self.status.setText(f"Could not save annotations: {type(exc).__name__}: {exc}")
            return
        self.status.setText(
            f"Frame {sequence} saved · {len(self.canvas.boxes)} boxes · "
            f"{len(self.annotations)} annotated frames · local only"
        )
        self._update_controls()

    def canvas_delete_selected(self):
        self.canvas.delete_selected()

    def canvas_clear_boxes(self):
        self.canvas.clear_boxes()

    def export_dataset(self):
        if self.archive_dir is None:
            QMessageBox.information(self, "No archive", "Open a capture archive first.")
            return
        output = QFileDialog.getExistingDirectory(self, "Choose an empty output folder")
        if not output:
            return
        try:
            report = export_yolo_dataset(self.archive_dir, output)
            QMessageBox.information(
                self, "Dataset exported",
                f"Train images: {report['images']['train']}\n"
                f"Validation images: {report['images']['val']}\n"
                f"Dataset: {output}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", f"{type(exc).__name__}: {exc}")

    def _update_controls(self):
        count = len(self.records)
        self.previous_button.setEnabled(count > 0 and self.index > 0)
        self.next_button.setEnabled(count > 0 and self.index < count - 1)
        self.delete_button.setEnabled(bool(self.canvas.boxes))
        self.negative_button.setEnabled(bool(self.records))

    def closeEvent(self, event):
        self.save_current()
        event.accept()


def main() -> int:
    parser = argparse.ArgumentParser(description="Annotate DayZ screenshots for NPC/object detection.")
    parser.add_argument("archive", nargs="?", help="Capture archive containing manifest.jsonl and frames/")
    args = parser.parse_args()
    app = QApplication(sys.argv)
    window = DayZNpcAnnotator(args.archive)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
