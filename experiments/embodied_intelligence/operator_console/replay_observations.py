from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QPushButton,
    QSlider, QVBoxLayout, QWidget,
)

from frame_recorder import load_manifest, read_verified_frame


class ObservationReplay(QMainWindow):
    def __init__(self, archive_dir: str | None = None):
        super().__init__()
        self.setWindowTitle("MatrixFlow — Observation Replay")
        self.resize(1100, 760)
        self.archive_dir: Path | None = None
        self.records: list[dict] = []
        self.index = 0

        root = QWidget()
        layout = QVBoxLayout(root)
        controls = QHBoxLayout()
        open_button = QPushButton("Open archive")
        open_button.clicked.connect(self.open_archive)
        controls.addWidget(open_button)
        self.previous_button = QPushButton("Previous")
        self.previous_button.clicked.connect(lambda: self.show_index(self.index - 1))
        controls.addWidget(self.previous_button)
        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self.toggle_play)
        controls.addWidget(self.play_button)
        self.next_button = QPushButton("Next")
        self.next_button.clicked.connect(lambda: self.show_index(self.index + 1))
        controls.addWidget(self.next_button)
        controls.addWidget(QLabel("Playback speed"))
        self.speed = QSlider(Qt.Orientation.Horizontal)
        self.speed.setRange(1, 20)
        self.speed.setValue(5)
        self.speed.setFixedWidth(140)
        controls.addWidget(self.speed)
        layout.addLayout(controls)

        self.preview = QLabel("Open a MatrixFlow observation archive to replay frames.")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(800, 520)
        self.preview.setStyleSheet("background:#080d12;color:#d9e3ed;border:1px solid #405060;")
        layout.addWidget(self.preview, 1)
        self.details = QLabel("No archive loaded.")
        self.details.setWordWrap(True)
        layout.addWidget(self.details)
        self.position = QSlider(Qt.Orientation.Horizontal)
        self.position.setRange(0, 0)
        self.position.valueChanged.connect(self.show_index)
        layout.addWidget(self.position)
        self.setCentralWidget(root)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.advance)
        self._update_controls()
        if archive_dir:
            self.load_archive(Path(archive_dir))

    def open_archive(self):
        folder = QFileDialog.getExistingDirectory(self, "Open MatrixFlow frame archive")
        if folder:
            try:
                self.load_archive(Path(folder))
            except Exception as exc:
                self.details.setText(f"Could not open archive: {type(exc).__name__}: {exc}")

    def load_archive(self, folder: Path):
        records = load_manifest(folder)
        if not records:
            raise ValueError("The archive contains no frames")
        self.timer.stop()
        self.archive_dir = folder.resolve()
        self.records = records
        self.index = 0
        self.position.blockSignals(True)
        self.position.setRange(0, len(records) - 1)
        self.position.setValue(0)
        self.position.blockSignals(False)
        self.play_button.setText("Play")
        self.show_index(0)

    def show_index(self, index: int):
        if not self.records or self.archive_dir is None:
            return
        index = max(0, min(len(self.records) - 1, int(index)))
        self.index = index
        self.position.blockSignals(True)
        self.position.setValue(index)
        self.position.blockSignals(False)
        record = self.records[index]
        try:
            data = read_verified_frame(self.archive_dir, record)
            image = QImage.fromData(data, "JPEG")
            if image.isNull():
                raise ValueError("Qt could not decode the JPEG")
            pixmap = QPixmap.fromImage(image)
            self.preview.setPixmap(pixmap.scaled(
                self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
            source = record.get("source") or {}
            image_meta = record.get("image") or {}
            health = record.get("health") or {}
            self.details.setText(
                f"Frame {record.get('sequence')} · {index + 1}/{len(self.records)} · "
                f"{image_meta.get('width')}x{image_meta.get('height')} · "
                f"{source.get('kind')} / {source.get('name')} · {record.get('captured_at')} · "
                f"health={health.get('state', 'not recorded')} · SHA-256 verified"
            )
        except Exception as exc:
            self.preview.setText(f"Frame unavailable: {type(exc).__name__}: {exc}")
            self.details.setText(str(exc))
        self._update_controls()

    def _update_controls(self):
        count = len(self.records)
        self.previous_button.setEnabled(count > 0 and self.index > 0)
        self.next_button.setEnabled(count > 0 and self.index < count - 1)
        self.play_button.setEnabled(count > 1)

    def toggle_play(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play_button.setText("Play")
            return
        if not self.records:
            return
        self.play_button.setText("Pause")
        self.timer.start(max(50, 1000 // self.speed.value()))

    def advance(self):
        if self.index >= len(self.records) - 1:
            self.timer.stop()
            self.play_button.setText("Play")
            return
        self.show_index(self.index + 1)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.records:
            self.show_index(self.index)

    def closeEvent(self, event):
        self.timer.stop()
        event.accept()


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay a MatrixFlow local observation archive.")
    parser.add_argument("archive", nargs="?", help="Folder containing manifest.jsonl and frames/")
    args = parser.parse_args()
    app = QApplication(sys.argv)
    window = ObservationReplay(args.archive)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
