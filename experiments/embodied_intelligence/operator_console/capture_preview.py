from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QVBoxLayout, QWidget,
)

import mss
from PIL import Image

from display_capture import FrameHealth, capture_display, list_displays
from frame_recorder import FrameRecorder


class CapturePreview(QMainWindow):
    """Local-only monitor capture tester. No relay, OBS or game control required."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("MatrixFlow — Local Capture Test")
        self.resize(1100, 760)
        self.capture = mss.mss()
        self.health = FrameHealth()
        self.frame_count = 0
        self.last_image: Image.Image | None = None
        self.recorder: FrameRecorder | None = None
        self.recording_dir: Path | None = None

        root = QWidget()
        layout = QVBoxLayout(root)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Capture display"))
        self.display = QComboBox()
        self.displays = list_displays()
        for item in self.displays:
            self.display.addItem(item.label, item.index)
        controls.addWidget(self.display, 1)
        self.start_button = QPushButton("Start preview")
        self.start_button.clicked.connect(self.start_capture)
        controls.addWidget(self.start_button)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_capture)
        controls.addWidget(self.stop_button)
        self.save_button = QPushButton("Save snapshot")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save_snapshot)
        controls.addWidget(self.save_button)
        self.record_checkbox = QCheckBox("Record frames locally")
        self.record_checkbox.setToolTip("Save JPEG frames and a SHA-256 manifest locally. This may use substantial disk space.")
        controls.addWidget(self.record_checkbox)
        layout.addLayout(controls)

        self.preview = QLabel("Choose a display and start local capture.")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(800, 520)
        self.preview.setStyleSheet("background:#080d12;color:#d9e3ed;border:1px solid #405060;")
        layout.addWidget(self.preview, 1)
        self.status = QLabel("No capture running. This tool does not connect to MatrixFlow or the internet.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.setCentralWidget(root)

        self.timer = QTimer(self)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self.capture_frame)
        if not self.displays:
            self.start_button.setEnabled(False)
            self.status.setText("No physical displays detected by MSS. Check Windows display settings and GPU connections.")

    def start_capture(self):
        if self.display.currentData() is None:
            QMessageBox.warning(self, "No display", "No physical display is available.")
            return
        self.health = FrameHealth()
        self.frame_count = 0
        self.recorder = None
        self.recording_dir = None
        if self.record_checkbox.isChecked():
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self.recording_dir = Path.home() / "Documents" / "MatrixFlowSessions" / f"capture_{stamp}"
            try:
                self.recorder = FrameRecorder(self.recording_dir)
            except Exception as exc:
                self.recording_dir = None
                self.recorder = None
                QMessageBox.critical(self, "Recording could not start", f"{type(exc).__name__}: {exc}")
                return
        self.timer.start()
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.save_button.setEnabled(True)
        self.capture_frame()

    def stop_capture(self):
        self.timer.stop()
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        archive = f" Local archive: {self.recording_dir}" if self.recording_dir else ""
        self.status.setText("Capture stopped. The game and display were not modified." + archive)

    def capture_frame(self):
        try:
            index = int(self.display.currentData())
            image, meta = capture_display(self.capture, index, 1600)
            health = self.health.inspect(image)
            self.last_image = image
            if self.recorder is not None:
                from io import BytesIO
                encoded = BytesIO()
                image.save(encoded, format="JPEG", quality=88, optimize=True)
                self.recorder.record(
                    self.frame_count + 1, encoded.getvalue(), "display",
                    f"Display {index}", health=health,
                )
            self.frame_count += 1
            rgb = image.convert("RGB")
            qimage = QImage(rgb.tobytes("raw", "RGB"), rgb.width, rgb.height, rgb.width * 3, QImage.Format.Format_RGB888).copy()
            pixmap = QPixmap.fromImage(qimage)
            self.preview.setPixmap(pixmap.scaled(
                self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
            self.status.setText(
                f"LOCAL CAPTURE OK · {meta['display_size'][0]}x{meta['display_size'][1]} · "
                f"frame {self.frame_count} · {health['state']} · "
                f"mean luminance {health['mean_luminance']}/255 · "
                f"frame difference {health['mean_frame_difference']} · "
                f"{datetime.now().astimezone().strftime('%H:%M:%S')}"
                + (f" · recording {self.recorder.bytes_written / (1024 * 1024):.1f} MiB to {self.recording_dir}" if self.recorder else "")
            )
        except Exception as exc:
            self.timer.stop()
            self.start_button.setEnabled(True)
            self.stop_button.setEnabled(False)
            self.status.setText(f"CAPTURE ERROR: {type(exc).__name__}: {exc}")

    def save_snapshot(self):
        if self.last_image is None:
            return
        folder = Path.home() / "Documents" / "MatrixFlowSessions" / "capture_tests"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"display_{self.display.currentData()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        self.last_image.save(path, format="PNG")
        self.status.setText(f"Snapshot saved locally: {path}")

    def closeEvent(self, event):
        self.timer.stop()
        self.capture.close()
        event.accept()


def main() -> int:
    parser = argparse.ArgumentParser(description="Local MatrixFlow display-capture diagnostic.")
    parser.add_argument("--list", action="store_true", help="List physical displays and exit.")
    args = parser.parse_args()
    if args.list:
        for item in list_displays():
            print(item.label)
        return 0
    app = QApplication(sys.argv)
    window = CapturePreview()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
