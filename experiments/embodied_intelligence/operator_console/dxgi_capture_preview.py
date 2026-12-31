from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from frame_recorder import FrameRecorder
from display_capture import FrameHealth
from dxgi_capture import DxcamCapture, discover_dxgi_outputs


class DxgiCapturePreview(QMainWindow):
    """Local-only DXGI/adapter preview; no server, OBS or network connection."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("MatrixFlow — DXGI GPU Capture Test")
        self.resize(1180, 800)
        self.inventory = None
        self.capture: DxcamCapture | None = None
        self.health = FrameHealth()
        self.frame_count = 0
        self.recorder: FrameRecorder | None = None
        self.recording_dir: Path | None = None

        root = QWidget()
        layout = QVBoxLayout(root)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("GPU / display output"))
        self.output_box = QComboBox()
        controls.addWidget(self.output_box, 1)
        self.discover_button = QPushButton("Discover GPUs")
        self.discover_button.clicked.connect(self.discover)
        controls.addWidget(self.discover_button)
        self.start_button = QPushButton("Start local preview")
        self.start_button.clicked.connect(self.start_capture)
        controls.addWidget(self.start_button)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_capture)
        controls.addWidget(self.stop_button)
        self.record_checkbox = QCheckBox("Record locally")
        self.record_checkbox.setToolTip("Opt-in JPEG recording under Documents\\MatrixFlowSessions; default off.")
        controls.addWidget(self.record_checkbox)
        layout.addLayout(controls)

        self.preview = QLabel("Discover GPUs and outputs, then select the monitor carrying DayZ.")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(900, 560)
        self.preview.setStyleSheet("background:#080d12;color:#d9e3ed;border:1px solid #405060;")
        layout.addWidget(self.preview, 1)
        self.status = QLabel(
            "DXGI local preview only. It does not need the MatrixFlow endpoint or Agent Fabric server."
        )
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.setCentralWidget(root)

        self.timer = QTimer(self)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self.capture_frame)
        self.discover()

    def discover(self):
        selected = self.output_box.currentData()
        self.output_box.clear()
        try:
            self.inventory = discover_dxgi_outputs()
            device_names = {device.index: device.name for device in self.inventory.devices}
            for output in self.inventory.outputs:
                name = device_names.get(output.device_index, f"GPU {output.device_index}")
                label = (
                    f"GPU {output.device_index}: {name} — Output {output.output_index} "
                    f"({output.width}x{output.height})"
                    + (" [primary]" if output.primary else "")
                )
                self.output_box.addItem(label, (output.device_index, output.output_index))
            index = self.output_box.findData(selected)
            if index >= 0:
                self.output_box.setCurrentIndex(index)
            self.status.setText(
                f"Found {len(self.inventory.devices)} graphics device(s) and "
                f"{len(self.inventory.outputs)} display output(s)."
            )
            if self.output_box.count() == 0:
                self.start_button.setEnabled(False)
        except Exception as exc:
            self.inventory = None
            self.start_button.setEnabled(False)
            self.status.setText(f"DXGI discovery failed: {type(exc).__name__}: {exc}")

    def start_capture(self):
        target = self.output_box.currentData()
        if not target:
            QMessageBox.warning(self, "No output", "Discover GPUs and select an output first.")
            return
        device_index, output_index = target
        try:
            self.health = FrameHealth()
            self.frame_count = 0
            if self.capture is not None:
                self.capture.close()
            self.capture = DxcamCapture(device_index, output_index, target_fps=30)
            self.capture.open()
            self.recorder = None
            self.recording_dir = None
            if self.record_checkbox.isChecked():
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                self.recording_dir = (
                    Path.home() / "Documents" / "MatrixFlowSessions" / f"dxgi_capture_{stamp}"
                )
                self.recorder = FrameRecorder(self.recording_dir)
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            self.discover_button.setEnabled(False)
            self.timer.start()
            self.capture_frame()
        except Exception as exc:
            if self.capture is not None:
                self.capture.close()
                self.capture = None
            QMessageBox.critical(self, "DXGI capture could not start", f"{type(exc).__name__}: {exc}")

    def capture_frame(self):
        if self.capture is None:
            return
        try:
            image = self.capture.capture(1600, new_frame_only=True)
            if image is None:
                self.status.setText("No newly presented frame from this GPU/output. Waiting; stale frames are not recorded.")
                return
            self.frame_count += 1
            health = self.health.inspect(image)
            qimage = QImage(
                image.tobytes("raw", "RGB"), image.width, image.height,
                image.width * 3, QImage.Format.Format_RGB888,
            ).copy()
            pixmap = QPixmap.fromImage(qimage)
            self.preview.setPixmap(pixmap.scaled(
                self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
            if self.recorder is not None:
                from io import BytesIO
                encoded = BytesIO()
                image.save(encoded, format="JPEG", quality=88, optimize=True)
                self.recorder.record(
                    self.frame_count, encoded.getvalue(), "dxgi",
                    f"GPU {self.capture.device_index}/Output {self.capture.output_index}",
                    health=health,
                )
            self.status.setText(
                f"DXGI FRAME {self.frame_count} · {self.capture.output.label} · "
                f"{health['state']} · luminance {health['mean_luminance']}/255"
                + (
                    f" · recording {self.recorder.bytes_written / (1024 * 1024):.1f} MiB"
                    if self.recorder else ""
                )
            )
        except Exception as exc:
            self.stop_capture()
            QMessageBox.critical(self, "DXGI capture error", f"{type(exc).__name__}: {exc}")

    def stop_capture(self):
        self.timer.stop()
        if self.capture is not None:
            self.capture.close()
            self.capture = None
        self.start_button.setEnabled(self.output_box.count() > 0)
        self.stop_button.setEnabled(False)
        self.discover_button.setEnabled(True)
        archive = f" · local archive: {self.recording_dir}" if self.recording_dir else ""
        self.status.setText("DXGI capture stopped." + archive)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.capture is not None:
            self.capture_frame()

    def closeEvent(self, event):
        self.timer.stop()
        if self.capture is not None:
            self.capture.close()
            self.capture = None
        event.accept()


def main() -> int:
    parser = argparse.ArgumentParser(description="Preview a selected DXGI GPU/display output locally.")
    parser.add_argument("--list", action="store_true", help="Print the available adapters and outputs.")
    args = parser.parse_args()
    if args.list:
        inventory = discover_dxgi_outputs()
        for device in inventory.devices:
            print(f"GPU {device.index}: {device.name} VRAM={device.dedicated_vram_mb} MiB VendorId={device.vendor_id}")
        for output in inventory.outputs:
            print(output.label)
        return 0
    app = QApplication(sys.argv)
    window = DxgiCapturePreview()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
