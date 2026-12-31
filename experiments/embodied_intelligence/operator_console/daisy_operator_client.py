from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import mss
from PIL import Image

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QGroupBox, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from matrixflow_operator_console import MatrixFlowOperatorConsole
from display_capture import FrameHealth, capture_display, list_displays
from dxgi_capture import DxcamCapture, discover_dxgi_outputs
from frame_recorder import FrameRecorder


class DaisyOperatorClient(MatrixFlowOperatorConsole):
    """New Daisy client shell reusing the established MatrixFlow Agent Fabric v1 worker."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("DAISY — Embodied Intelligence Operator")
        self.resize(1580, 1000)
        self.setMinimumSize(1120, 760)
        self.local_capture = None
        self.local_mss = None
        self.local_recorder = None
        self.local_recording_dir = None
        self.local_health = FrameHealth()
        self.local_frame_count = 0
        self.local_last_frame = None
        self.local_timer = QTimer(self)
        self.local_timer.timeout.connect(self.capture_local_frame)
        self._build_daisy_capture_tab()
        self.setStyleSheet(self.styleSheet() + """
            QGroupBox { border-color: #40566c; }
            QPushButton { min-height: 22px; }
            QTabBar::tab { padding: 12px 20px; font-weight: 700; }
        """)

    def _build_daisy_capture_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        intro = QLabel(
            "LOCAL CAPTURE LAB — test the DayZ monitor and GPU without connecting to a server. "
            "This preview is independent of the remote AI session."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("font-size: 13px; color: #b9c9d9; padding: 6px;")
        layout.addWidget(intro)

        controls = QGroupBox("Capture source")
        row = QHBoxLayout(controls)
        row.addWidget(QLabel("Backend"))
        self.local_backend = QComboBox()
        self.local_backend.addItem("DXGI · select GPU + monitor", "dxgi")
        self.local_backend.addItem("Windows display capture · MSS", "mss")
        row.addWidget(self.local_backend, 2)
        row.addWidget(QLabel("GPU / output"))
        self.local_output = QComboBox()
        row.addWidget(self.local_output, 4)
        self.local_discover = QPushButton("Discover")
        self.local_discover.clicked.connect(self.discover_local_sources)
        row.addWidget(self.local_discover)
        self.local_start = QPushButton("START LOCAL PREVIEW")
        self.local_start.clicked.connect(self.start_local_capture)
        row.addWidget(self.local_start)
        self.local_stop = QPushButton("STOP")
        self.local_stop.setEnabled(False)
        self.local_stop.clicked.connect(self.stop_local_capture)
        row.addWidget(self.local_stop)
        self.local_record = QCheckBox("Record frames")
        self.local_record.setToolTip("Opt-in local JPEG recording, capped at 2 GiB.")
        row.addWidget(self.local_record)
        layout.addWidget(controls)

        self.local_preview = QLabel(
            "No local capture running. Select the monitor displaying DayZ and start preview."
        )
        self.local_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.local_preview.setMinimumSize(900, 520)
        self.local_preview.setStyleSheet(
            "background:#070b10;color:#9aabba;border:1px solid #40566c;border-radius:8px;"
        )
        layout.addWidget(self.local_preview, 1)

        self.local_status = QLabel(
            "Offline capture ready. Start this preview before connecting to the MatrixFlow fabric."
        )
        self.local_status.setWordWrap(True)
        self.local_status.setStyleSheet("font-weight: 700; padding: 5px;")
        layout.addWidget(self.local_status)

        note = QLabel(
            "Important: this captures monitor output, not a minimised game's private render surface. "
            "Keep DayZ visible on the selected display for the first test. We will test unfocused and "
            "minimised behavior separately; a fresh desktop frame is not proof that DayZ is rendering."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#e4b96d; padding:5px;")
        layout.addWidget(note)
        self.tabs.insertTab(0, tab, "Daisy Capture")
        self.local_backend.currentIndexChanged.connect(self._local_backend_changed)
        self.discover_local_sources()
        self._local_backend_changed()

    def _local_backend_changed(self):
        is_dxgi = self.local_backend.currentData() == "dxgi"
        self.local_output.setEnabled(is_dxgi)
        self.local_discover.setEnabled(True)
        if not is_dxgi:
            self.local_output.clear()
            try:
                for display in list_displays():
                    self.local_output.addItem(display.label, ("mss", display.index))
            except Exception as exc:
                self.local_status.setText(f"Display discovery failed: {type(exc).__name__}: {exc}")

    def discover_local_sources(self):
        self.local_output.clear()
        if self.local_backend.currentData() == "mss":
            self._local_backend_changed()
            return
        try:
            inventory = discover_dxgi_outputs()
            devices = {item.index: item.name for item in inventory.devices}
            for output in inventory.outputs:
                name = devices.get(output.device_index, f"GPU {output.device_index}")
                label = (
                    f"GPU {output.device_index}: {name} · Output {output.output_index} · "
                    f"{output.width}×{output.height}"
                    + (" · primary" if output.primary else "")
                )
                self.local_output.addItem(
                    label, ("dxgi", output.device_index, output.output_index)
                )
            if not inventory.outputs:
                self.local_status.setText("No DXGI outputs detected. Try Windows display capture.")
        except Exception as exc:
            self.local_status.setText(
                f"DXGI unavailable: {type(exc).__name__}: {exc}. "
                "Install requirements-dxgi.txt, or use Windows display capture."
            )

    def start_local_capture(self):
        if self.local_timer.isActive():
            return
        target = self.local_output.currentData()
        if not target:
            QMessageBox.warning(
                self, "No capture output",
                "Discover the GPU/output or select a Windows display first.",
            )
            return
        try:
            self.local_health = FrameHealth()
            self.local_frame_count = 0
            self.local_last_frame = None
            self.local_recorder = None
            self.local_recording_dir = None
            if target[0] == "dxgi":
                _, device_index, output_index = target
                capture = DxcamCapture(device_index, output_index, target_fps=30)
                capture.open()
                self.local_capture = capture
                self.local_status.setText(
                    f"DXGI active · GPU {device_index} / Output {output_index} · waiting for a new frame."
                )
                interval = 33
            else:
                _, display_index = target
                self.local_mss = mss.mss()
                self.local_capture = ("mss", int(display_index))
                self.local_status.setText(
                    f"Windows display capture active · Display {display_index}."
                )
                interval = 100
            if self.local_record.isChecked():
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                self.local_recording_dir = (
                    Path.home() / "Documents" / "MatrixFlowSessions" / f"daisy_local_{stamp}"
                )
                self.local_recorder = FrameRecorder(self.local_recording_dir, max_bytes=2 * 1024**3)
            self.local_backend.setEnabled(False)
            self.local_output.setEnabled(False)
            self.local_discover.setEnabled(False)
            self.local_start.setEnabled(False)
            self.local_stop.setEnabled(True)
            self.local_timer.start(interval)
            self.capture_local_frame()
        except Exception as exc:
            self.stop_local_capture()
            QMessageBox.critical(
                self, "Capture could not start", f"{type(exc).__name__}: {exc}"
            )

    def capture_local_frame(self):
        if self.local_capture is None:
            return
        try:
            if isinstance(self.local_capture, tuple):
                image, meta = capture_display(self.local_mss, self.local_capture[1], 1600)
                source_name = f"Display {self.local_capture[1]}"
            else:
                image = self.local_capture.capture(1600, new_frame_only=True)
                if image is None:
                    self.local_status.setText(
                        "No newly presented frame from this GPU/output. Waiting; stale frames are not shown."
                    )
                    return
                source_name = (
                    f"GPU {self.local_capture.device_index} / "
                    f"Output {self.local_capture.output_index}"
                )
            health = self.local_health.inspect(image)
            self.local_frame_count += 1
            qimage = QImage(
                image.tobytes("raw", "RGB"), image.width, image.height,
                image.width * 3, QImage.Format.Format_RGB888,
            ).copy()
            pixmap = QPixmap.fromImage(qimage)
            self.local_last_frame = pixmap
            self.local_preview.setPixmap(pixmap.scaled(
                self.local_preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
            if self.local_recorder is not None:
                from io import BytesIO
                encoded = BytesIO()
                image.save(encoded, format="JPEG", quality=88, optimize=True)
                self.local_recorder.record(
                    self.local_frame_count, encoded.getvalue(),
                    "display", source_name, health=health,
                )
            recording = (
                f" · saved {self.local_recorder.bytes_written / (1024 * 1024):.1f} MiB"
                if self.local_recorder else ""
            )
            self.local_status.setText(
                f"LOCAL FRAME {self.local_frame_count} · {source_name} · "
                f"{image.width}×{image.height} · {health['state']} · "
                f"luminance {health['mean_luminance']}/255{recording}"
            )
        except Exception as exc:
            self.stop_local_capture()
            QMessageBox.critical(self, "Capture error", f"{type(exc).__name__}: {exc}")

    def stop_local_capture(self):
        self.local_timer.stop()
        capture, self.local_capture = self.local_capture, None
        if capture is not None and not isinstance(capture, tuple):
            try:
                capture.close()
            except Exception:
                pass
        if self.local_mss is not None:
            try:
                self.local_mss.close()
            except Exception:
                pass
            self.local_mss = None
        self.local_backend.setEnabled(True)
        self.local_output.setEnabled(self.local_backend.currentData() == "dxgi")
        self.local_discover.setEnabled(True)
        self.local_start.setEnabled(True)
        self.local_stop.setEnabled(False)
        archive = f" · archive: {self.local_recording_dir}" if self.local_recording_dir else ""
        self.local_status.setText("Local capture stopped." + archive)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.local_last_frame is not None and self.local_preview.isVisible():
            self.local_preview.setPixmap(self.local_last_frame.scaled(
                self.local_preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))

    def closeEvent(self, event):
        self.stop_local_capture()
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Daisy Operator Client")
    window = DaisyOperatorClient()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
