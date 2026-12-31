import json
import sys
from pathlib import Path

from PyQt6.QtCore import QProcess, QProcessEnvironment
from PyQt6.QtGui import QTextCursor
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPushButton, QPlainTextEdit, QSlider, QSpinBox,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget
)
import pygetwindow as gw

HERE = Path(__file__).resolve().parent
OBSERVER = HERE / "windows_observer_v2.py"


class DayZNpcConsoleV2(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MatrixFlow · DayZ NPC Observer v2")
        self.resize(1080, 790)
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(HERE))
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.process_finished)
        self.frames = 0
        self.last_objects = []

        root = QWidget()
        layout = QVBoxLayout(root)
        heading = QLabel("MATRIXFLOW  /  DAYZ NPC OBSERVER")
        heading.setStyleSheet("font-size: 21px; font-weight: 800;")
        layout.addWidget(heading)
        subtitle = QLabel("Read-only visual perception · Windows capture → authenticated relay → vision worker → spatial worker")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        connection = QGroupBox("Runner session")
        grid = QGridLayout(connection)
        grid.addWidget(QLabel("Session WebSocket endpoint"), 0, 0)
        self.url = QLineEdit()
        self.url.setEchoMode(QLineEdit.EchoMode.Password)
        self.url.setPlaceholderText("Paste the session wss:// address from endpoint.txt")
        grid.addWidget(self.url, 0, 1, 1, 3)
        self.show_url = QCheckBox("Show")
        self.show_url.toggled.connect(lambda on: self.url.setEchoMode(
            QLineEdit.EchoMode.Normal if on else QLineEdit.EchoMode.Password
        ))
        grid.addWidget(self.show_url, 0, 4)
        grid.addWidget(QLabel("Private agent key"), 1, 0)
        self.agent_token = QLineEdit()
        self.agent_token.setEchoMode(QLineEdit.EchoMode.Password)
        self.agent_token.setPlaceholderText("MF_EI_AGENT_TOKEN · never share this key")
        grid.addWidget(self.agent_token, 1, 1, 1, 4)
        grid.addWidget(QLabel("DayZ / game window"), 2, 0)
        self.window_box = QComboBox()
        grid.addWidget(self.window_box, 2, 1, 1, 3)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh_windows)
        grid.addWidget(refresh, 2, 4)
        grid.addWidget(QLabel("Frame interval"), 3, 0)
        self.interval = QDoubleSpinBox()
        self.interval.setRange(0.5, 15.0)
        self.interval.setSingleStep(0.5)
        self.interval.setValue(2.0)
        self.interval.setSuffix(" s")
        grid.addWidget(self.interval, 3, 1)
        grid.addWidget(QLabel("JPEG quality"), 3, 2)
        self.quality = QSpinBox()
        self.quality.setRange(40, 90)
        self.quality.setValue(72)
        grid.addWidget(self.quality, 3, 3)
        grid.addWidget(QLabel("Max width"), 4, 0)
        self.width = QComboBox()
        self.width.addItems(["960", "1280", "1600", "1920"])
        self.width.setCurrentText("1280")
        grid.addWidget(self.width, 4, 1)
        self.start_button = QPushButton("START OBSERVATION")
        self.start_button.clicked.connect(self.start_observer)
        grid.addWidget(self.start_button, 4, 2)
        self.stop_button = QPushButton("STOP")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_observer)
        grid.addWidget(self.stop_button, 4, 3)
        self.status = QLabel("OFFLINE")
        self.status.setStyleSheet("font-weight: 800; color: #9a6b24;")
        grid.addWidget(self.status, 4, 4)
        layout.addWidget(connection)

        telemetry = QGroupBox("Live runner telemetry")
        tg = QGridLayout(telemetry)
        self.relay_value = self.metric("Relay", "Offline")
        self.vision_value = self.metric("Vision", "Unknown")
        self.spatial_value = self.metric("Spatial", "Unknown")
        self.frames_value = self.metric("Frames", "0")
        self.latency_value = self.metric("Last result", "—")
        self.objects_value = self.metric("Visible objects", "—")
        for col, widget in enumerate((self.relay_value, self.vision_value, self.spatial_value,
                                      self.frames_value, self.latency_value, self.objects_value)):
            tg.addWidget(widget, 0, col)
        layout.addWidget(telemetry)

        entities = QGroupBox("Latest detected entities")
        eg = QVBoxLayout(entities)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Track ID", "Class", "Confidence", "Region", "Screen centre", "Motion"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        eg.addWidget(self.table)
        layout.addWidget(entities, 1)

        logs = QGroupBox("Diagnostics")
        lg = QVBoxLayout(logs)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2500)
        lg.addWidget(self.log)
        layout.addWidget(logs, 1)

        footer = QLabel("Observation only: this client captures the visible game window. It does not send keyboard/mouse input, inspect game memory, modify game files, or bypass anti-cheat. Treat the private agent key as a secret; the endpoint URL alone cannot authenticate.")
        footer.setWordWrap(True)
        footer.setStyleSheet("color: #8a6a35;")
        layout.addWidget(footer)
        self.setCentralWidget(root)
        self.refresh_windows()

    def metric(self, name, value):
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(8, 5, 8, 5)
        label = QLabel(name.upper())
        label.setStyleSheet("font-size: 10px; color: #888; font-weight: 700;")
        value_label = QLabel(value)
        value_label.setStyleSheet("font-size: 16px; font-weight: 700;")
        v.addWidget(label)
        v.addWidget(value_label)
        box.value_label = value_label
        return box

    def set_metric(self, widget, value):
        widget.value_label.setText(str(value))

    def refresh_windows(self):
        previous = self.window_box.currentData()
        self.window_box.clear()
        try:
            wins = [w for w in gw.getAllWindows()
                    if w.title.strip() and w.width > 100 and w.height > 100
                    and not getattr(w, "isMinimized", False)]
            for w in wins:
                self.window_box.addItem(f"{w.title} ({w.width}×{w.height})", w.title)
            index = self.window_box.findData(previous)
            if index >= 0:
                self.window_box.setCurrentIndex(index)
            if not wins:
                self.log.appendPlainText("No visible windows found. Open DayZ, then refresh.")
        except Exception as exc:
            self.log.appendPlainText(f"Window enumeration failed: {exc}")

    def start_observer(self):
        endpoint = self.url.text().strip()
        title = self.window_box.currentData()
        if endpoint.startswith("https://"):
            endpoint = "wss://" + endpoint[len("https://"):]
        token = self.agent_token.text().strip()
        if not endpoint.startswith("wss://") or not title or len(token) < 32:
            QMessageBox.warning(self, "Missing connection details",
                                "Enter the complete wss:// endpoint, the private agent key (at least 32 characters), and select the DayZ window.")
            return
        if self.process.state() != QProcess.ProcessState.NotRunning:
            return
        if not OBSERVER.exists():
            QMessageBox.critical(self, "Client files missing",
                                 f"Cannot find {OBSERVER.name}. Extract the complete client package.")
            return
        self.frames = 0
        self.set_metric(self.frames_value, "0")
        self.set_metric(self.relay_value, "Starting")
        self.set_metric(self.vision_value, "Unknown")
        self.set_metric(self.spatial_value, "Unknown")
        self.status.setText("STARTING")
        self.log.appendPlainText(f"Starting read-only observation for: {title}")
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("MF_EI_AGENT_TOKEN", token)
        self.process.setProcessEnvironment(environment)
        self.process.start(sys.executable, [
            str(OBSERVER), "--url", endpoint, "--window-title", title,
            "--interval", str(self.interval.value()), "--quality", str(self.quality.value()),
            "--max-width", self.width.currentText(),
        ])
        if not self.process.waitForStarted(5000):
            self.status.setText("FAILED TO START")
            self.log.appendPlainText("Could not start the observer process.")
            return
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)

    def read_output(self):
        raw = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        for line in raw.splitlines():
            if line.startswith("MF_EVENT="):
                try:
                    self.handle_event(json.loads(line[len("MF_EVENT="):]))
                except Exception as exc:
                    self.log.appendPlainText(f"Telemetry parse error: {exc}")
            else:
                self.log.appendPlainText(line)
        self.log.moveCursor(QTextCursor.MoveOperation.End)

    def handle_event(self, event):
        kind = event.get("event")
        if kind == "connection":
            state = event.get("state", "unknown")
            self.set_metric(self.relay_value, state)
            labels = {"connecting": "CONNECTING", "handshake": "HANDSHAKE",
                      "connected": "RELAY CONNECTED", "retrying": "RECONNECTING"}
            self.status.setText(labels.get(state, state.upper()))
            if state == "retrying":
                self.log.appendPlainText(f"Reconnect attempt {event.get('attempt')}: {event.get('error')}")
        elif kind == "modules":
            modules = event.get("modules", {})
            for role, widget in (("vision", self.vision_value), ("spatial", self.spatial_value)):
                state = modules.get(role, {})
                value = "READY" if state.get("ready") else ("CONNECTED" if state.get("connected") else "OFFLINE")
                self.set_metric(widget, value)
            ready = all(modules.get(r, {}).get("ready") for r in ("vision", "spatial"))
            self.status.setText("ALL MODULES READY" if ready else "WAITING FOR WORKERS")
        elif kind == "frame":
            if event.get("state") == "sending":
                self.status.setText(f"FRAME {event.get('frame_id')} · PROCESSING")
        elif kind == "result":
            self.frames += 1
            self.set_metric(self.frames_value, self.frames)
            self.set_metric(self.latency_value, f"{event.get('latency_ms', '—')} ms")
            self.set_metric(self.objects_value, event.get("object_count", 0))
            self.status.setText("LIVE PERCEPTION ACTIVE")
            self.update_entities(event.get("objects", []))
            self.log.appendPlainText(f"Frame {event.get('frame_id')}: {event.get('object_count')} objects · {event.get('latency_ms')} ms · {event.get('summary', '')}")
        elif kind == "client":
            self.log.appendPlainText(f"Client v{event.get('version')} observing {event.get('window')}")

    def update_entities(self, objects):
        self.table.setRowCount(0)
        for obj in objects[:200]:
            row = self.table.rowCount()
            self.table.insertRow(row)
            center = obj.get("screen_center", [])
            values = [
                str(obj.get("track_id", obj.get("object_id", "—"))),
                str(obj.get("class", "unknown")),
                f"{float(obj.get('confidence', 0)):.3f}",
                str(obj.get("relative_region", "—")),
                ", ".join(str(v) for v in center),
                f"{obj.get('motion', '—')} · age {obj.get('track_age_frames', 1)}",
            ]
            for col, value in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(value))

    def stop_observer(self):
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.terminate()
            if not self.process.waitForFinished(2000):
                self.process.kill()
        self.status.setText("STOPPED")
        self.set_metric(self.relay_value, "Offline")
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def process_finished(self, *_):
        self.status.setText("DISCONNECTED")
        self.set_metric(self.relay_value, "Offline")
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def closeEvent(self, event):
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.terminate()
            if not self.process.waitForFinished(1500):
                self.process.kill()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DayZNpcConsoleV2()
    window.show()
    sys.exit(app.exec())
