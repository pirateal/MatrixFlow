import sys
from pathlib import Path
from PyQt6.QtCore import QProcess, QTimer
from PyQt6.QtGui import QTextCursor
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QGridLayout, QGroupBox,
    QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton,
    QPlainTextEdit, QVBoxLayout, QWidget
)
import pygetwindow as gw

HERE = Path(__file__).resolve().parent
OBSERVER = HERE / "windows_observer_path.py"

class DayZNpcConsole(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MatrixFlow DayZ NPC Console")
        self.resize(850, 690)
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(HERE))
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.process_finished)
        self.pressed_keys = set()
        self.key_timers = {}

        root = QWidget()
        layout = QVBoxLayout(root)
        title = QLabel("MatrixFlow · DayZ Embodied Intelligence")
        title.setStyleSheet("font-size: 20px; font-weight: 700;")
        layout.addWidget(title)
        layout.addWidget(QLabel(
            "Paste the one-time WebSocket URL from the GitHub Actions run. "
            "Remote workers analyse screenshots; game input stays local."
        ))

        connection = QGroupBox("1. Runner connection")
        c = QGridLayout(connection)
        c.addWidget(QLabel("WebSocket address:"), 0, 0)
        self.url = QLineEdit()
        self.url.setPlaceholderText("wss://....trycloudflare.com/<temporary-session-path>")
        c.addWidget(self.url, 0, 1, 1, 3)
        c.addWidget(QLabel("Game window:"), 1, 0)
        self.window_box = QComboBox()
        c.addWidget(self.window_box, 1, 1, 1, 2)
        self.refresh_button = QPushButton("Refresh windows")
        self.refresh_button.clicked.connect(self.refresh_windows)
        c.addWidget(self.refresh_button, 1, 3)
        self.connect_button = QPushButton("Connect + observe")
        self.connect_button.clicked.connect(self.start_observer)
        c.addWidget(self.connect_button, 2, 1)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_observer)
        c.addWidget(self.stop_button, 2, 2)
        self.status = QLabel("Status: not connected")
        self.status.setStyleSheet("font-weight: 600;")
        c.addWidget(self.status, 2, 3)
        layout.addWidget(connection)

        controls = QGroupBox("2. Local character movement test")
        controls_layout = QVBoxLayout(controls)
        self.control_enable = QCheckBox(
            "Enable manual local keyboard controls (disabled by default)"
        )
        self.control_enable.toggled.connect(self.set_controls_enabled)
        controls_layout.addWidget(self.control_enable)
        controls_layout.addWidget(QLabel(
            "Buttons send ordinary short WASD key presses to the selected game "
            "window. They are not remote AI commands."
        ))
        pad = QGridLayout()
        self.w_button = QPushButton("W · Forward")
        self.a_button = QPushButton("A · Left")
        self.s_button = QPushButton("S · Back")
        self.d_button = QPushButton("D · Right")
        self.release_button = QPushButton("Emergency release")
        pad.addWidget(self.w_button, 0, 1)
        pad.addWidget(self.a_button, 1, 0)
        pad.addWidget(self.s_button, 1, 1)
        pad.addWidget(self.d_button, 1, 2)
        pad.addWidget(self.release_button, 2, 0, 1, 3)
        controls_layout.addLayout(pad)
        self.control_buttons = [
            (self.w_button, "w"), (self.a_button, "a"),
            (self.s_button, "s"), (self.d_button, "d")
        ]
        for button, key in self.control_buttons:
            button.setEnabled(False)
            button.clicked.connect(lambda checked=False, k=key: self.tap_key(k))
        self.release_button.setEnabled(False)
        self.release_button.clicked.connect(self.release_all)
        layout.addWidget(controls)

        output_group = QGroupBox("3. Live AI perception and connection log")
        output_layout = QVBoxLayout(output_group)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(3000)
        output_layout.addWidget(self.log)
        layout.addWidget(output_group, 1)

        footer = QLabel(
            "The WebSocket address contains a temporary access key. Keep it private "
            "and do not post it in issues or screenshots. It expires when the runner "
            "stops. Start in a safe/offline test area. No memory reading, game "
            "modification, anti-cheat bypass or remote shell is used."
        )
        footer.setWordWrap(True)
        footer.setStyleSheet("color: #9a6b24;")
        layout.addWidget(footer)
        self.setCentralWidget(root)
        self.refresh_windows()
        self.set_controls_enabled(False)

    def refresh_windows(self):
        current = self.window_box.currentText()
        self.window_box.clear()
        try:
            windows = [
                w for w in gw.getAllWindows()
                if w.title.strip() and w.width > 100 and w.height > 100
                and not getattr(w, "isMinimized", False)
            ]
            for w in windows:
                self.window_box.addItem(
                    f"{w.title} ({w.width}x{w.height})", w.title
                )
            idx = self.window_box.findText(current)
            if idx >= 0:
                self.window_box.setCurrentIndex(idx)
            if not windows:
                self.log.appendPlainText("No visible game windows found. Open DayZ and refresh.")
        except Exception as exc:
            self.log.appendPlainText(f"Window enumeration failed: {exc}")

    def start_observer(self):
        endpoint = self.url.text().strip()
        title = self.window_box.currentData()
        if endpoint.startswith("https://"):
            endpoint = "wss://" + endpoint[len("https://"):]
        if not endpoint.startswith("wss://") or "/" not in endpoint[len("wss://"):].strip("/"):
            QMessageBox.warning(
                self, "Connection details needed",
                "Paste the complete WebSocket address from endpoint.txt, including its session path, and select the game window."
            )
            return
        if not OBSERVER.exists():
            QMessageBox.critical(
                self, "Observer missing",
                f"Could not find {OBSERVER}. Keep this app beside windows_observer_path.py."
            )
            return
        if self.process.state() != QProcess.ProcessState.NotRunning:
            return
        self.log.appendPlainText(f"Starting observer for: {title}")
        self.process.start(
            sys.executable,
            [str(OBSERVER), "--url", endpoint,
             "--window-title", title, "--interval", "2.0"]
        )
        if not self.process.waitForStarted(5000):
            self.status.setText("Status: failed to start")
            self.log.appendPlainText("Could not start observer process.")
            return
        self.status.setText("Status: connecting…")
        self.connect_button.setEnabled(False)
        self.stop_button.setEnabled(True)

    def read_output(self):
        raw = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if raw:
            self.log.moveCursor(QTextCursor.MoveOperation.End)
            self.log.insertPlainText(raw)
            self.log.moveCursor(QTextCursor.MoveOperation.End)
            for line in raw.splitlines():
                if not line.startswith("MF_STATUS="):
                    continue
                event = line[len("MF_STATUS="):].strip()
                if event.startswith("CONNECTING"):
                    self.status.setText("Status: connecting to relay…")
                elif event.startswith("HANDSHAKE"):
                    self.status.setText("Status: performing handshake…")
                elif event.startswith("RELAY_CONNECTED"):
                    self.status.setText("Status: relay connected; checking modules…")
                elif event.startswith("WAITING_FOR_MODULES"):
                    self.status.setText("Status: relay connected; waiting for workers…")
                elif event.startswith("MODULES_READY"):
                    self.status.setText("Status: all remote modules ready")
                elif event.startswith("FRAME_SENDING"):
                    self.status.setText("Status: sending screenshot…")
                elif event.startswith("FRAME_DELIVERED"):
                    self.status.setText("Status: vision worker received frame")
                elif event.startswith("FRAME_RESULT"):
                    self.status.setText("Status: live perception responding")
                elif event.startswith("RETRYING"):
                    self.status.setText("Status: reconnecting — see diagnostic log")

    def stop_observer(self):
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.terminate()
            if not self.process.waitForFinished(2000):
                self.process.kill()
        self.status.setText("Status: stopped")
        self.connect_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.release_all()

    def process_finished(self, *_):
        self.status.setText("Status: disconnected")
        self.connect_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.release_all()

    def set_controls_enabled(self, enabled):
        for button, _ in getattr(self, "control_buttons", []):
            button.setEnabled(bool(enabled))
        if hasattr(self, "release_button"):
            self.release_button.setEnabled(bool(enabled))
        if not enabled:
            self.release_all()

    def tap_key(self, key):
        if not self.control_enable.isChecked():
            return
        title = self.window_box.currentData()
        if not title:
            return
        try:
            matches = [w for w in gw.getAllWindows() if w.title == title]
            if not matches:
                self.log.appendPlainText("Selected game window is no longer available.")
                return
            matches[0].activate()
            import pydirectinput
            pydirectinput.PAUSE = 0
            pydirectinput.keyDown(key)
            self.pressed_keys.add(key)
            old_timer = self.key_timers.get(key)
            if old_timer:
                old_timer.stop()
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(lambda k=key: self.release_key(k))
            timer.start(220)
            self.key_timers[key] = timer
        except Exception as exc:
            self.log.appendPlainText(f"Input error: {exc}")

    def release_key(self, key):
        try:
            import pydirectinput
            pydirectinput.keyUp(key)
        except Exception:
            pass
        self.pressed_keys.discard(key)

    def release_all(self):
        for key in list(self.pressed_keys):
            self.release_key(key)
        for timer in self.key_timers.values():
            timer.stop()
        self.key_timers.clear()

    def closeEvent(self, event):
        self.release_all()
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.terminate()
            if not self.process.waitForFinished(1500):
                self.process.kill()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DayZNpcConsole()
    window.show()
    sys.exit(app.exec())
