import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

try:
    from websockets.sync.client import connect
    from websockets.sync.server import serve
    from workstation_ws import make_handler
    from pool_manager import HardwarePool
except ImportError:
    connect = None


@unittest.skipIf(connect is None, "websockets dependency is not installed")
class WorkstationWebSocketTests(unittest.TestCase):
    def test_authenticated_snapshot_and_read_only_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manager = HardwarePool(root / "pool.sqlite3")
            workspace = root / "workspace"
            workspace.mkdir()
            (workspace / "example.txt").write_text("test", encoding="utf-8")
            token = "test-token-" + ("x" * 40)
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            with serve(make_handler(manager, workspace, token), "127.0.0.1", port,
                       ping_interval=None) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                with connect(f"ws://127.0.0.1:{port}/ws") as ws:
                    ws.send(json.dumps({"type": "authenticate", "token": "wrong"}))
                    self.assertEqual(json.loads(ws.recv())["error"], "authentication_failed")
                with connect(f"ws://127.0.0.1:{port}/ws") as ws:
                    ws.send(json.dumps({"type": "authenticate", "token": token}))
                    self.assertEqual(json.loads(ws.recv())["type"], "authenticated")
                    ws.send(json.dumps({"id": 1, "op": "snapshot"}))
                    result = json.loads(ws.recv())
                    self.assertEqual(result["id"], 1)
                    self.assertEqual(result["data"]["files"][0]["path"], "example.txt")
                    ws.send(json.dumps({"id": 2, "op": "terminal"}))
                    denied = json.loads(ws.recv())
                    self.assertEqual(denied["type"], "error")
                    self.assertEqual(denied["error"], "PermissionError")
                server.shutdown()


if __name__ == "__main__":
    unittest.main()
