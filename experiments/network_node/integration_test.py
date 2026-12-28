#!/usr/bin/env python3
import socket, socketserver, subprocess, tempfile, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
class EchoHandler(socketserver.BaseRequestHandler):
    def handle(self):
        chunks = []
        while True:
            chunk = self.request.recv(4096)
            if not chunk: break
            chunks.append(chunk)
        self.request.sendall(b"".join(chunks).upper())

with tempfile.TemporaryDirectory() as td:
    cert, key = Path(td)/"cert.pem", Path(td)/"key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048",
        "-keyout", str(key), "-out", str(cert), "-days", "1", "-nodes",
        "-subj", "/CN=localhost", "-addext",
        "subjectAltName=DNS:localhost,IP:127.0.0.1"], check=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0)); port = probe.getsockname()[1]
    echo = socketserver.ThreadingTCPServer(("127.0.0.1", 0), EchoHandler)
    echo.daemon_threads = True
    threading.Thread(target=echo.serve_forever, daemon=True).start()
    echo_destination = "127.0.0.1:" + str(echo.server_address[1])
    token = "integration-test-only-random-secret"
    server = subprocess.Popen(["python", "node.py", "controller", "--bind", "127.0.0.1",
        "--port", str(port), "--token", token, "--cert", str(cert), "--key", str(key), "--tcp-test-destination", echo_destination],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        time.sleep(.4)
        client = subprocess.run(["python", "node.py", "node", "--controller", "127.0.0.1",
            "--port", str(port), "--token", token, "--node-id", "arm-loopback-test",
            "--ca", str(cert), "--server-name", "localhost",
            "--allow-destination", echo_destination], cwd=ROOT,
            capture_output=True, text=True, timeout=15)
        output = server.communicate(timeout=5)[0]
        print(output, end=""); print(client.stdout, end="")
        if client.returncode: raise SystemExit(client.returncode)
        for marker in ("AUTHENTICATED", "PING", "FP4_TASK_PASS", "TCP_FORWARD_PASS", "TCP_ALLOWLIST_BLOCK_PASS", "SHUTDOWN"):
            assert marker in output, "missing integration marker: " + marker
        print("TLS_REVERSE_LINK_INTEGRATION_PASS")
    finally:
        if server.poll() is None:
            server.kill(); server.wait()
        echo.shutdown(); echo.server_close()
