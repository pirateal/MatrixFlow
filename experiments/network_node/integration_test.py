#!/usr/bin/env python3
import socket, subprocess, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as td:
    cert, key = Path(td)/"cert.pem", Path(td)/"key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048",
        "-keyout", str(key), "-out", str(cert), "-days", "1", "-nodes",
        "-subj", "/CN=localhost", "-addext",
        "subjectAltName=DNS:localhost,IP:127.0.0.1"], check=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0)); port = probe.getsockname()[1]
    token = "integration-test-only-random-secret"
    server = subprocess.Popen(["python", "node.py", "controller", "--bind", "127.0.0.1",
        "--port", str(port), "--token", token, "--cert", str(cert), "--key", str(key)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        time.sleep(.4)
        client = subprocess.run(["python", "node.py", "node", "--controller", "127.0.0.1",
            "--port", str(port), "--token", token, "--node-id", "arm-loopback-test",
            "--ca", str(cert), "--server-name", "localhost"], cwd=ROOT,
            capture_output=True, text=True, timeout=15)
        output = server.communicate(timeout=5)[0]
        print(output, end=""); print(client.stdout, end="")
        if client.returncode: raise SystemExit(client.returncode)
        for marker in ("AUTHENTICATED", "PING", "FP4_TASK_PASS", "SHUTDOWN"):
            assert marker in output, "missing integration marker: " + marker
        print("TLS_REVERSE_LINK_INTEGRATION_PASS")
    finally:
        if server.poll() is None:
            server.kill(); server.wait()
