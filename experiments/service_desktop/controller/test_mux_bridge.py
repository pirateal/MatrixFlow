import socket
import socketserver
import pytest
from fastapi.testclient import TestClient
from app import create_app
import subprocess
import threading
import sys
from pathlib import Path
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "worker"))
from mux_bridge import MuxBridgeServer
from mux_client import WorkerMuxClient, WorkerMuxHTTPProxy



@pytest.fixture()
def client(tmp_path):
    database_url = f"sqlite:///{tmp_path / 'mux-test.db'}"
    app = create_app(
        database_url=database_url,
        admin_password="test-operator-password",
        session_secret="test-session-secret-that-is-long-enough-32",
        enrollment_token="test-worker-enrollment-token-123456",
        cookie_secure=False,
        create_schema=True,
    )
    with TestClient(app) as test_client:
        yield test_client

class FakeAPIHandler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(5)
        data = b""
        while b"\r\n\r\n" not in data and len(data) < 8192:
            part = self.request.recv(2048)
            if not part:
                return
            data += part
        self.request.sendall(
            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK"
        )


def test_worker_http_api_uses_authenticated_persistent_mux(client, tmp_path):
    enrolled = client.post(
        "/api/v1/workers/enroll",
        headers={"Authorization": "Bearer test-worker-enrollment-token-123456"},
        json={"worker_id": "worker-mux-integration", "display_name": "Mux integration", "architecture": "x86_64"},
    )
    credential = enrolled.json()["worker_credential"]
    session_factory = sessionmaker(bind=client.app.state.engine)

    cert = tmp_path / "mux.crt"
    key = tmp_path / "mux.key"
    subprocess.run([
        "openssl", "req", "-x509", "-newkey", "rsa:2048", "-sha256",
        "-nodes", "-days", "1", "-keyout", str(key), "-out", str(cert),
        "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost",
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    api_server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), FakeAPIHandler)
    api_server.daemon_threads = True
    api_thread = threading.Thread(target=api_server.serve_forever, daemon=True)
    api_thread.start()

    bridge = MuxBridgeServer(
        "127.0.0.1", 0, str(cert), str(key), session_factory,
        api_host="127.0.0.1", api_port=api_server.server_address[1],
        enrollment_token="test-worker-enrollment-token-123456",
    ).start()
    mux_client = WorkerMuxClient(
        "127.0.0.1", bridge.address[1], "worker-mux-integration",
        credential, str(cert), "localhost",
    ).start()
    proxy = WorkerMuxHTTPProxy(mux_client, port=0).start()
    try:
        with socket.create_connection(proxy.address, timeout=10) as connection:
            connection.settimeout(10)
            connection.sendall(b"GET /healthz HTTP/1.0\r\nHost: controller\r\n\r\n")
            response = b""
            while True:
                part = connection.recv(4096)
                if not part:
                    break
                response += part
        assert b"200 OK" in response, response
        assert response.endswith(b"OK"), response

        # Drop the established Mux session and verify the same worker identity
        # reconnects and can carry another controller API request.
        assert mux_client.mux is not None
        mux_client.mux.close()
        with socket.create_connection(proxy.address, timeout=25) as connection:
            connection.settimeout(25)
            connection.sendall(b"GET /healthz HTTP/1.0\\r\\nHost: controller\\r\\n\\r\\n")
            recovered = b""
            while True:
                part = connection.recv(4096)
                if not part:
                    break
                recovered += part
        assert b"200 OK" in recovered, recovered
        assert recovered.endswith(b"OK"), recovered
    finally:
        proxy.close()
        mux_client.close()
        bridge.close()
        api_server.shutdown()
        api_server.server_close()
