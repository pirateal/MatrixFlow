import socket
import socketserver
import pytest
from fastapi.testclient import TestClient
from app import create_app
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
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


def _request_through_proxy(proxy, timeout=15):
    with socket.create_connection(proxy.address, timeout=timeout) as connection:
        connection.settimeout(timeout)
        connection.sendall(b"GET /healthz HTTP/1.0\\r\\nHost: controller\\r\\n\\r\\n")
        response = b""
        while True:
            part = connection.recv(4096)
            if not part:
                break
            response += part
    return response


def test_four_workers_share_authenticated_mux_and_recover_after_disconnect(client, tmp_path):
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
    clients = []
    proxies = []
    try:
        for index in range(4):
            worker_id = f"worker-mux-integration-{index}"
            enrolled = client.post(
                "/api/v1/workers/enroll",
                headers={"Authorization": "Bearer test-worker-enrollment-token-123456"},
                json={"worker_id": worker_id, "display_name": f"Mux worker {index}", "architecture": "x86_64"},
            )
            assert enrolled.status_code == 200
            credential = enrolled.json()["worker_credential"]
            mux_client = WorkerMuxClient(
                "127.0.0.1", bridge.address[1], worker_id, credential, str(cert), "localhost",
            ).start()
            clients.append(mux_client)
            proxies.append(WorkerMuxHTTPProxy(mux_client, port=0).start())

        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(pool.map(_request_through_proxy, proxies))
        assert all(b"200 OK" in response and response.endswith(b"OK") for response in responses)

        # Drop one established worker session; the daemon must reconnect with
        # its individual identity while the other three sessions stay usable.
        assert clients[0].mux is not None
        clients[0].mux.close()
        recovered = _request_through_proxy(proxies[0], timeout=25)
        assert b"200 OK" in recovered and recovered.endswith(b"OK"), recovered
        still_live = _request_through_proxy(proxies[1])
        assert b"200 OK" in still_live and still_live.endswith(b"OK"), still_live
    finally:
        for proxy in proxies:
            proxy.close()
        for mux_client in clients:
            mux_client.close()
        bridge.close()
        api_server.shutdown()
        api_server.server_close()
