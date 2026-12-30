import socket
import time
import socketserver
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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
from models import Worker
from mux_bridge import MuxBridgeServer
from mux_client import WorkerMuxClient, WorkerMuxHTTPProxy
from matrixflow_worker import execute_network_probe
from check_mux_connection import collect_host_profile, verify_mux_connection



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
        storage_root=str(tmp_path / "storage"),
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
        request_line = data.split(b"\r\n", 1)[0]
        if request_line.startswith(b"GET /healthz "):
            body = b'{"status":"ok","service":"matrixflow-service-desktop-controller","api_version":"0.2.0"}'
        else:
            body = b"OK"
        self.request.sendall(
            b"HTTP/1.1 200 OK\r\nContent-Length: " + str(len(body)).encode("ascii")
            + b"\r\nConnection: close\r\n\r\n" + body
        )



class FakeOllamaHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length).decode("utf-8"))
        body = json.dumps({
            "id": "chatcmpl-matrixflow-test",
            "object": "chat.completion",
            "model": request.get("model", "test-model"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "served-by-worker-local-ollama"},
                "finish_reason": "stop",
            }],
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        return


def _request_through_proxy(proxy, timeout=15):
    with socket.create_connection(proxy.address, timeout=timeout) as connection:
        connection.settimeout(timeout)
        connection.sendall(b"GET /echo HTTP/1.0\r\nHost: controller\r\n\r\n")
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
    ollama_server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllamaHandler)
    ollama_thread = threading.Thread(target=ollama_server.serve_forever, daemon=True)
    ollama_thread.start()

    # Service Desktop Mux is TLS 1.3 only on both sides of the worker link.
    assert "TLSv1_3" in Path(__file__).with_name("mux_bridge.py").read_text()
    assert "TLSv1_3" in (Path(__file__).resolve().parents[1] / "worker" / "mux_client.py").read_text()

    bridge = MuxBridgeServer(
        "127.0.0.1", 0, str(cert), str(key), session_factory,
        api_host="127.0.0.1", api_port=api_server.server_address[1],
        enrollment_token="test-worker-enrollment-token-123456",
    ).start()
    client.app.state.mux_bridge = bridge
    clients = []
    proxies = []
    credentials = []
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
            credentials.append(credential)
            heartbeat = client.post(
                "/api/v1/workers/heartbeat",
                headers={"Authorization": "Bearer " + credential},
                json={"capabilities": {"cpu_count": 4, "peer_services": ["matrixflow_echo", "ollama_api"]}, "telemetry": {
                    "cpu_count": 4,
                    "services": {"ollama": {"state": "RUNNING", "model_count": 1, "models": [{"name": "lfm2.5:8b", "size_bytes": 1024}]}}
                }},
            )
            assert heartbeat.status_code == 200
            mux_client = WorkerMuxClient(
                "127.0.0.1", bridge.address[1], worker_id, credential, str(cert), "localhost",
                ollama_port=ollama_server.server_address[1],
            ).start()
            clients.append(mux_client)
            proxies.append(WorkerMuxHTTPProxy(mux_client, port=0).start())

        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(pool.map(_request_through_proxy, proxies))
        assert all(b"200 OK" in response and response.endswith(b"OK") for response in responses)
        # Inspect the negotiated session, not just the source configuration.
        assert all(worker.mux is not None for worker in clients)
        assert all(worker.mux.transport.version() == "TLSv1.3" for worker in clients)

        login = client.post("/api/v1/auth/login", json={"password": "test-operator-password"})
        csrf = login.json()["csrf_token"]
        network_status = client.get("/api/v1/network/status")
        assert network_status.status_code == 200
        network_data = network_status.json()
        assert network_data["mux_enabled"] is True
        assert network_data["listener_state"] == "LISTENING"
        assert network_data["tls_minimum_version"] == "TLSv1.3"
        assert network_data["connected_count"] == 4
        assert set(network_data["connected_workers"]) == {
            "worker-mux-integration-0", "worker-mux-integration-1",
            "worker-mux-integration-2", "worker-mux-integration-3",
        }
        assert network_data["negotiated_tls_versions"] == ["TLSv1.3"]
        assert network_data["peer_route_services"] == ["matrixflow_echo", "ollama_api"]
        assert network_data["max_concurrent_peer_routes"] == 128
        assert network_data["active_peer_routes"] == 0

        # The target must freshly advertise the requested peer service.
        with session_factory() as db:
            target_worker = db.get(Worker, "worker-mux-integration-1")
            saved_capabilities = dict(target_worker.capabilities or {})
            target_worker.capabilities = {"cpu_count": 4, "peer_services": []}
            db.commit()
        with pytest.raises(ConnectionError):
            clients[0].open_peer_stream("worker-mux-integration-1")
        with session_factory() as db:
            target_worker = db.get(Worker, "worker-mux-integration-1")
            target_worker.capabilities = saved_capabilities
            db.commit()

        # A worker can only request a named, allowlisted peer service.
        with pytest.raises(ConnectionError):
            clients[0].mux.open_stream({
                "kind": "peer_route",
                "version": 1,
                "target_worker_id": "worker-mux-integration-1",
                "service": "arbitrary_shell",
            }, timeout=5)

        # Open reciprocal source->target routes concurrently to prove that
        # simultaneous peer requests do not block either Mux reader.
        def peer_roundtrip(source_client, target_worker_id, payload_bytes):
            with source_client.open_peer_stream(target_worker_id) as peer:
                peer.settimeout(20)
                peer.sendall(payload_bytes)
                response = bytearray()
                while len(response) < len(payload_bytes):
                    chunk = peer.recv(min(65536, len(payload_bytes) - len(response)))
                    assert chunk, "peer route closed before echo completed"
                    response.extend(chunk)
                return bytes(response)

        peer_payload_a = bytes((index * 29) % 256 for index in range(131071))
        peer_payload_b = bytes((index * 17 + 3) % 256 for index in range(98317))
        with ThreadPoolExecutor(max_workers=2) as pool:
            forward = pool.submit(peer_roundtrip, clients[0], "worker-mux-integration-1", peer_payload_a)
            reverse = pool.submit(peer_roundtrip, clients[1], "worker-mux-integration-0", peer_payload_b)
            assert forward.result(timeout=30) == peer_payload_a
            assert reverse.result(timeout=30) == peer_payload_b

        # A source worker can invoke the target worker's Ollama-compatible API
        # through the same peer route; the target's Ollama port remains loopback-only.
        ollama_request_body = json.dumps({
            "model": "lfm2.5:8b",
            "messages": [{"role": "user", "content": "peer route"}],
        }).encode("utf-8")
        ollama_request = (
            b"POST /api/chat HTTP/1.1\r\n"
            b"Host: worker-target\r\n"
            b"Content-Type: application/json\r\n"
            + b"Content-Length: " + str(len(ollama_request_body)).encode("ascii") + b"\r\n"
            + b"Connection: close\r\n\r\n" + ollama_request_body
        )
        with clients[0].open_peer_stream("worker-mux-integration-1", service="ollama_api") as peer:
            peer.settimeout(20)
            peer.sendall(ollama_request)
            ollama_response = bytearray()
            while True:
                chunk = peer.recv(4096)
                if not chunk:
                    break
                ollama_response.extend(chunk)
                assert len(ollama_response) <= 65536
        assert b"200 OK" in ollama_response
        assert b"served-by-worker-local-ollama" in ollama_response

        # The durable queue pins this test to its declared source worker.
        created_probe = client.post(
            "/api/v1/jobs/network-probes",
            headers={"X-CSRF-Token": csrf},
            json={
                "source_worker_id": "worker-mux-integration-0",
                "target_worker_id": "worker-mux-integration-1",
                "byte_count": 262147,
                "seed": 77,
            },
        )
        assert created_probe.status_code == 201, created_probe.text
        probe_job = created_probe.json()["job"]
        assert probe_job["requested_worker_id"] == "worker-mux-integration-0"
        wrong_worker_claim = client.post(
            "/api/v1/jobs/claim",
            headers={"Authorization": "Bearer " + credentials[1]},
            json={},
        )
        assert wrong_worker_claim.status_code == 200
        assert wrong_worker_claim.json()["job"] is None
        source_claim = client.post(
            "/api/v1/jobs/claim",
            headers={"Authorization": "Bearer " + credentials[0]},
            json={},
        )
        assert source_claim.status_code == 200
        leased_probe = source_claim.json()["job"]
        assert leased_probe["job_id"] == probe_job["job_id"]
        probe_result = execute_network_probe(
            leased_probe["payload"], clients[0], "worker-mux-integration-0"
        )
        assert probe_result["bytes_verified"] == 262147
        assert probe_result["source_worker_id"] == "worker-mux-integration-0"
        assert probe_result["target_worker_id"] == "worker-mux-integration-1"
        completed_probe = client.post(
            "/api/v1/jobs/" + probe_job["job_id"] + "/complete",
            headers={
                "Authorization": "Bearer " + credentials[0],
                "X-Job-Lease": leased_probe["lease_token"],
            },
            json={"success": True, "result": probe_result},
        )
        assert completed_probe.status_code == 200, completed_probe.text
        assert completed_probe.json()["status"] == "SUCCEEDED"

        mesh_worker_ids = [
            "worker-mux-integration-0",
            "worker-mux-integration-1",
            "worker-mux-integration-2",
        ]
        mesh_created = client.post(
            "/api/v1/jobs/network-mesh-probes",
            headers={"X-CSRF-Token": csrf},
            json={"worker_ids": mesh_worker_ids, "byte_count": 32771, "seed": 91},
        )
        assert mesh_created.status_code == 201, mesh_created.text
        mesh_body = mesh_created.json()
        assert mesh_body["worker_count"] == 3
        assert mesh_body["directed_route_count"] == 6
        mesh_id = mesh_body["mesh_run_id"]
        mesh_edges = {
            (job["payload"]["source_worker_id"], job["payload"]["target_worker_id"])
            for job in mesh_body["jobs"]
        }
        assert mesh_edges == {
            (source, target)
            for source in mesh_worker_ids
            for target in mesh_worker_ids
            if source != target
        }
        assert all(
            job["requested_worker_id"] == job["payload"]["source_worker_id"]
            for job in mesh_body["jobs"]
        )

        mesh_status = client.get("/api/v1/jobs/network-mesh-probes/" + mesh_id)
        assert mesh_status.status_code == 200, mesh_status.text
        assert mesh_status.json()["status_counts"] == {"PENDING": 6}
        assert mesh_status.json()["complete"] is False
        for source_index, source_worker_id in enumerate(mesh_worker_ids):
            source_credential = credentials[source_index]
            for target_worker_id in mesh_worker_ids:
                if target_worker_id == source_worker_id:
                    continue
                claim = client.post(
                    "/api/v1/jobs/claim",
                    headers={"Authorization": "Bearer " + source_credential},
                    json={},
                )
                assert claim.status_code == 200, claim.text
                leased = claim.json()["job"]
                assert leased is not None
                assert leased["payload"]["mesh_run_id"] == mesh_id
                assert leased["payload"]["source_worker_id"] == source_worker_id
                route_result = execute_network_probe(
                    leased["payload"], clients[source_index], source_worker_id
                )
                completed = client.post(
                    "/api/v1/jobs/" + leased["job_id"] + "/complete",
                    headers={
                        "Authorization": "Bearer " + source_credential,
                        "X-Job-Lease": leased["lease_token"],
                    },
                    json={"success": True, "result": route_result},
                )
                assert completed.status_code == 200, completed.text
                assert completed.json()["status"] == "SUCCEEDED"

        mesh_status = client.get("/api/v1/jobs/network-mesh-probes/" + mesh_id)
        assert mesh_status.status_code == 200, mesh_status.text
        mesh_result = mesh_status.json()
        assert mesh_result["complete"] is True
        assert mesh_result["successful_routes"] == 6
        assert mesh_result["failed_routes"] == 0
        assert mesh_result["average_mib_per_second"] > 0
        assert len(mesh_result["routes"]) == 6

        duplicate_mesh = client.post(
            "/api/v1/jobs/network-mesh-probes",
            headers={"X-CSRF-Token": csrf},
            json={"worker_ids": [mesh_worker_ids[0], mesh_worker_ids[0]]},
        )
        assert duplicate_mesh.status_code == 422

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and bridge.status()["active_peer_routes"]:
            time.sleep(0.02)
        assert bridge.status()["active_peer_routes"] == 0
        assert bridge.status()["peer_routes_opened"] >= 4
        assert bridge.status()["peer_routes_completed"] >= 4
        assert bridge.status()["peer_routes_failed"] == 0
        assert bridge.status()["peer_route_bytes_source_to_target"] >= 491535
        assert bridge.status()["peer_route_bytes_target_to_source"] >= 491535

        # The same preflight command used on independently hosted Ubuntu workers
        # must prove the TLS session and a real controller API request over Mux.
        host_profile = collect_host_profile()
        assert host_profile["architecture"] in ("x86_64", "aarch64")
        assert host_profile["supported_architecture"] is True
        assert host_profile["python_supported"] is True
        assert host_profile["logical_cpu_count"] >= 1

        preflight_enrollment = client.post(
            "/api/v1/workers/enroll",
            headers={"Authorization": "Bearer test-worker-enrollment-token-123456"},
            json={"worker_id": "worker-mux-preflight", "display_name": "Mux preflight", "architecture": "aarch64"},
        )
        assert preflight_enrollment.status_code == 200
        preflight = verify_mux_connection(
            "127.0.0.1", bridge.address[1], "worker-mux-preflight",
            preflight_enrollment.json()["worker_credential"], str(cert), "localhost", timeout=15,
            peer_target_worker_id="worker-mux-integration-1", peer_bytes=65537, peer_seed=91,
        )
        assert preflight["tls_version"] == "TLSv1.3"
        assert preflight["api_status"].startswith("HTTP/1.1 200")
        assert preflight["mux_authenticated"] is True
        assert preflight["controller_api_routed"] is True
        assert preflight["peer_route"]["target_worker_id"] == "worker-mux-integration-1"
        assert preflight["peer_route"]["bytes_verified"] == 65537
        assert len(preflight["peer_route"]["sha256"]) == 64

        model_inventory = client.get("/api/v1/models")
        assert model_inventory.status_code == 200
        assert len(model_inventory.json()["models"]) == 4
        assert all(item["available"] for item in model_inventory.json()["models"])
        chat = client.post(
            "/api/v1/ai/chat/completions",
            headers={"X-CSRF-Token": csrf},
            json={
                "model": "lfm2.5:8b",
                "worker_id": "worker-mux-integration-2",
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        assert chat.status_code == 200, chat.text
        assert chat.json()["matrixflow_worker_id"] == "worker-mux-integration-2"
        assert chat.json()["choices"][0]["message"]["content"] == "served-by-worker-local-ollama"

        routed_workers = []
        for _ in range(2):
            routed = client.post(
                "/api/v1/ai/chat/completions",
                headers={"X-CSRF-Token": csrf},
                json={"model": "lfm2.5:8b", "messages": [{"role": "user", "content": "route me"}]},
            )
            assert routed.status_code == 200, routed.text
            routed_workers.append(routed.json()["matrixflow_worker_id"])
        assert routed_workers[0] != routed_workers[1]

        # Drop one established worker session; the daemon must reconnect with
        # its individual identity while the other three sessions stay live.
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
        client.app.state.mux_bridge = None
        api_server.shutdown()
        api_server.server_close()
        ollama_server.shutdown()
        ollama_server.server_close()
