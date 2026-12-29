import pytest
from fastapi.testclient import TestClient

from app import create_app


@pytest.fixture()
def client(tmp_path):
    database_url = f"sqlite:///{tmp_path / 'service-desktop-test.db'}"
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


def test_health(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_operator_login_and_worker_enrollment(client):
    assert client.get("/api/v1/workers").status_code == 401
    login = client.post("/api/v1/auth/login", json={"password": "test-operator-password"})
    assert login.status_code == 200
    csrf = login.json()["csrf_token"]
    enrolled = client.post(
        "/api/v1/workers/enroll",
        headers={"Authorization": "Bearer test-worker-enrollment-token-123456"},
        json={"worker_id": "worker-test-01", "display_name": "Test worker", "architecture": "x86_64", "capabilities": {"cpu_count": 4}},
    )
    assert enrolled.status_code == 200
    assert enrolled.json()["registered"] is True
    credential = enrolled.json()["worker_credential"]
    assert len(credential) >= 40
    workers = client.get("/api/v1/workers").json()["workers"]
    assert workers[0]["state"] == "ENROLLED"
    logout = client.post("/api/v1/auth/logout", headers={"X-CSRF-Token": csrf})
    assert logout.status_code == 200
    assert client.get("/api/v1/workers").status_code == 401


def test_heartbeat_updates_live_inventory_and_metrics(client):
    denied = client.post("/api/v1/workers/heartbeat", json={"telemetry": {"cpu_count": 4}})
    assert denied.status_code == 401
    enrolled = client.post(
        "/api/v1/workers/enroll",
        headers={"Authorization": "Bearer test-worker-enrollment-token-123456"},
        json={"worker_id": "worker-heartbeat", "display_name": "Heartbeat worker", "architecture": "aarch64", "capabilities": {"cache": {"L3_data": "64M"}}},
    )
    token = enrolled.json()["worker_credential"]
    heartbeat = client.post(
        "/api/v1/workers/heartbeat",
        headers={"Authorization": "Bearer " + token},
        json={"capabilities": {"cpu_count": 8, "cache": {"L3_data": "64M"}}, "telemetry": {"cpu_count": 8, "ram_total_mb": 32768, "ram_available_mb": 24000}, "daemon_version": "0.2.0"},
    )
    assert heartbeat.status_code == 200
    assert heartbeat.json()["state"] == "ONLINE"
    client.post("/api/v1/auth/login", json={"password": "test-operator-password"})
    workers = client.get("/api/v1/workers").json()["workers"]
    worker = next(w for w in workers if w["worker_id"] == "worker-heartbeat")
    assert worker["state"] == "ONLINE"
    assert worker["telemetry"]["ram_available_mb"] == 24000
    summary = client.get("/api/v1/metrics/summary")
    assert summary.status_code == 200
    assert summary.json()["online_workers"] == 1
    assert summary.json()["reported_cpu_count"] == 8


def test_reenrollment_rotates_worker_credential(client):
    payload = {"worker_id": "worker-rotate", "display_name": "Rotate", "architecture": "x86_64"}
    headers = {"Authorization": "Bearer test-worker-enrollment-token-123456"}
    first = client.post("/api/v1/workers/enroll", headers=headers, json=payload).json()["worker_credential"]
    second = client.post("/api/v1/workers/enroll", headers=headers, json=payload).json()["worker_credential"]
    assert first != second
    rejected = client.post("/api/v1/workers/heartbeat", headers={"Authorization": "Bearer " + first}, json={})
    assert rejected.status_code == 401


def test_bad_credentials_csrf_and_enrollment_token(client):
    assert client.post("/api/v1/auth/login", json={"password": "wrong"}).status_code == 401
    client.post("/api/v1/auth/login", json={"password": "test-operator-password"})
    assert client.post("/api/v1/auth/logout").status_code == 403
    denied = client.post(
        "/api/v1/workers/enroll",
        headers={"Authorization": "Bearer wrong"},
        json={"worker_id": "w1", "display_name": "x", "architecture": "aarch64"},
    )
    assert denied.status_code == 401


def test_invalid_worker_identity_is_rejected(client):
    response = client.post(
        "/api/v1/workers/enroll",
        headers={"Authorization": "Bearer test-worker-enrollment-token-123456"},
        json={"worker_id": "../root", "display_name": "bad", "architecture": "aarch64"},
    )
    assert response.status_code == 422
