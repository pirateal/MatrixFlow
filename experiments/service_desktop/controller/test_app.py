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
        json={
            "worker_id": "worker-test-01",
            "display_name": "Test worker",
            "architecture": "x86_64",
            "capabilities": {"cpu_count": 4, "ram_gib": 16},
        },
    )
    assert enrolled.status_code == 200
    assert enrolled.json()["registered"] is True

    workers = client.get("/api/v1/workers")
    assert workers.status_code == 200
    assert workers.json()["workers"][0]["worker_id"] == "worker-test-01"

    logout = client.post("/api/v1/auth/logout", headers={"X-CSRF-Token": csrf})
    assert logout.status_code == 200
    assert client.get("/api/v1/workers").status_code == 401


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
