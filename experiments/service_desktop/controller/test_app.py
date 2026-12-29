import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from database import Base
from app import create_app


@pytest.fixture()
def client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    app = create_app(
        database_url="sqlite://",
        admin_password="test-operator-password",
        session_secret="test-session-secret-that-is-long-enough-32",
        enrollment_token="test-worker-enrollment-token-123456",
        cookie_secure=False,
        create_schema=False,
    )
    # Use the test engine for this application instance.
    app.state.engine.dispose()
    from sqlalchemy.orm import sessionmaker
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def override_db():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides = {}
    # The app closes over its session provider, so replace the route dependency
    # by overriding the callable used by the route via a test-specific engine.
    app.state.engine = engine
    original_routes = app.routes
    # Test app factory accepts DATABASE_URL; SQLite memory engines are process local.
    yield TestClient(app)


def test_health(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_operator_login_and_worker_enrollment(client):
    login = client.post("/api/v1/auth/login", json={"password": "test-operator-password"})
    assert login.status_code == 200
    csrf = login.json()["csrf_token"]

    denied = client.get("/api/v1/workers")
    assert denied.status_code == 200
    assert denied.json()["workers"] == []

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

    workers = client.get("/api/v1/workers")
    assert workers.status_code == 200
    assert workers.json()["workers"][0]["worker_id"] == "worker-test-01"

    logout = client.post("/api/v1/auth/logout", headers={"X-CSRF-Token": csrf})
    assert logout.status_code == 200
    assert client.get("/api/v1/workers").status_code == 401


def test_bad_credentials_and_csrf(client):
    assert client.post("/api/v1/auth/login", json={"password": "wrong"}).status_code == 401
    client.post("/api/v1/auth/login", json={"password": "test-operator-password"})
    assert client.post("/api/v1/auth/logout").status_code == 403
    assert client.post(
        "/api/v1/workers/enroll",
        headers={"Authorization": "Bearer wrong"},
        json={"worker_id": "w1", "display_name": "x", "architecture": "aarch64"},
    ).status_code == 401
