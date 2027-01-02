import importlib
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient


def load_app(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "research_os.db"))
    import app as module
    module = importlib.reload(module)
    return module, TestClient(module.app)


def test_health_and_seeded_queue(tmp_path, monkeypatch):
    module, client = load_app(tmp_path, monkeypatch)
    assert client.get("/api/health").json()["ok"] is True
    state = client.get("/api/state").json()
    assert state["counts"]["queued"] == 3
    assert len(state["tasks"]) == 3


def test_worker_claim_and_completion_lease_owner(tmp_path, monkeypatch):
    module, client = load_app(tmp_path, monkeypatch)
    assert client.post("/api/workers/register", json={
        "id": "worker-a", "name": "Test worker", "architecture": "x86_64",
        "capabilities": ["cpu", "python"]
    }).status_code == 200
    claimed = client.post("/api/workers/worker-a/claim").json()["task"]
    assert claimed["status"] == "running"
    assert claimed["worker_id"] == "worker-a"

    wrong_owner = client.post(f"/api/tasks/{claimed['id']}/complete", json={
        "worker_id": "worker-b", "result": "not allowed", "success": True
    })
    assert wrong_owner.status_code == 409

    done = client.post(f"/api/tasks/{claimed['id']}/complete", json={
        "worker_id": "worker-a", "result": "verified test result", "success": True
    })
    assert done.status_code == 200
    assert done.json()["status"] == "completed"


def test_expired_lease_is_requeued_for_another_worker(tmp_path, monkeypatch):
    module, client = load_app(tmp_path, monkeypatch)
    for wid in ("worker-a", "worker-b"):
        assert client.post("/api/workers/register", json={
            "id": wid, "name": wid, "architecture": "arm64"
        }).status_code == 200
    first = client.post("/api/workers/worker-a/claim").json()["task"]
    with module.db() as conn:
        conn.execute("UPDATE tasks SET lease_until=? WHERE id=?", (time.time() - 1, first["id"]))
    second = client.post("/api/workers/worker-b/claim").json()["task"]
    assert second["id"] == first["id"]
    assert second["worker_id"] == "worker-b"
    assert second["attempts"] == first["attempts"] + 1


def test_database_survives_application_restart(tmp_path, monkeypatch):
    module, client = load_app(tmp_path, monkeypatch)
    response = client.post("/api/tasks", json={
        "title": "Persistence test task",
        "objective": "Confirm SQLite records remain after app restart.",
        "role": "reviewer",
        "priority": 1
    })
    assert response.status_code == 200
    task_id = response.json()["id"]

    module = importlib.reload(module)
    restarted = TestClient(module.app)
    state = restarted.get("/api/state").json()
    assert any(task["id"] == task_id for task in state["tasks"])


def test_heartbeat_renews_active_task_lease(tmp_path, monkeypatch):
    module, client = load_app(tmp_path, monkeypatch)
    client.post("/api/workers/register", json={
        "id": "worker-heartbeat", "name": "Heartbeat worker", "architecture": "x86_64"
    })
    task = client.post("/api/workers/worker-heartbeat/claim").json()["task"]
    with module.db() as conn:
        conn.execute("UPDATE tasks SET lease_until=? WHERE id=?", (time.time() + 1, task["id"]))
    response = client.post("/api/workers/worker-heartbeat/heartbeat")
    assert response.status_code == 200
    with module.db() as conn:
        lease = conn.execute("SELECT lease_until FROM tasks WHERE id=?", (task["id"],)).fetchone()[0]
    assert lease > time.time() + 100


def test_worker_token_is_enforced_when_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKER_TOKEN", "test-secret")
    module, client = load_app(tmp_path, monkeypatch)
    payload = {"id": "worker-secure", "name": "Secure worker", "architecture": "x86_64"}
    assert client.post("/api/workers/register", json=payload).status_code == 401
    assert client.post("/api/workers/register", json=payload,
                       headers={"X-Worker-Token": "test-secret"}).status_code == 200
