from datetime import datetime, timedelta, timezone
import importlib.util
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import create_app
from models import Job
from sqlalchemy.orm import sessionmaker
from mux_bridge import validate_worker_credential, worker_proof


@pytest.fixture()
def client(tmp_path):
    database_url = f"sqlite:///{tmp_path / 'service-desktop-test.db'}"
    app = create_app(
        database_url=database_url,
        admin_password="test-operator-password",
        session_secret="test-session-secret-that-is-long-enough-32",
        enrollment_token="test-worker-enrollment-token-123456",
        controller_token="test-controller-token-12345678901234567890",
        cookie_secure=False,
        create_schema=True,
        storage_root=str(tmp_path / "storage"),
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


def test_durable_job_claim_and_lease_completion(client):
    login = client.post("/api/v1/auth/login", json={"password": "test-operator-password"})
    csrf = login.json()["csrf_token"]
    created = client.post(
        "/api/v1/jobs",
        headers={"X-CSRF-Token": csrf},
        json={"job_type": "matrixflow.sha256", "payload": {"data": "hello matrixflow"}, "max_attempts": 2},
    )
    assert created.status_code == 200
    job_id = created.json()["job"]["job_id"]
    assert created.json()["job"]["status"] == "PENDING"

    enrolled = client.post(
        "/api/v1/workers/enroll",
        headers={"Authorization": "Bearer test-worker-enrollment-token-123456"},
        json={"worker_id": "worker-job-01", "display_name": "Job worker", "architecture": "x86_64"},
    )
    worker_token = enrolled.json()["worker_credential"]
    assert client.post("/api/v1/jobs/claim").status_code == 401
    claim = client.post("/api/v1/jobs/claim", headers={"Authorization": "Bearer " + worker_token})
    job = claim.json()["job"]
    assert job["job_id"] == job_id
    assert job["status"] == "RUNNING"
    assert job["attempts"] == 1

    wrong = client.post(
        f"/api/v1/jobs/{job_id}/complete",
        headers={"Authorization": "Bearer " + worker_token, "X-Job-Lease": "wrong-lease"},
        json={"success": True, "result": {"sha256": "not-trusted"}},
    )
    assert wrong.status_code == 409

    completed = client.post(
        f"/api/v1/jobs/{job_id}/complete",
        headers={"Authorization": "Bearer " + worker_token, "X-Job-Lease": job["lease_token"]},
        json={"success": True, "result": {"sha256": "abc123", "bytes": 16}},
    )
    assert completed.status_code == 200
    assert completed.json()["status"] == "SUCCEEDED"
    listed = client.get("/api/v1/jobs").json()["jobs"]
    assert listed[0]["result"]["sha256"] == "abc123"


def test_failed_job_is_requeued_until_attempt_limit(client):
    login = client.post("/api/v1/auth/login", json={"password": "test-operator-password"})
    csrf = login.json()["csrf_token"]
    created = client.post(
        "/api/v1/jobs",
        headers={"X-CSRF-Token": csrf},
        json={"job_type": "matrixflow.cpu_primes", "payload": {"limit": 1000}, "max_attempts": 2},
    )
    job_id = created.json()["job"]["job_id"]
    enrolled = client.post(
        "/api/v1/workers/enroll",
        headers={"Authorization": "Bearer test-worker-enrollment-token-123456"},
        json={"worker_id": "worker-retry-01", "display_name": "Retry worker", "architecture": "aarch64"},
    )
    token = enrolled.json()["worker_credential"]
    first = client.post("/api/v1/jobs/claim", headers={"Authorization": "Bearer " + token}).json()["job"]
    failed = client.post(
        f"/api/v1/jobs/{job_id}/complete",
        headers={"Authorization": "Bearer " + token, "X-Job-Lease": first["lease_token"]},
        json={"success": False, "error": "simulated transient failure"},
    )
    assert failed.json()["status"] == "PENDING"
    second = client.post("/api/v1/jobs/claim", headers={"Authorization": "Bearer " + token}).json()["job"]
    assert second["attempts"] == 2
    failed_again = client.post(
        f"/api/v1/jobs/{job_id}/complete",
        headers={"Authorization": "Bearer " + token, "X-Job-Lease": second["lease_token"]},
        json={"success": False, "error": "second failure"},
    )
    assert failed_again.json()["status"] == "FAILED"


def test_worker_daemon_builtin_tasks_are_bounded_and_deterministic(monkeypatch, tmp_path):
    worker_path = Path(__file__).resolve().parents[1] / "worker" / "matrixflow_worker.py"
    spec = importlib.util.spec_from_file_location("matrixflow_worker", worker_path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)

    fp4_source = Path(__file__).resolve().parents[3] / "experiments" / "cache_circuits" / "fp4_logic_fabric.c"
    fp4_library = tmp_path / "libmatrixflow_fp4.so"
    subprocess.run([
        "cc", "-O3", "-std=c11", "-fPIC", "-shared", "-DMATRIXFLOW_FP4_LIBRARY",
        "-o", str(fp4_library), str(fp4_source),
    ], check=True)
    monkeypatch.setenv("MATRIXFLOW_FP4_LIBRARY", str(fp4_library))

    digest = worker.execute_job({"job_type": "matrixflow.sha256", "payload": {"data": "hello"}})
    assert digest == {"sha256": "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824", "bytes": 5}

    primes = worker.execute_job({"job_type": "matrixflow.cpu_primes", "payload": {"limit": 100}})
    assert primes["prime_count"] == 25


    fp4_alu = worker.execute_job({
        "job_type": "matrixflow.fp4_shard",
        "payload": {"start": 0, "count": 256, "seed": 12345, "repetitions": 2, "mode": "alu4"},
    })
    fp4_alu_repeat = worker.execute_job({
        "job_type": "matrixflow.fp4_shard",
        "payload": {"start": 0, "count": 256, "seed": 12345, "repetitions": 2, "mode": "alu4"},
    })
    assert fp4_alu["output_bytes"] == 256
    assert fp4_alu["output_sha256"] == fp4_alu_repeat["output_sha256"]
    fp4_lut = worker.execute_job({
        "job_type": "matrixflow.fp4_shard",
        "payload": {"start": 4096, "count": 128, "seed": 7, "repetitions": 1, "mode": "lut2"},
    })
    assert fp4_lut["output_bytes"] == 256
    assert fp4_lut["mode"] == "lut2"

    truth = worker.execute_job({"job_type": "matrixflow.fp4_truth_table", "payload": {}})
    assert truth["function_count"] == 16
    assert truth["truth_tables"][0]["outputs"] == [0, 0, 0, 0]
    assert truth["truth_tables"][15]["outputs"] == [1, 1, 1, 1]


    class FakeOllamaResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return b'{"models":[{"name":"lfm2.5:8b","size":1234}]}'

    monkeypatch.setattr(worker.urllib.request, "urlopen", lambda *_args, **_kwargs: FakeOllamaResponse())
    ollama = worker.probe_ollama()
    assert ollama["state"] == "RUNNING"
    assert ollama["model_count"] == 1
    assert ollama["models"][0]["name"] == "lfm2.5:8b"

    with pytest.raises(ValueError):
        worker.execute_job({"job_type": "matrixflow.cpu_primes", "payload": {"limit": 999999999}})
    with pytest.raises(ValueError):
        worker.execute_job({"job_type": "matrixflow.fp4_shard", "payload": {"count": 0, "mode": "alu4"}})
    with pytest.raises(ValueError):
        worker.execute_job({"job_type": "unknown.shell", "payload": {"command": "id"}})


def test_worker_service_inventory_is_operator_visible_and_stale_safe(client):
    enrolled = client.post(
        "/api/v1/workers/enroll",
        headers={"Authorization": "Bearer test-worker-enrollment-token-123456"},
        json={"worker_id": "worker-ollama", "display_name": "Ollama host", "architecture": "x86_64", "capabilities": {"native_fp4_fabric": True}},
    )
    token = enrolled.json()["worker_credential"]
    heartbeat = client.post(
        "/api/v1/workers/heartbeat",
        headers={"Authorization": "Bearer " + token},
        json={
            "capabilities": {"cpu_count": 4, "native_fp4_fabric": True},
            "telemetry": {"cpu_count": 4, "services": {"ollama": {"state": "RUNNING", "model_count": 2, "models": [{"name": "lfm2.5:8b", "size_bytes": 1234}]}}},
        },
    )
    assert heartbeat.status_code == 200
    assert client.get("/api/v1/services").status_code == 401
    client.post("/api/v1/auth/login", json={"password": "test-operator-password"})
    data = client.get("/api/v1/services").json()
    ollama = next(item for item in data["services"] if item["worker_id"] == "worker-ollama" and item["service_id"] == "ollama")
    assert ollama["service_id"] == "ollama"
    assert ollama["state"] == "RUNNING"
    assert ollama["model_count"] == 2
    fp4 = next(item for item in data["services"] if item["worker_id"] == "worker-ollama" and item["service_id"] == "native_fp4_fabric")
    assert fp4["state"] == "READY"


def test_mux_auth_uses_per_worker_credential_and_nonce(client):
    enrolled = client.post(
        "/api/v1/workers/enroll",
        headers={"Authorization": "Bearer test-worker-enrollment-token-123456"},
        json={"worker_id": "worker-mux-auth", "display_name": "Mux auth worker", "architecture": "x86_64"},
    )
    credential = enrolled.json()["worker_credential"]
    session_factory = sessionmaker(bind=client.app.state.engine)
    assert validate_worker_credential(session_factory, "worker-mux-auth", credential)
    assert not validate_worker_credential(session_factory, "worker-mux-auth", "x" * 64)
    assert validate_worker_credential(
        session_factory, "worker-mux-auth", "test-worker-enrollment-token-123456",
        "test-worker-enrollment-token-123456",
    )
    proof_a = worker_proof(credential, "nonce-a", "worker-mux-auth")
    proof_b = worker_proof(credential, "nonce-b", "worker-mux-auth")
    assert proof_a != proof_b
    assert proof_a != worker_proof(credential, "nonce-a", "worker-other")


def test_native_fp4_shard_job_is_validated_and_queued(client):
    login = client.post("/api/v1/auth/login", json={"password": "test-operator-password"})
    headers = {"X-CSRF-Token": login.json()["csrf_token"]}
    invalid = client.post(
        "/api/v1/jobs",
        headers=headers,
        json={"job_type": "matrixflow.fp4_shard", "payload": {"count": 0, "mode": "alu4"}},
    )
    assert invalid.status_code == 422
    created = client.post(
        "/api/v1/jobs",
        headers=headers,
        json={"job_type": "matrixflow.fp4_shard", "payload": {
            "start": 4096, "count": 1024, "seed": 7, "repetitions": 3, "mode": "lut2",
        }},
    )
    assert created.status_code == 200
    assert created.json()["job"]["job_type"] == "matrixflow.fp4_shard"


def test_fp4_batch_fans_out_to_multiple_workers_and_aggregates_progress(client):
    login = client.post("/api/v1/auth/login", json={"password": "test-operator-password"})
    csrf = login.json()["csrf_token"]
    created = client.post(
        "/api/v1/jobs/fp4-batches",
        headers={"X-CSRF-Token": csrf},
        json={"total_count": 1024, "shard_count": 4, "seed": 7, "repetitions": 1, "mode": "alu4"},
    )
    assert created.status_code == 200
    batch = created.json()
    assert batch["shard_count"] == 4
    shards = sorted(batch["jobs"], key=lambda item: item["payload"]["start"])
    assert [(item["payload"]["start"], item["payload"]["count"]) for item in shards] == [
        (0, 256), (256, 256), (512, 256), (768, 256),
    ]

    claimed = []
    for index in range(4):
        enrolled = client.post(
            "/api/v1/workers/enroll",
            headers={"Authorization": "Bearer test-worker-enrollment-token-123456"},
            json={"worker_id": f"worker-fp4-{index}", "display_name": f"FP4 worker {index}", "architecture": "x86_64"},
        )
        token = enrolled.json()["worker_credential"]
        claim = client.post("/api/v1/jobs/claim", headers={"Authorization": "Bearer " + token})
        claimed.append((token, claim.json()["job"]))
    assert len({item[1]["job_id"] for item in claimed}) == 4
    assert {item[1]["job_id"] for item in claimed} == {item["job_id"] for item in shards}

    for index, (token, job) in enumerate(claimed):
        complete = client.post(
            f"/api/v1/jobs/{job['job_id']}/complete",
            headers={"Authorization": "Bearer " + token, "X-Job-Lease": job["lease_token"]},
            json={"success": True, "result": {"output_sha256": f"{index:064x}", "count": job["payload"]["count"]}},
        )
        assert complete.status_code == 200
        assert complete.json()["status"] == "SUCCEEDED"

    status = client.get(f"/api/v1/jobs/fp4-batches/{batch['batch_id']}")
    assert status.status_code == 200
    result = status.json()
    assert result["complete"] is True
    assert result["status_counts"] == {"SUCCEEDED": 4}
    assert result["total_elements"] == 1024
    assert result["completed_elements"] == 1024


def test_shared_files_require_operator_and_csrf_and_verify_content(client):
    assert client.get("/api/v1/files").status_code == 401
    login = client.post("/api/v1/auth/login", json={"password": "test-operator-password"})
    csrf = login.json()["csrf_token"]
    assert client.post("/api/v1/files?name=notes.txt", content=b"hello").status_code == 403
    uploaded = client.post(
        "/api/v1/files?name=notes.txt",
        headers={"X-CSRF-Token": csrf, "Content-Type": "application/octet-stream"},
        content=b"MatrixFlow shared resource",
    )
    assert uploaded.status_code == 201, uploaded.text
    item = uploaded.json()
    assert item["size_bytes"] == len(b"MatrixFlow shared resource")
    import hashlib
    assert item["sha256"] == hashlib.sha256(b"MatrixFlow shared resource").hexdigest()
    listing = client.get("/api/v1/files")
    assert listing.status_code == 200
    assert listing.json()["used_bytes"] == item["size_bytes"]
    fetched = client.get("/api/v1/files/" + item["file_id"])
    assert fetched.status_code == 200
    assert fetched.content == b"MatrixFlow shared resource"
    assert fetched.headers["x-content-sha256"] == item["sha256"]
    assert client.delete("/api/v1/files/" + item["file_id"]).status_code == 403
    removed = client.delete("/api/v1/files/" + item["file_id"], headers={"X-CSRF-Token": csrf})
    assert removed.status_code == 200
    assert client.get("/api/v1/files/" + item["file_id"]).status_code == 404



def test_worker_resource_transfer_requires_assigned_job_and_live_lease(client):
    import hashlib

    login = client.post("/api/v1/auth/login", json={"password": "test-operator-password"})
    csrf = login.json()["csrf_token"]
    content = b"worker staged bytes with exact integrity"
    uploaded = client.post(
        "/api/v1/files?name=matrix-input.bin",
        headers={"X-CSRF-Token": csrf, "Content-Type": "application/octet-stream"},
        content=content,
    )
    assert uploaded.status_code == 201
    resource = uploaded.json()
    assert resource["sha256"] == hashlib.sha256(content).hexdigest()

    created = client.post(
        "/api/v1/jobs",
        headers={"X-CSRF-Token": csrf},
        json={
            "job_type": "matrixflow.resource_verify",
            "payload": {},
            "resource_file_ids": [resource["file_id"]],
            "max_attempts": 2,
        },
    )
    assert created.status_code == 200, created.text
    job_id = created.json()["job"]["job_id"]
    assert created.json()["job"]["resource_file_ids"] == [resource["file_id"]]

    # Prevent deleting data after a queued job has referenced it.
    locked = client.delete(
        "/api/v1/files/" + resource["file_id"],
        headers={"X-CSRF-Token": csrf},
    )
    assert locked.status_code == 409

    def enroll(worker_id):
        response = client.post(
            "/api/v1/workers/enroll",
            headers={"Authorization": "Bearer test-worker-enrollment-token-123456"},
            json={"worker_id": worker_id, "display_name": worker_id, "architecture": "x86_64"},
        )
        assert response.status_code == 200
        return response.json()["worker_credential"]

    worker_a = enroll("resource-worker-a")
    worker_b = enroll("resource-worker-b")
    claim = client.post("/api/v1/jobs/claim", headers={"Authorization": "Bearer " + worker_a})
    job = claim.json()["job"]
    assert job["job_id"] == job_id
    assert job["resources"] == [{
        "file_id": resource["file_id"],
        "name": resource["name"],
        "size_bytes": len(content),
        "sha256": resource["sha256"],
    }]

    url = f"/api/v1/jobs/{job_id}/files/{resource['file_id']}"
    denied_wrong_worker = client.get(
        url,
        headers={"Authorization": "Bearer " + worker_b, "X-Job-Lease": job["lease_token"]},
    )
    assert denied_wrong_worker.status_code == 403
    denied_no_lease = client.get(url, headers={"Authorization": "Bearer " + worker_a})
    assert denied_no_lease.status_code == 409

    staged = client.get(
        url,
        headers={"Authorization": "Bearer " + worker_a, "X-Job-Lease": job["lease_token"]},
    )
    assert staged.status_code == 200
    assert staged.content == content
    assert staged.headers["x-content-sha256"] == resource["sha256"]
    assert staged.headers["x-resource-size"] == str(len(content))

    other_upload = client.post(
        "/api/v1/files?name=not-attached.bin",
        headers={"X-CSRF-Token": csrf, "Content-Type": "application/octet-stream"},
        content=b"not attached to this job",
    )
    other_id = other_upload.json()["file_id"]
    not_attached = client.get(
        f"/api/v1/jobs/{job_id}/files/{other_id}",
        headers={"Authorization": "Bearer " + worker_a, "X-Job-Lease": job["lease_token"]},
    )
    assert not_attached.status_code == 403

    completed = client.post(
        f"/api/v1/jobs/{job_id}/complete",
        headers={"Authorization": "Bearer " + worker_a, "X-Job-Lease": job["lease_token"]},
        json={"success": True, "result": {"verified_count": 1}},
    )
    assert completed.status_code == 200
    after_completion = client.get(
        url,
        headers={"Authorization": "Bearer " + worker_a, "X-Job-Lease": job["lease_token"]},
    )
    assert after_completion.status_code == 403
    removed = client.delete(
        "/api/v1/files/" + resource["file_id"],
        headers={"X-CSRF-Token": csrf},
    )
    assert removed.status_code == 200


def test_worker_stages_resource_and_rejects_bad_sha256(monkeypatch, tmp_path):
    import hashlib
    import importlib.util

    worker_path = Path(__file__).resolve().parents[1] / "worker" / "matrixflow_worker.py"
    spec = importlib.util.spec_from_file_location("matrixflow_worker_staging", worker_path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)

    content = b"exact staged content"
    digest = hashlib.sha256(content).hexdigest()

    class FakeResponse:
        def __init__(self, body, expected_digest):
            self._body = body
            self.headers = {
                "X-Content-SHA256": expected_digest,
                "X-Resource-Size": str(len(body)),
            }

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, size):
            chunk, self._body = self._body[:size], self._body[size:]
            return chunk

    monkeypatch.setattr(
        worker.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: FakeResponse(content, digest),
    )
    metadata = {
        "file_id": "resource-test-id",
        "name": "input.bin",
        "size_bytes": len(content),
        "sha256": digest,
    }
    target = tmp_path / "resource-test-id"
    staged = worker.stage_job_resource(
        "https://controller.example",
        "worker-secret",
        "job-test-id",
        "lease-secret",
        metadata,
        target,
    )
    assert target.read_bytes() == content
    assert staged["sha256"] == digest
    assert staged["size_bytes"] == len(content)

    monkeypatch.setattr(
        worker.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: FakeResponse(b"X" * len(content), digest),
    )
    bad_target = tmp_path / "tampered-resource"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        worker.stage_job_resource(
            "https://controller.example",
            "worker-secret",
            "job-test-id",
            "lease-secret",
            metadata,
            bad_target,
        )
    assert not bad_target.exists()
    assert not bad_target.with_suffix(".partial").exists()


def test_shared_files_reject_path_names_and_empty_content(client):
    login = client.post("/api/v1/auth/login", json={"password": "test-operator-password"})
    csrf = login.json()["csrf_token"]
    headers = {"X-CSRF-Token": csrf, "Content-Type": "application/octet-stream"}
    assert client.post("/api/v1/files?name=..%2Fsecret", headers=headers, content=b"x").status_code == 422
    assert client.post("/api/v1/files?name=empty", headers=headers, content=b"").status_code == 422


def test_network_status_requires_operator_and_reports_disabled_mux(client):
    assert client.get("/api/v1/network/status").status_code == 401
    login = client.post("/api/v1/auth/login", json={"password": "test-operator-password"})
    assert login.status_code == 200
    status = client.get("/api/v1/network/status")
    assert status.status_code == 200
    data = status.json()
    assert data["mux_enabled"] is False
    assert data["listener_state"] == "DISABLED"
    assert data["tls_minimum_version"] == "TLSv1.3"
    assert data["connected_workers"] == []
    assert data["connected_count"] == 0
    assert data["peer_route_bytes_source_to_target"] == 0
    assert data["peer_route_bytes_target_to_source"] == 0
    assert data["peer_routes_completed"] == 0
    assert data["peer_routes_failed"] == 0



def test_controller_lease_api_persists_and_fences_standby(client):
    headers = {"Authorization": "Bearer test-controller-token-12345678901234567890"}
    denied = client.post("/api/v1/controller/lease/acquire", json={"owner": "primary"})
    assert denied.status_code == 401

    acquired = client.post(
        "/api/v1/controller/lease/acquire", headers=headers, json={"owner": "primary"}
    )
    assert acquired.status_code == 200
    first = acquired.json()
    assert first["generation"] == 1

    standby = client.post(
        "/api/v1/controller/lease/acquire", headers=headers, json={"owner": "standby"}
    )
    assert standby.status_code == 409

    renewed = client.post(
        "/api/v1/controller/lease/renew", headers=headers,
        json={"owner": "primary", "generation": first["generation"]},
    )
    assert renewed.status_code == 200
    assert renewed.json()["generation"] == first["generation"]

    released = client.post(
        "/api/v1/controller/lease/release", headers=headers,
        json={"owner": "primary", "generation": first["generation"]},
    )
    assert released.status_code == 200

    promoted = client.post(
        "/api/v1/controller/lease/acquire", headers=headers, json={"owner": "standby"}
    )
    assert promoted.status_code == 200
    assert promoted.json()["generation"] == first["generation"] + 1

    stale_renewal = client.post(
        "/api/v1/controller/lease/renew", headers=headers,
        json={"owner": "primary", "generation": first["generation"]},
    )
    assert stale_renewal.status_code == 409


def test_controller_lease_api_rejects_missing_generation(client):
    headers = {"Authorization": "Bearer test-controller-token-12345678901234567890"}
    response = client.post(
        "/api/v1/controller/lease/renew", headers=headers, json={"owner": "primary"}
    )
    assert response.status_code == 422


def test_worker_claim_recovers_expired_job_in_same_poll(client):
    login = client.post("/api/v1/auth/login", json={"password": "test-operator-password"})
    csrf = login.json()["csrf_token"]
    created = client.post(
        "/api/v1/jobs",
        headers={"X-CSRF-Token": csrf},
        json={"job_type": "matrixflow.sha256", "payload": {"data": "recover me"}, "max_attempts": 3},
    )
    job_id = created.json()["job"]["job_id"]

    enrolled = client.post(
        "/api/v1/workers/enroll",
        headers={"Authorization": "Bearer test-worker-enrollment-token-123456"},
        json={"worker_id": "worker-expiry-recovery", "display_name": "Expiry recovery", "architecture": "x86_64"},
    )
    credential = enrolled.json()["worker_credential"]
    first = client.post("/api/v1/jobs/claim", headers={"Authorization": "Bearer " + credential})
    assert first.status_code == 200
    assert first.json()["job"]["job_id"] == job_id
    assert first.json()["job"]["attempts"] == 1

    sessions = sessionmaker(bind=client.app.state.engine, autoflush=False, autocommit=False)
    with sessions.begin() as db:
        row = db.get(Job, job_id)
        row.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)

    second = client.post("/api/v1/jobs/claim", headers={"Authorization": "Bearer " + credential})
    assert second.status_code == 200
    recovered = second.json()["job"]
    assert recovered["job_id"] == job_id
    assert recovered["status"] == "RUNNING"
    assert recovered["attempts"] == 2
    assert recovered["assigned_worker_id"] == "worker-expiry-recovery"



def test_controller_failover_fences_old_worker_and_requeues_job(client):
    operator = client.post(
        "/api/v1/auth/login", json={"password": "test-operator-password"}
    )
    csrf = operator.json()["csrf_token"]
    created = client.post(
        "/api/v1/jobs",
        headers={"X-CSRF-Token": csrf},
        json={
            "job_type": "matrixflow.sha256",
            "payload": {"data": "failover-integrated-queue"},
            "max_attempts": 3,
        },
    )
    assert created.status_code == 200
    job_id = created.json()["job"]["job_id"]

    enrollment = client.post(
        "/api/v1/workers/enroll",
        headers={"Authorization": "Bearer test-worker-enrollment-token-123456"},
        json={
            "worker_id": "worker-failover-queue",
            "display_name": "Failover queue worker",
            "architecture": "x86_64",
        },
    )
    worker_token = enrollment.json()["worker_credential"]
    controller_headers = {
        "Authorization": "Bearer test-controller-token-12345678901234567890"
    }

    primary = client.post(
        "/api/v1/controller/lease/acquire",
        headers=controller_headers,
        json={"owner": "controller-primary"},
    )
    assert primary.status_code == 200
    generation_one = primary.json()["generation"]

    first_claim = client.post(
        "/api/v1/jobs/claim",
        headers={"Authorization": "Bearer " + worker_token},
    )
    first_job = first_claim.json()["job"]
    assert first_job["job_id"] == job_id
    assert first_job["controller_generation"] == generation_one

    released = client.post(
        "/api/v1/controller/lease/release",
        headers=controller_headers,
        json={"owner": "controller-primary", "generation": generation_one},
    )
    assert released.status_code == 200
    standby = client.post(
        "/api/v1/controller/lease/acquire",
        headers=controller_headers,
        json={"owner": "controller-standby"},
    )
    assert standby.status_code == 200
    generation_two = standby.json()["generation"]
    assert generation_two == generation_one + 1

    stale_completion = client.post(
        f"/api/v1/jobs/{job_id}/complete",
        headers={
            "Authorization": "Bearer " + worker_token,
            "X-Job-Lease": first_job["lease_token"],
        },
        json={"success": True, "result": {"should_not_commit": True}},
    )
    assert stale_completion.status_code == 409

    replacement_claim = client.post(
        "/api/v1/jobs/claim",
        headers={"Authorization": "Bearer " + worker_token},
    )
    replacement_job = replacement_claim.json()["job"]
    assert replacement_job["job_id"] == job_id
    assert replacement_job["attempts"] == 2
    assert replacement_job["controller_generation"] == generation_two
    assert replacement_job["lease_token"] != first_job["lease_token"]

    accepted = client.post(
        f"/api/v1/jobs/{job_id}/complete",
        headers={
            "Authorization": "Bearer " + worker_token,
            "X-Job-Lease": replacement_job["lease_token"],
        },
        json={"success": True, "result": {"committed_generation": generation_two}},
    )
    assert accepted.status_code == 200
    assert accepted.json()["status"] == "SUCCEEDED"
    visible = client.get("/api/v1/jobs").json()["jobs"]
    saved = next(item for item in visible if item["job_id"] == job_id)
    assert saved["controller_generation"] == generation_two
    assert saved["result"]["committed_generation"] == generation_two
