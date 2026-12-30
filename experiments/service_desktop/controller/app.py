import hashlib
import hmac
import http.client
import json
import uuid
import os
import secrets
import threading
import tempfile
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, sessionmaker
from starlette.middleware.sessions import SessionMiddleware

from database import Base, make_engine
from models import ControllerLease, Job, ResourceFile, Worker
from runner_lease import ControllerLeaseManager, SQLAlchemyLeaseStore
from github_oidc import GitHubOIDCError, validate_github_actions_token


class LoginPayload(BaseModel):
    password: str = Field(min_length=1, max_length=512)


class WorkerEnrollment(BaseModel):
    worker_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
    display_name: str = Field(min_length=1, max_length=160)
    architecture: Literal["x86_64", "aarch64"]
    capabilities: dict = Field(default_factory=dict)


class WorkerHeartbeat(BaseModel):
    capabilities: dict = Field(default_factory=dict)
    telemetry: dict = Field(default_factory=dict)
    daemon_version: str = Field(default="0.2.0", max_length=32)


class JobCreate(BaseModel):
    job_type: Literal["matrixflow.sha256", "matrixflow.cpu_primes", "matrixflow.fp4_truth_table", "matrixflow.fp4_shard", "matrixflow.resource_verify", "system.inventory"]
    payload: dict = Field(default_factory=dict)
    resource_file_ids: list[str] = Field(default_factory=list, max_length=20)
    max_attempts: int = Field(default=3, ge=1, le=10)



class FP4BatchCreate(BaseModel):
    total_count: int = Field(ge=1, le=16_777_216)
    shard_count: int = Field(default=4, ge=1, le=64)
    seed: int = Field(default=1, ge=0, le=0xFFFFFFFF)
    repetitions: int = Field(default=1, ge=1, le=64)
    mode: Literal["alu4", "lut2"] = "alu4"
    max_attempts: int = Field(default=3, ge=1, le=10)


class AIChatRequest(BaseModel):
    model: str = Field(min_length=1, max_length=160)
    messages: list[dict] = Field(min_length=1, max_length=32)
    worker_id: str | None = Field(default=None, max_length=96)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=4096)

class NetworkProbeCreate(BaseModel):
    source_worker_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
    target_worker_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
    byte_count: int = Field(default=262144, ge=1, le=1_048_576)
    seed: int = Field(default=1, ge=0, le=0xFFFFFFFF)


class NetworkMeshProbeCreate(BaseModel):
    worker_ids: list[str] = Field(min_length=2, max_length=9)
    byte_count: int = Field(default=262144, ge=1, le=1_048_576)
    seed: int = Field(default=1, ge=0, le=0xFFFFFFFF)


class JobComplete(BaseModel):
    success: bool
    result: dict = Field(default_factory=dict)
    error: str | None = Field(default=None, max_length=1000)


class ControllerLeaseRequest(BaseModel):
    owner: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    generation: int | None = Field(default=None, ge=1)


def _credential_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def create_app(
    *,
    database_url: str | None = None,
    admin_password: str | None = None,
    session_secret: str | None = None,
    enrollment_token: str | None = None,
    controller_token: str | None = None,
    cookie_secure: bool | None = None,
    create_schema: bool = False,
    storage_root: str | None = None,
) -> FastAPI:
    password = admin_password if admin_password is not None else os.getenv("MATRIXFLOW_ADMIN_PASSWORD", "")
    secret = session_secret if session_secret is not None else os.getenv("MATRIXFLOW_SESSION_SECRET", "")
    enroll_secret = enrollment_token if enrollment_token is not None else os.getenv("MATRIXFLOW_WORKER_ENROLLMENT_TOKEN", "")
    control_secret = controller_token if controller_token is not None else os.getenv("MATRIXFLOW_CONTROLLER_TOKEN", "")
    secure_cookie = cookie_secure if cookie_secure is not None else os.getenv("MATRIXFLOW_COOKIE_SECURE", "true").lower() == "true"

    if not secret or len(secret) < 32:
        raise RuntimeError("MATRIXFLOW_SESSION_SECRET must contain at least 32 characters")
    if not password:
        raise RuntimeError("MATRIXFLOW_ADMIN_PASSWORD must be configured")
    if not enroll_secret or len(enroll_secret) < 24:
        raise RuntimeError("MATRIXFLOW_WORKER_ENROLLMENT_TOKEN must contain at least 24 characters")

    engine = make_engine(database_url)
    local_session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    if create_schema:
        Base.metadata.create_all(engine)

    def db_session():
        db = local_session()
        try:
            yield db
        finally:
            db.close()

    app = FastAPI(title="MatrixFlow Service Desktop API", version="0.2.0")
    app.add_middleware(
        SessionMiddleware,
        secret_key=secret,
        session_cookie="matrixflow_operator",
        same_site="strict",
        https_only=secure_cookie,
        max_age=8 * 60 * 60,
    )
    app.state.engine = engine
    app.state.resource_root = Path(storage_root or os.getenv('MATRIXFLOW_STORAGE_ROOT', './data')) / 'files'
    app.state.resource_root.mkdir(parents=True, exist_ok=True)
    app.state.resource_lock = threading.Lock()

    app.state.mux_bridge = None
    app.state.model_route_cursor = 0
    app.state.model_route_lock = threading.Lock()

    @app.on_event("startup")
    def start_mux_bridge():
        if os.getenv("MATRIXFLOW_MUX_ENABLED", "false").lower() != "true":
            return
        from mux_bridge import MuxBridgeServer
        certfile = os.getenv("MATRIXFLOW_MUX_CERT", "/run/matrixflow/mux/server.crt")
        keyfile = os.getenv("MATRIXFLOW_MUX_KEY", "/run/matrixflow/mux/server.key")
        bridge = MuxBridgeServer(
            os.getenv("MATRIXFLOW_MUX_BIND", "0.0.0.0"),
            int(os.getenv("MATRIXFLOW_MUX_PORT", "9445")),
            certfile, keyfile, local_session,
            api_host="127.0.0.1", api_port=8000, enrollment_token=enroll_secret,
        ).start()
        app.state.mux_bridge = bridge

    @app.on_event("shutdown")
    def stop_mux_bridge():
        bridge = app.state.mux_bridge
        if bridge is not None:
            bridge.close()


    def operator_session(request: Request, x_csrf_token: str | None = Header(default=None)):
        if request.session.get("operator") is not True:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="operator login required")
        expected = request.session.get("csrf")
        if not expected or not x_csrf_token or not hmac.compare_digest(expected, x_csrf_token):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="CSRF validation failed")
        return True

    def require_operator(request: Request):
        if request.session.get("operator") is not True:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="operator login required")
        return True

    def require_controller_token(authorization: str | None):
        if not control_secret or len(control_secret) < 32:
            raise HTTPException(status_code=503, detail="controller lease API is not configured")
        expected = "Bearer " + control_secret
        if not authorization or not hmac.compare_digest(authorization, expected):
            raise HTTPException(status_code=401, detail="controller authentication required")

    def controller_lease_manager():
        try:
            ttl = float(os.getenv("MATRIXFLOW_CONTROLLER_LEASE_TTL_SECONDS", "45"))
            return ControllerLeaseManager(SQLAlchemyLeaseStore(local_session), ttl_seconds=ttl)
        except Exception as exc:
            raise HTTPException(status_code=503, detail="controller lease storage is unavailable: " + str(exc))

    @app.post("/api/v1/controller/lease/acquire")
    def acquire_controller_lease(
        payload: ControllerLeaseRequest,
        authorization: str | None = Header(default=None),
    ):
        require_controller_token(authorization)
        lease = controller_lease_manager().acquire(payload.owner, datetime.now(timezone.utc).timestamp())
        if lease is None:
            raise HTTPException(status_code=409, detail="another controller holds the active lease")
        return {"acquired": True, "owner": lease.owner, "generation": lease.generation,
                "expires_at": lease.expires_at}

    @app.post("/api/v1/controller/lease/renew")
    def renew_controller_lease(
        payload: ControllerLeaseRequest,
        authorization: str | None = Header(default=None),
    ):
        require_controller_token(authorization)
        if payload.generation is None:
            raise HTTPException(status_code=422, detail="generation is required for renewal")
        lease = controller_lease_manager().renew(
            payload.owner, payload.generation, datetime.now(timezone.utc).timestamp()
        )
        if lease is None:
            raise HTTPException(status_code=409, detail="controller lease is expired, stale or owned by another controller")
        return {"renewed": True, "owner": lease.owner, "generation": lease.generation,
                "expires_at": lease.expires_at}

    @app.post("/api/v1/controller/lease/release")
    def release_controller_lease(
        payload: ControllerLeaseRequest,
        authorization: str | None = Header(default=None),
    ):
        require_controller_token(authorization)
        if payload.generation is None:
            raise HTTPException(status_code=422, detail="generation is required for release")
        released = controller_lease_manager().release(
            payload.owner, payload.generation, datetime.now(timezone.utc).timestamp()
        )
        if not released:
            raise HTTPException(status_code=409, detail="controller lease is not owned by this generation")
        return {"released": True, "owner": payload.owner, "generation": payload.generation}

    @app.get("/api/v1/controller/lease")
    def read_controller_lease(authorization: str | None = Header(default=None)):
        require_controller_token(authorization)
        lease = controller_lease_manager().store.read()
        return {"owner": lease.owner, "generation": lease.generation, "expires_at": lease.expires_at,
                "active": bool(lease.owner and lease.expires_at > datetime.now(timezone.utc).timestamp())}

    @app.get("/healthz")
    def health():
        return {"status": "ok", "service": "matrixflow-service-desktop-controller", "api_version": "0.2.0"}

    @app.get("/api/v1/session")
    def session_state(request: Request):
        authenticated = request.session.get("operator") is True
        csrf = request.session.get("csrf") if authenticated else None
        return {"authenticated": authenticated, "csrf_token": csrf}

    @app.post("/api/v1/auth/login")
    def login(payload: LoginPayload, request: Request):
        if not hmac.compare_digest(payload.password, password):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid credentials")
        request.session.clear()
        csrf = secrets.token_urlsafe(32)
        request.session.update({"operator": True, "csrf": csrf})
        return {"authenticated": True, "csrf_token": csrf}

    @app.post("/api/v1/auth/logout")
    def logout(request: Request, _operator=Depends(operator_session)):
        request.session.clear()
        return {"authenticated": False}


    # Controller-owned shared files. Metadata lives in PostgreSQL; bytes live
    # under the persistent MATRIXFLOW_STORAGE_ROOT volume.
    @app.get("/api/v1/files")
    def list_shared_files(_operator=Depends(require_operator), db: Session = Depends(db_session)):
        rows = db.scalars(select(ResourceFile).order_by(ResourceFile.created_at.desc()).limit(500)).all()
        used = db.query(ResourceFile).with_entities(func.coalesce(func.sum(ResourceFile.size_bytes), 0)).scalar()
        return {"files": [file_view(row) for row in rows], "used_bytes": int(used or 0),
                "quota_bytes": 1_073_741_824, "max_file_bytes": 67_108_864}

    def file_view(row: ResourceFile):
        return {"file_id": row.file_id, "name": row.name, "size_bytes": row.size_bytes,
                "sha256": row.sha256, "created_at": row.created_at.isoformat()}

    @app.post("/api/v1/files", status_code=201)
    async def upload_shared_file(
        request: Request,
        name: str,
        _operator=Depends(operator_session),
        db: Session = Depends(db_session),
    ):
        if (not name or len(name) > 255 or name in (".", "..") or Path(name).name != name
                or "/" in name or "\\" in name or any(ord(ch) < 32 or ord(ch) == 127 for ch in name)):
            raise HTTPException(status_code=422, detail="invalid file name")
        declared = request.headers.get("content-length")
        if declared:
            try:
                if int(declared) > 67_108_864:
                    raise HTTPException(status_code=413, detail="file exceeds 64 MiB limit")
            except ValueError:
                raise HTTPException(status_code=400, detail="invalid Content-Length")
        root = app.state.resource_root
        root.mkdir(parents=True, exist_ok=True)
        temp_path = None
        digest = hashlib.sha256()
        size = 0
        with app.state.resource_lock:
            used = db.query(__import__("sqlalchemy").func.coalesce(__import__("sqlalchemy").func.sum(ResourceFile.size_bytes), 0)).scalar()
            if int(used or 0) >= 1_073_741_824:
                raise HTTPException(status_code=413, detail="shared storage quota reached")
            try:
                with tempfile.NamedTemporaryFile(mode="wb", dir=root, prefix=".upload-", delete=False) as handle:
                    temp_path = Path(handle.name)
                    async for chunk in request.stream():
                        size += len(chunk)
                        if size > 67_108_864:
                            raise HTTPException(status_code=413, detail="file exceeds 64 MiB limit")
                        if int(used or 0) + size > 1_073_741_824:
                            raise HTTPException(status_code=413, detail="shared storage quota exceeded")
                        digest.update(chunk)
                        handle.write(chunk)
                if size == 0:
                    raise HTTPException(status_code=422, detail="empty files are not accepted")
                file_id = str(uuid.uuid4())
                storage_key = uuid.uuid4().hex
                final_path = root / storage_key
                os.replace(temp_path, final_path)
                row = ResourceFile(file_id=file_id, name=name, size_bytes=size,
                                   sha256=digest.hexdigest(), storage_key=storage_key,
                                   created_at=datetime.now(timezone.utc))
                db.add(row)
                try:
                    db.commit()
                except Exception:
                    db.rollback()
                    final_path.unlink(missing_ok=True)
                    raise
                return file_view(row)
            except Exception:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
                raise

    @app.get("/api/v1/files/{file_id}")
    def download_shared_file(file_id: str, _operator=Depends(require_operator), db: Session = Depends(db_session)):
        row = db.get(ResourceFile, file_id)
        if row is None:
            raise HTTPException(status_code=404, detail="file not found")
        path = app.state.resource_root / row.storage_key
        if not path.is_file():
            raise HTTPException(status_code=410, detail="file content is unavailable")
        return FileResponse(path, media_type="application/octet-stream", filename=row.name,
                            headers={"X-Content-SHA256": row.sha256})

    @app.delete("/api/v1/files/{file_id}")
    def delete_shared_file(file_id: str, _operator=Depends(operator_session), db: Session = Depends(db_session)):
        row = db.get(ResourceFile, file_id)
        if row is None:
            raise HTTPException(status_code=404, detail="file not found")
        active_jobs = db.scalars(select(Job).where(Job.status.in_(["PENDING", "RUNNING"]))).all()
        if any(file_id in (job.resource_file_ids or []) for job in active_jobs):
            raise HTTPException(status_code=409, detail="file is attached to a pending or running job")
        path = app.state.resource_root / row.storage_key
        db.delete(row)
        db.commit()
        path.unlink(missing_ok=True)
        return {"deleted": True, "file_id": file_id}

    @app.get("/api/v1/network/status")
    def network_status(_operator=Depends(require_operator)):
        bridge = app.state.mux_bridge
        if bridge is None:
            return {
                "mux_enabled": False,
                "listener_state": "DISABLED",
                "transport": "MatrixFlow Mux over TLS",
                "tls_minimum_version": "TLSv1.3",
                "negotiated_tls_versions": [],
                "listener_port": None,
                "connected_workers": [],
                "connected_count": 0,
                "max_concurrent_open_streams_per_session": 64,
                "controller_routes": ["service_desktop_api"],
                "worker_services": ["ollama_api"],
                "routing_mode": "controller-relayed",
                "peer_route_services": ["matrixflow_echo", "ollama_api"],
                "active_peer_routes": 0,
                "peer_routes_opened": 0,
                "peer_routes_completed": 0,
                "peer_routes_failed": 0,
                "peer_route_bytes_source_to_target": 0,
                "peer_route_bytes_target_to_source": 0,
                "peer_route_last_duration_seconds": 0.0,
                "max_concurrent_peer_routes": 128,
                "max_peer_routes_per_source": 16,
            }
        return bridge.status()

    @app.get("/api/v1/workers")
    def list_workers(
        _operator=Depends(require_operator),
        db: Session = Depends(db_session),
    ):
        now = datetime.now(timezone.utc)
        rows = db.scalars(select(Worker).order_by(Worker.worker_id)).all()
        workers = []
        for row in rows:
            seen = row.last_seen_at
            if seen.tzinfo is None:
                seen = seen.replace(tzinfo=timezone.utc)
            age = max(0.0, (now - seen).total_seconds())
            state = "ONLINE" if row.state == "ONLINE" and age <= 90 else ("STALE" if row.state == "ONLINE" else row.state)
            workers.append({
                "worker_id": row.worker_id,
                "display_name": row.display_name,
                "architecture": row.architecture,
                "state": state,
                "mux_connected": bool(app.state.mux_bridge and app.state.mux_bridge.has_worker(row.worker_id)),
                "capabilities": row.capabilities,
                "telemetry": row.telemetry or {},
                "daemon_version": row.daemon_version,
                "heartbeat_age_seconds": round(age, 1),
                "registered_at": row.registered_at.isoformat(),
                "last_seen_at": row.last_seen_at.isoformat(),
            })
        return {"workers": workers}

    @app.post("/api/v1/workers/enroll")
    def enroll_worker(
        payload: WorkerEnrollment,
        authorization: str | None = Header(default=None),
        db: Session = Depends(db_session),
    ):
        supplied = authorization.removeprefix("Bearer ").strip() if authorization else ""
        authorized = bool(supplied) and hmac.compare_digest(supplied, enroll_secret)
        if not authorized and os.getenv("MATRIXFLOW_GITHUB_OIDC_ENABLED", "false").lower() == "true":
            try:
                validate_github_actions_token(supplied, payload.worker_id)
                authorized = True
            except GitHubOIDCError:
                authorized = False
        if not authorized:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid enrollment credential")
        if len(payload.capabilities) > 64:
            raise HTTPException(status_code=422, detail="too many capability fields")
        now = datetime.now(timezone.utc)
        row = db.get(Worker, payload.worker_id)
        worker_credential = secrets.token_urlsafe(48)
        if row is None:
            row = Worker(
                worker_id=payload.worker_id,
                display_name=payload.display_name,
                architecture=payload.architecture,
                capabilities=payload.capabilities,
                telemetry={},
                daemon_version="enrolled",
                state="ENROLLED",
                registered_at=now,
                last_seen_at=now,
                worker_token_hash=_credential_hash(worker_credential),
            )
            db.add(row)
        else:
            row.display_name = payload.display_name
            row.architecture = payload.architecture
            row.capabilities = payload.capabilities
            row.state = "ENROLLED"
            row.last_seen_at = now
            row.worker_token_hash = _credential_hash(worker_credential)
        db.commit()
        return {
            "registered": True,
            "worker_id": row.worker_id,
            "state": row.state,
            "worker_credential": worker_credential,
            "credential_notice": "Store securely; this credential is shown only once. Re-enrollment rotates it.",
        }

    @app.post("/api/v1/workers/heartbeat")
    def worker_heartbeat(
        payload: WorkerHeartbeat,
        authorization: str | None = Header(default=None),
        db: Session = Depends(db_session),
    ):
        supplied = authorization.removeprefix("Bearer ").strip() if authorization else ""
        if not supplied:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="worker credential required")
        row = db.scalars(select(Worker).where(Worker.worker_token_hash == _credential_hash(supplied))).first()
        if row is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid worker credential")
        if len(payload.capabilities) > 64 or len(payload.telemetry) > 64:
            raise HTTPException(status_code=422, detail="telemetry payload too large")
        row.capabilities = payload.capabilities
        row.telemetry = payload.telemetry
        row.daemon_version = payload.daemon_version
        row.state = "ONLINE"
        row.last_seen_at = datetime.now(timezone.utc)
        db.commit()
        return {"accepted": True, "worker_id": row.worker_id, "state": row.state, "heartbeat_interval_seconds": 20}

    @app.get("/api/v1/metrics/summary")
    def metrics_summary(_operator=Depends(require_operator), db: Session = Depends(db_session)):
        rows = db.scalars(select(Worker)).all()
        now = datetime.now(timezone.utc)
        online = 0
        cpu_total = 0
        ram_total = 0
        for row in rows:
            seen = row.last_seen_at
            if seen.tzinfo is None:
                seen = seen.replace(tzinfo=timezone.utc)
            if row.worker_token_hash and (now - seen).total_seconds() <= 90:
                online += 1
                cpu_total += int((row.telemetry or {}).get("cpu_count", 0) or 0)
                ram_total += int((row.telemetry or {}).get("ram_total_mb", 0) or 0)
        return {"registered_workers": len(rows), "online_workers": online, "reported_cpu_count": cpu_total, "reported_ram_total_mb": ram_total, "sampled_at": now.isoformat()}


    @app.get("/api/v1/models")
    def list_models(_operator=Depends(require_operator), db: Session = Depends(db_session)):
        now = datetime.now(timezone.utc)
        bridge = app.state.mux_bridge
        inventory = []
        rows = db.scalars(select(Worker).order_by(Worker.worker_id)).all()
        for row in rows:
            seen = row.last_seen_at
            if seen.tzinfo is None:
                seen = seen.replace(tzinfo=timezone.utc)
            age = max(0.0, (now - seen).total_seconds())
            online = row.state == "ONLINE" and age <= 90
            ollama = ((row.telemetry or {}).get("services") or {}).get("ollama", {})
            if not isinstance(ollama, dict):
                continue
            mux_connected = bool(bridge and bridge.has_worker(row.worker_id))
            for model in ollama.get("models", [])[:100]:
                if not isinstance(model, dict) or not model.get("name"):
                    continue
                inventory.append({
                    "model": str(model["name"])[:160],
                    "worker_id": row.worker_id,
                    "size_bytes": int(model.get("size_bytes", 0) or 0),
                    "worker_state": "ONLINE" if online else "STALE" if row.state == "ONLINE" else row.state,
                    "ollama_state": ollama.get("state", "UNKNOWN") if online else "UNKNOWN",
                    "available": bool(online and mux_connected and ollama.get("state") == "RUNNING"),
                    "mux_connected": mux_connected,
                    "heartbeat_age_seconds": round(age, 1),
                })
        return {"models": inventory}

    @app.post("/api/v1/ai/chat/completions")
    def ai_chat_completion(payload: AIChatRequest, _operator=Depends(operator_session), db: Session = Depends(db_session)):
        bridge = app.state.mux_bridge
        if bridge is None:
            raise HTTPException(status_code=503, detail="Authenticated MatrixFlow Mux is not enabled")
        if len(json.dumps(payload.model_dump(), separators=(",", ":"))) > 131072:
            raise HTTPException(status_code=413, detail="AI request exceeds 128 KiB")
        for message in payload.messages:
            if message.get("role") not in ("system", "user", "assistant") or not isinstance(message.get("content"), str):
                raise HTTPException(status_code=422, detail="messages must contain role and text content")
            if len(message["content"]) > 32768:
                raise HTTPException(status_code=422, detail="individual message exceeds 32 KiB")
        now = datetime.now(timezone.utc)
        rows = db.scalars(select(Worker).where(Worker.state == "ONLINE").order_by(Worker.worker_id)).all()
        candidates = []
        for row in rows:
            seen = row.last_seen_at
            if seen.tzinfo is None:
                seen = seen.replace(tzinfo=timezone.utc)
            if (now - seen).total_seconds() > 90:
                continue
            if payload.worker_id and row.worker_id != payload.worker_id:
                continue
            ollama = ((row.telemetry or {}).get("services") or {}).get("ollama", {})
            names = [str(item.get("name", "")) for item in ollama.get("models", []) if isinstance(item, dict)]
            if ollama.get("state") == "RUNNING" and payload.model in names and bridge.has_worker(row.worker_id):
                candidates.append(row)
        if not candidates:
            raise HTTPException(status_code=503, detail="No online worker has this model available over MatrixFlow Mux")
        candidates.sort(key=lambda row: row.worker_id)
        with app.state.model_route_lock:
            selected_index = app.state.model_route_cursor % len(candidates)
            app.state.model_route_cursor += 1
        worker = candidates[selected_index]
        stream = None
        connection = None
        try:
            stream = bridge.open_worker_service(worker.worker_id, {"kind": "ollama_api", "version": 1}, timeout=10)
            stream.settimeout(120)

            class MuxHTTPConnection(http.client.HTTPConnection):
                def connect(self):
                    self.sock = stream

            connection = MuxHTTPConnection("ollama-worker", timeout=120)
            body = json.dumps({
                "model": payload.model,
                "messages": payload.messages,
                "temperature": payload.temperature,
                "max_tokens": payload.max_tokens,
                "stream": False,
            }, separators=(",", ":"))
            connection.request(
                "POST", "/v1/chat/completions", body=body,
                headers={"Content-Type": "application/json", "Connection": "close"},
            )
            response = connection.getresponse()
            raw = response.read(8 * 1024 * 1024 + 1)
            if len(raw) > 8 * 1024 * 1024:
                raise HTTPException(status_code=502, detail="Model response exceeds 8 MiB")
            if response.status < 200 or response.status >= 300:
                raise HTTPException(status_code=502, detail="Worker Ollama returned HTTP " + str(response.status))
            result = json.loads(raw.decode("utf-8"))
            result["matrixflow_worker_id"] = worker.worker_id
            return result
        except HTTPException:
            raise
        except (OSError, http.client.HTTPException, ValueError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=502, detail="Worker model request failed: " + type(exc).__name__) from exc
        finally:
            if connection is not None:
                connection.close()
            elif stream is not None:
                stream.close()

    @app.get("/api/v1/services")
    def list_services(_operator=Depends(require_operator), db: Session = Depends(db_session)):
        now = datetime.now(timezone.utc)
        rows = db.scalars(select(Worker).order_by(Worker.worker_id)).all()
        services = []
        for row in rows:
            seen = row.last_seen_at
            if seen.tzinfo is None:
                seen = seen.replace(tzinfo=timezone.utc)
            age = max(0.0, (now - seen).total_seconds())
            worker_online = row.state == "ONLINE" and age <= 90
            reported = (row.telemetry or {}).get("services", {})
            fp4_ready = (row.capabilities or {}).get("native_fp4_fabric") is True
            services.append({
                "service_id": "native_fp4_fabric",
                "worker_id": row.worker_id,
                "worker_state": "ONLINE" if worker_online else ("STALE" if row.state == "ONLINE" else row.state),
                "state": "READY" if worker_online and fp4_ready else "NOT_INSTALLED" if worker_online else "UNKNOWN",
                "model_count": 0,
                "models": [],
                "heartbeat_age_seconds": round(age, 1),
            })
            for service_id, details in reported.items():
                if not isinstance(details, dict):
                    continue
                services.append({
                    "service_id": str(service_id)[:64],
                    "worker_id": row.worker_id,
                    "worker_state": "ONLINE" if worker_online else ("STALE" if row.state == "ONLINE" else row.state),
                    "state": details.get("state", "UNKNOWN") if worker_online else "UNKNOWN",
                    "model_count": int(details.get("model_count", 0) or 0),
                    "models": details.get("models", [])[:100] if isinstance(details.get("models", []), list) else [],
                    "heartbeat_age_seconds": round(age, 1),
                })
        return {"services": services}


    def resolve_worker(authorization: str | None, db: Session):
        supplied = authorization.removeprefix("Bearer ").strip() if authorization else ""
        if not supplied:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="worker credential required")
        worker = db.scalars(select(Worker).where(Worker.worker_token_hash == _credential_hash(supplied))).first()
        if worker is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid worker credential")
        return worker

    def current_controller_generation(db: Session, now: datetime) -> int | None:
        """Lock and validate the active controller epoch for worker queue writes."""
        # PostgreSQL FOR SHARE allows worker requests to validate concurrently,
        # while a controller UPDATE/CAS takeover must wait for them to finish.
        row = db.execute(
            select(ControllerLease)
            .where(ControllerLease.lease_id == 1)
            .with_for_update(read=True)
        ).scalar_one_or_none()
        # Databases not yet using controller election retain legacy local mode.
        if row is None or row.generation == 0:
            return None
        if not row.owner or row.expires_at <= now.timestamp():
            raise HTTPException(
                status_code=503,
                detail="MatrixFlow controller lease is not active; worker queue is paused",
            )
        return row.generation


    def job_view(job: Job):
        return {
            "job_id": job.job_id,
            "job_type": job.job_type,
            "payload": job.payload,
            "resource_file_ids": list(job.resource_file_ids or []),
            "requested_worker_id": job.requested_worker_id,
            "status": job.status,
            "assigned_worker_id": job.assigned_worker_id,
            "result": job.result,
            "error": job.error,
            "attempts": job.attempts,
            "max_attempts": job.max_attempts,
            "controller_generation": job.controller_generation,
            "created_at": job.created_at.isoformat(),
            "claimed_at": job.claimed_at.isoformat() if job.claimed_at else None,
            "completed_at": job.completed_at.isoformat() if job.completed_at else None,
        }

    @app.post("/api/v1/jobs")
    def create_job(payload: JobCreate, _operator=Depends(operator_session), db: Session = Depends(db_session)):
        if len(json.dumps(payload.payload, separators=(",", ":"))) > 65536:
            raise HTTPException(status_code=413, detail="job payload exceeds 64 KiB")
        if len(set(payload.resource_file_ids)) != len(payload.resource_file_ids):
            raise HTTPException(status_code=422, detail="resource_file_ids must be unique")
        if payload.resource_file_ids and payload.job_type != "matrixflow.resource_verify":
            raise HTTPException(status_code=422, detail="only matrixflow.resource_verify accepts shared files")
        if payload.job_type == "matrixflow.resource_verify" and not payload.resource_file_ids:
            raise HTTPException(status_code=422, detail="resource_verify requires at least one shared file")
        if payload.resource_file_ids:
            attached = db.scalars(select(ResourceFile).where(ResourceFile.file_id.in_(payload.resource_file_ids))).all()
            if len(attached) != len(payload.resource_file_ids):
                raise HTTPException(status_code=404, detail="one or more shared files were not found")
        if payload.job_type == "matrixflow.fp4_shard":
            item = payload.payload
            start = item.get("start", 0)
            count = item.get("count")
            seed = item.get("seed", 1)
            repetitions = item.get("repetitions", 1)
            mode = item.get("mode", "alu4")
            if (type(start) is not int or not 0 <= start <= (1 << 64) - 1
                    or type(count) is not int or not 1 <= count <= 1_048_576
                    or start + count > (1 << 64) - 1
                    or type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF
                    or type(repetitions) is not int or not 1 <= repetitions <= 64
                    or mode not in ("alu4", "lut2")
                    or count * repetitions > (1_048_576 if mode == "lut2" else 4_194_304)):
                raise HTTPException(status_code=422, detail="invalid native FP4 shard parameters")
        job = Job(
            job_id=str(uuid.uuid4()),
            job_type=payload.job_type,
            payload=payload.payload,
            resource_file_ids=list(payload.resource_file_ids),
            status="PENDING",
            attempts=0,
            max_attempts=payload.max_attempts,
            created_at=datetime.now(timezone.utc),
        )
        db.add(job)
        db.commit()
        return {"created": True, "job": job_view(job)}


    @app.post("/api/v1/jobs/network-probes", status_code=201)
    def create_network_probe(
        payload: NetworkProbeCreate,
        _operator=Depends(operator_session),
        db: Session = Depends(db_session),
    ):
        if payload.source_worker_id == payload.target_worker_id:
            raise HTTPException(status_code=422, detail="source and target workers must be different")
        bridge = app.state.mux_bridge
        if bridge is None:
            raise HTTPException(status_code=503, detail="MatrixFlow Mux is not enabled")
        now = datetime.now(timezone.utc)
        for worker_id in (payload.source_worker_id, payload.target_worker_id):
            row = db.get(Worker, worker_id)
            if row is None:
                raise HTTPException(status_code=404, detail="source or target worker is not registered")
            seen = row.last_seen_at
            if seen.tzinfo is None:
                seen = seen.replace(tzinfo=timezone.utc)
            if row.state != "ONLINE" or (now - seen).total_seconds() > 90:
                raise HTTPException(status_code=409, detail="source and target workers must have fresh heartbeats")
            if not bridge.has_worker(worker_id):
                raise HTTPException(status_code=409, detail="source and target workers must have live Mux sessions")
            peer_services = (row.capabilities or {}).get("peer_services", [])
            if not isinstance(peer_services, list) or "matrixflow_echo" not in peer_services:
                raise HTTPException(status_code=409, detail="source and target workers must advertise matrixflow_echo capability")

        job = Job(
            job_id=str(uuid.uuid4()),
            job_type="matrixflow.network_probe",
            payload={
                "source_worker_id": payload.source_worker_id,
                "target_worker_id": payload.target_worker_id,
                "byte_count": payload.byte_count,
                "seed": payload.seed,
            },
            resource_file_ids=[],
            requested_worker_id=payload.source_worker_id,
            status="PENDING",
            attempts=0,
            max_attempts=1,
            created_at=now,
        )
        db.add(job)
        db.commit()
        return {"created": True, "job": job_view(job)}

    @app.post("/api/v1/jobs/network-mesh-probes", status_code=201)
    def create_network_mesh_probe(
        payload: NetworkMeshProbeCreate,
        _operator=Depends(operator_session),
        db: Session = Depends(db_session),
    ):
        worker_ids = payload.worker_ids
        if len(worker_ids) != len(set(worker_ids)):
            raise HTTPException(status_code=422, detail="worker_ids must be unique")
        if any(
            not isinstance(worker_id, str)
            or not worker_id
            or len(worker_id) > 96
            or not all(ch.isalnum() or ch in "._-" for ch in worker_id)
            for worker_id in worker_ids
        ):
            raise HTTPException(status_code=422, detail="worker_ids contain an invalid worker identity")

        bridge = app.state.mux_bridge
        if bridge is None:
            raise HTTPException(status_code=503, detail="MatrixFlow Mux is not enabled")
        now = datetime.now(timezone.utc)
        for worker_id in worker_ids:
            row = db.get(Worker, worker_id)
            if row is None:
                raise HTTPException(status_code=404, detail="worker is not registered: " + worker_id)
            seen = row.last_seen_at
            if seen.tzinfo is None:
                seen = seen.replace(tzinfo=timezone.utc)
            if row.state != "ONLINE" or (now - seen).total_seconds() > 90:
                raise HTTPException(status_code=409, detail="worker heartbeat is stale or offline: " + worker_id)
            if not bridge.has_worker(worker_id):
                raise HTTPException(status_code=409, detail="worker has no live Mux session: " + worker_id)
            peer_services = (row.capabilities or {}).get("peer_services", [])
            if not isinstance(peer_services, list) or "matrixflow_echo" not in peer_services:
                raise HTTPException(status_code=409, detail="worker does not advertise matrixflow_echo: " + worker_id)

        mesh_run_id = str(uuid.uuid4())
        jobs = []
        for source_worker_id in worker_ids:
            for target_worker_id in worker_ids:
                if source_worker_id == target_worker_id:
                    continue
                jobs.append(Job(
                    job_id=str(uuid.uuid4()),
                    job_type="matrixflow.network_probe",
                    payload={
                        "mesh_run_id": mesh_run_id,
                        "source_worker_id": source_worker_id,
                        "target_worker_id": target_worker_id,
                        "byte_count": payload.byte_count,
                        "seed": payload.seed,
                    },
                    resource_file_ids=[],
                    requested_worker_id=source_worker_id,
                    status="PENDING",
                    attempts=0,
                    max_attempts=1,
                    created_at=now,
                ))
        db.add_all(jobs)
        db.commit()
        return {
            "created": True,
            "mesh_run_id": mesh_run_id,
            "worker_ids": worker_ids,
            "worker_count": len(worker_ids),
            "directed_route_count": len(jobs),
            "payload_bytes": payload.byte_count,
            "jobs": [job_view(job) for job in jobs],
        }

    @app.get("/api/v1/jobs/network-mesh-probes/{mesh_run_id}")
    def get_network_mesh_probe(
        mesh_run_id: str,
        _operator=Depends(require_operator),
        db: Session = Depends(db_session),
    ):
        try:
            mesh_run_id = str(uuid.UUID(mesh_run_id))
        except (ValueError, TypeError, AttributeError):
            raise HTTPException(status_code=404, detail="network mesh run not found")
        rows = db.scalars(
            select(Job)
            .where(
                Job.job_type == "matrixflow.network_probe",
                Job.payload["mesh_run_id"].as_string() == mesh_run_id,
            )
            .order_by(Job.created_at, Job.job_id)
        ).all()
        if not rows:
            raise HTTPException(status_code=404, detail="network mesh run not found")
        counts = {}
        for row in rows:
            counts[row.status] = counts.get(row.status, 0) + 1
        complete = all(row.status in ("SUCCEEDED", "FAILED") for row in rows)
        routes = [
            {
                "job_id": row.job_id,
                "source_worker_id": (row.payload or {}).get("source_worker_id"),
                "target_worker_id": (row.payload or {}).get("target_worker_id"),
                "status": row.status,
                "result": row.result,
                "error": row.error,
            }
            for row in rows
        ]
        throughputs = [
            float(row.result.get("mib_per_second", 0))
            for row in rows
            if row.status == "SUCCEEDED" and row.result
            and isinstance(row.result.get("mib_per_second", 0), (int, float))
        ]
        return {
            "mesh_run_id": mesh_run_id,
            "worker_count": len({
                (row.payload or {}).get("source_worker_id") for row in rows
            }),
            "directed_route_count": len(rows),
            "status_counts": counts,
            "complete": complete,
            "successful_routes": counts.get("SUCCEEDED", 0),
            "failed_routes": counts.get("FAILED", 0),
            "average_mib_per_second": round(sum(throughputs) / len(throughputs), 3) if throughputs else None,
            "routes": routes,
        }

    @app.post("/api/v1/jobs/fp4-batches")
    def create_fp4_batch(payload: FP4BatchCreate, _operator=Depends(operator_session), db: Session = Depends(db_session)):
        if payload.shard_count > payload.total_count:
            raise HTTPException(status_code=422, detail="shard_count cannot exceed total_count")
        if (payload.total_count + payload.shard_count - 1) // payload.shard_count > 1_048_576:
            raise HTTPException(status_code=422, detail="each FP4 shard must contain at most 1048576 elements")
        base_count, remainder = divmod(payload.total_count, payload.shard_count)
        work_budget = 1_048_576 if payload.mode == "lut2" else 4_194_304
        if any((base_count + (1 if index < remainder else 0)) * payload.repetitions > work_budget
               for index in range(payload.shard_count)):
            raise HTTPException(status_code=422, detail="FP4 batch shard exceeds mode-specific work budget")
        batch_id = str(uuid.uuid4())
        jobs = []
        start = 0
        now = datetime.now(timezone.utc)
        for index in range(payload.shard_count):
            count = base_count + (1 if index < remainder else 0)
            job = Job(
                job_id=str(uuid.uuid4()),
                job_type="matrixflow.fp4_shard",
                payload={
                    "batch_id": batch_id,
                    "shard_index": index,
                    "shard_count": payload.shard_count,
                    "start": start,
                    "count": count,
                    "seed": payload.seed,
                    "repetitions": payload.repetitions,
                    "mode": payload.mode,
                },
                status="PENDING",
                attempts=0,
                max_attempts=payload.max_attempts,
                created_at=now,
            )
            db.add(job)
            jobs.append(job)
            start += count
        db.commit()
        return {"created": True, "batch_id": batch_id, "total_count": payload.total_count,
                "shard_count": payload.shard_count, "jobs": [job_view(job) for job in jobs]}

    @app.get("/api/v1/jobs/fp4-batches/{batch_id}")
    def get_fp4_batch(batch_id: str, _operator=Depends(require_operator), db: Session = Depends(db_session)):
        rows = db.scalars(
            select(Job).where(Job.job_type == "matrixflow.fp4_shard").order_by(Job.created_at, Job.job_id)
        ).all()
        shards = [row for row in rows if (row.payload or {}).get("batch_id") == batch_id]
        if not shards:
            raise HTTPException(status_code=404, detail="FP4 batch not found")
        counts = {}
        for row in shards:
            counts[row.status] = counts.get(row.status, 0) + 1
        total_elements = sum(int((row.payload or {}).get("count", 0)) for row in shards)
        completed_elements = sum(
            int((row.payload or {}).get("count", 0))
            for row in shards if row.status == "SUCCEEDED"
        )
        return {
            "batch_id": batch_id,
            "shard_count": len(shards),
            "status_counts": counts,
            "total_elements": total_elements,
            "completed_elements": completed_elements,
            "complete": len(shards) > 0 and all(row.status in ("SUCCEEDED", "FAILED") for row in shards),
            "shards": [job_view(row) for row in shards],
        }

    @app.get("/api/v1/jobs")
    def list_jobs(_operator=Depends(require_operator), db: Session = Depends(db_session)):
        rows = db.scalars(select(Job).order_by(Job.created_at.desc()).limit(200)).all()
        return {"jobs": [job_view(row) for row in rows]}

    @app.post("/api/v1/jobs/claim")
    def claim_job(authorization: str | None = Header(default=None), db: Session = Depends(db_session)):
        worker = resolve_worker(authorization, db)
        now = datetime.now(timezone.utc)
        controller_generation = current_controller_generation(db, now)
        stale_conditions = [
            Job.lease_expires_at.is_(None),
            Job.lease_expires_at <= now,
        ]
        if controller_generation is not None:
            stale_conditions.extend([
                Job.controller_generation.is_(None),
                Job.controller_generation != controller_generation,
            ])
        # Reconcile expired and previous-generation assignments in bounded,
        # row-locked batches. The controller lease row is locked above, so
        # failover cannot interleave with this claim transaction.
        expired = db.scalars(
            select(Job)
            .where(Job.status == "RUNNING", or_(*stale_conditions))
            .order_by(Job.lease_expires_at, Job.job_id)
            .limit(250)
            .with_for_update(skip_locked=True)
        ).all()
        for item in expired:
            generation_stale = (
                controller_generation is not None
                and item.controller_generation != controller_generation
            )
            item.assigned_worker_id = None
            item.lease_token_hash = None
            item.lease_expires_at = None
            item.result = None
            item.error = (
                "controller generation fenced; recovered during claim"
                if generation_stale
                else "worker lease expired; recovered during claim"
            )
            if item.attempts >= item.max_attempts:
                item.status = "FAILED"
                item.completed_at = now
            else:
                item.status = "PENDING"
                item.controller_generation = None
                item.completed_at = None
        # Make newly requeued work visible to the pending-job query below.
        db.flush()
        job = db.scalars(
            select(Job)
            .where(
                Job.status == "PENDING",
                Job.attempts < Job.max_attempts,
                or_(Job.requested_worker_id.is_(None), Job.requested_worker_id == worker.worker_id),
            )
            .order_by(Job.created_at, Job.job_id)
            .with_for_update(skip_locked=True)
            .limit(1)
        ).first()
        if job is None:
            db.commit()
            return {"job": None}
        lease_token = secrets.token_urlsafe(32)
        job.status = "RUNNING"
        job.assigned_worker_id = worker.worker_id
        job.attempts += 1
        job.claimed_at = now
        job.lease_expires_at = now + timedelta(seconds=120)
        job.lease_token_hash = _credential_hash(lease_token)
        job.controller_generation = controller_generation
        job.error = None
        resources = []
        for file_id in (job.resource_file_ids or []):
            resource = db.get(ResourceFile, file_id)
            if resource is None or not (app.state.resource_root / resource.storage_key).is_file():
                raise HTTPException(status_code=410, detail="a job resource is unavailable on controller storage")
            resources.append({
                "file_id": resource.file_id, "name": resource.name,
                "size_bytes": resource.size_bytes, "sha256": resource.sha256,
            })
        db.commit()
        return {"job": {**job_view(job), "lease_token": lease_token, "lease_seconds": 120, "resources": resources}}

    @app.get("/api/v1/jobs/{job_id}/files/{file_id}")
    def download_leased_job_file(
        job_id: str,
        file_id: str,
        authorization: str | None = Header(default=None),
        x_job_lease: str | None = Header(default=None, alias="X-Job-Lease"),
        db: Session = Depends(db_session),
    ):
        worker = resolve_worker(authorization, db)
        now = datetime.now(timezone.utc)
        controller_generation = current_controller_generation(db, now)
        job = db.get(Job, job_id)
        if job is None or job.assigned_worker_id != worker.worker_id or job.status != "RUNNING":
            raise HTTPException(status_code=403, detail="file is not assigned to this worker")
        if controller_generation is not None and job.controller_generation != controller_generation:
            raise HTTPException(status_code=409, detail="job belongs to a fenced controller generation")
        expires = job.lease_expires_at
        if expires is None or (expires.replace(tzinfo=timezone.utc) if expires.tzinfo is None else expires) <= now:
            raise HTTPException(status_code=409, detail="job lease has expired")
        if not x_job_lease or not job.lease_token_hash or not hmac.compare_digest(job.lease_token_hash, _credential_hash(x_job_lease)):
            raise HTTPException(status_code=409, detail="valid job lease required")
        if file_id not in (job.resource_file_ids or []):
            raise HTTPException(status_code=403, detail="file was not attached to this job")
        resource = db.get(ResourceFile, file_id)
        if resource is None:
            raise HTTPException(status_code=410, detail="shared file metadata is unavailable")
        path = app.state.resource_root / resource.storage_key
        if not path.is_file():
            raise HTTPException(status_code=410, detail="shared file content is unavailable")
        return FileResponse(
            path, media_type="application/octet-stream", filename=resource.name,
            headers={"X-Content-SHA256": resource.sha256, "X-Resource-Size": str(resource.size_bytes)},
        )

    @app.post("/api/v1/jobs/{job_id}/complete")
    def complete_job(
        job_id: str,
        payload: JobComplete,
        authorization: str | None = Header(default=None),
        x_job_lease: str | None = Header(default=None),
        db: Session = Depends(db_session),
    ):
        worker = resolve_worker(authorization, db)
        now = datetime.now(timezone.utc)
        controller_generation = current_controller_generation(db, now)
        job = db.get(Job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        if controller_generation is not None and job.controller_generation != controller_generation:
            raise HTTPException(status_code=409, detail="job belongs to a fenced controller generation")
        expires = job.lease_expires_at
        if expires is not None and expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        if (
            job.status != "RUNNING"
            or job.assigned_worker_id != worker.worker_id
            or not x_job_lease
            or not job.lease_token_hash
            or not hmac.compare_digest(job.lease_token_hash, _credential_hash(x_job_lease))
            or expires is None
            or expires <= now
        ):
            raise HTTPException(status_code=409, detail="job lease is invalid, expired or owned by another worker")
        if len(json.dumps(payload.result, separators=(",", ":"))) > 65536:
            raise HTTPException(status_code=413, detail="job result exceeds 64 KiB")
        job.result = payload.result if payload.success else None
        job.error = None if payload.success else (payload.error or "worker reported failure")
        job.status = "SUCCEEDED" if payload.success else ("PENDING" if job.attempts < job.max_attempts else "FAILED")
        if job.status == "PENDING":
            job.assigned_worker_id = None
            job.controller_generation = None
        else:
            job.completed_at = now
        job.lease_token_hash = None
        job.lease_expires_at = None
        db.commit()
        return {"accepted": True, "job_id": job.job_id, "status": job.status}

    return app


def _configured_app():
    try:
        return create_app()
    except RuntimeError as exc:
        configuration_error = str(exc)
        unconfigured = FastAPI(title="MatrixFlow Service Desktop API (unconfigured)")

        @unconfigured.on_event("startup")
        async def require_configuration():
            raise RuntimeError(configuration_error)

        return unconfigured


app = _configured_app()
