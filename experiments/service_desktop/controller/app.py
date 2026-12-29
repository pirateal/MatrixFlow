import hashlib
import hmac
import os
import secrets
from datetime import datetime, timezone
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker
from starlette.middleware.sessions import SessionMiddleware

from database import Base, make_engine
from models import Worker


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


def _credential_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def create_app(
    *,
    database_url: str | None = None,
    admin_password: str | None = None,
    session_secret: str | None = None,
    enrollment_token: str | None = None,
    cookie_secure: bool | None = None,
    create_schema: bool = False,
) -> FastAPI:
    password = admin_password if admin_password is not None else os.getenv("MATRIXFLOW_ADMIN_PASSWORD", "")
    secret = session_secret if session_secret is not None else os.getenv("MATRIXFLOW_SESSION_SECRET", "")
    enroll_secret = enrollment_token if enrollment_token is not None else os.getenv("MATRIXFLOW_WORKER_ENROLLMENT_TOKEN", "")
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
            state = "ONLINE" if row.worker_token_hash and age <= 90 else ("STALE" if row.worker_token_hash else row.state)
            workers.append({
                "worker_id": row.worker_id,
                "display_name": row.display_name,
                "architecture": row.architecture,
                "state": state,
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
        if not supplied or not hmac.compare_digest(supplied, enroll_secret):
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
