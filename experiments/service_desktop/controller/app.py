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

    app = FastAPI(title="MatrixFlow Service Desktop API", version="0.1.0")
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
        return {"status": "ok", "service": "matrixflow-service-desktop-controller"}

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
        rows = db.scalars(select(Worker).order_by(Worker.worker_id)).all()
        return {
            "workers": [
                {
                    "worker_id": row.worker_id,
                    "display_name": row.display_name,
                    "architecture": row.architecture,
                    "state": row.state,
                    "capabilities": row.capabilities,
                    "registered_at": row.registered_at.isoformat(),
                    "last_seen_at": row.last_seen_at.isoformat(),
                }
                for row in rows
            ]
        }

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
        if row is None:
            row = Worker(
                worker_id=payload.worker_id,
                display_name=payload.display_name,
                architecture=payload.architecture,
                capabilities=payload.capabilities,
                state="REGISTERED",
                registered_at=now,
                last_seen_at=now,
            )
            db.add(row)
        else:
            row.display_name = payload.display_name
            row.architecture = payload.architecture
            row.capabilities = payload.capabilities
            row.state = "REGISTERED"
            row.last_seen_at = now
        db.commit()
        return {"registered": True, "worker_id": row.worker_id, "state": row.state}

    return app


def _configured_app():
    try:
        return create_app()
    except RuntimeError as exc:
        # Keep imports usable for tests and tooling, but fail closed at startup.
        configuration_error = str(exc)
        unconfigured = FastAPI(title="MatrixFlow Service Desktop API (unconfigured)")

        @unconfigured.on_event("startup")
        async def require_configuration():
            raise RuntimeError(configuration_error)

        return unconfigured


app = _configured_app()
