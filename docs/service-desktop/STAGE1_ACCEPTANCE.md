# Stage 1 Acceptance — Desktop Foundation

## Scope

Stage 1 delivers the first executable vertical slice:
- React desktop shell with Home and Machines views.
- FastAPI controller with health, operator login/session/logout and worker enrollment/listing.
- PostgreSQL service and Alembic schema migration.
- Local Docker Compose development environment.
- Deterministic API tests using an isolated SQLite test database.
- CI syntax, test and frontend build checks.

## Security checks

- Missing admin password/session secret/enrollment credential fails closed in deployment mode.
- Wrong operator password is rejected.
- Authenticated endpoints reject anonymous requests.
- Session cookie is HttpOnly and SameSite strict.
- State-changing operator requests require CSRF token.
- Worker enrollment requires the bootstrap bearer credential.
- Worker enrollment rejects malformed IDs, architecture values and capability payloads.
- No credentials are returned in API responses or written to logs.
- No privileged shell/service-control API exists in Stage 1.

## Functional checks

1. `GET /healthz` returns a simple liveness response.
2. Anonymous `GET /api/v1/workers` returns 401.
3. Correct login creates an operator session and CSRF token.
4. Wrong login returns 401.
5. Authenticated worker listing returns registered workers.
6. Worker enrollment with invalid credential returns 401.
7. Worker enrollment with valid credential creates or updates a stable worker record.
8. Frontend builds and renders Home/Machines navigation.
9. Alembic applies the initial schema to PostgreSQL.
10. Restarting the API does not remove database records.

## Explicit non-claims

A passing Stage 1 CI run does not prove Cloudflare deployment, real worker connectivity, standby replication/failover, model inference, remote desktop or service execution. Those remain later acceptance gates.
