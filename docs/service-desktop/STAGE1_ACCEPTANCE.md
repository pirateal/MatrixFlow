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


## Qualification evidence

The first Stage 1 qualification is [GitHub Actions run #52586051946](https://github.com/pirateal/MatrixFlow/actions/runs/52586051946), commit `2bb7dbac08a5a8d2ea2a512573632830617e1dae`.

Verified in that run:
- Python controller compiles.
- Four API tests pass, covering liveness, anonymous denial, operator login, CSRF logout, worker enrollment, invalid enrollment credentials and invalid worker identity.
- React/TypeScript frontend builds successfully.
- PostgreSQL 16 service starts and becomes healthy.
- Alembic applies revision `0001_initial` to PostgreSQL.
- Post-migration inspection finds both `workers` and `alembic_version`.

The earlier frontend/controller smoke run [#52585902558](https://github.com/pirateal/MatrixFlow/actions/runs/52585902558) also passed before PostgreSQL migration qualification was added.

The full Compose qualification is [GitHub Actions run #52586347043](https://github.com/pirateal/MatrixFlow/actions/runs/52586347043), commit `28ce25be31c130a4bf3ba9aee99e8d2cfc540676`. It successfully built and started PostgreSQL, the FastAPI controller and the Nginx-served React desktop, then verified the browser gateway, operator login, cookie session, worker enrollment, authenticated inventory read and CSRF-protected logout. The Compose stack was shut down and its CI volume removed afterward.

**Stage 1 status:** <strong>qualified in CI</strong> for controller API, operator session, worker enrollment, React build, PostgreSQL migration and full local Compose browser/API smoke. No persistent host has been provisioned, and no Cloudflare URL has been published.
