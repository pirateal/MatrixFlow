# MatrixFlow Service Desktop — Stage 1

This directory contains the first executable desktop/controller foundation.

## Local development

Requirements: Docker Compose and a recent browser.

1. Copy `.env.example` to `.env`.
2. Set unique values for `MATRIXFLOW_ADMIN_PASSWORD`, `MATRIXFLOW_SESSION_SECRET` and `MATRIXFLOW_WORKER_ENROLLMENT_TOKEN`.
3. Run `docker compose up --build`.
4. Open `http://localhost:8080`.

The UI and API are served from one origin. PostgreSQL is persistent in the named Compose volume `matrixflow_pgdata`. The API runs Alembic migrations before startup.

## Stage 1 features

- Operator login and cookie session.
- CSRF protection for state-changing operator endpoints.
- Worker enrollment using a bootstrap bearer credential.
- Authenticated worker inventory.
- React desktop shell with Home and Machines views.
- PostgreSQL schema migration and test suite.

This is a development deployment. Do not publish it through Cloudflare until the existing domain's Access policy, secret injection, TLS, origin restrictions and external acceptance checks have been configured.

## Current limits

- No automatic primary/standby promotion or database replication.
- No production worker certificate issuance or persistent worker daemon yet.
- No arbitrary remote shell or public worker/model endpoint.
- Worker registration is a Stage 1 API qualification path, not yet proof of a connected MatrixFlow worker fabric.
- Applications shown as planned are clearly labelled as not yet implemented.


## Qualification

- Stage 1 API tests and frontend build passed: [run #52585902558](https://github.com/pirateal/MatrixFlow/actions/runs/52585902558).
- PostgreSQL 16 migration and schema inspection passed with the full Stage 1 suite: [run #52586051946](https://github.com/pirateal/MatrixFlow/actions/runs/52586051946).

- Full Compose stack and browser/API smoke passed: [run #52586347043](https://github.com/pirateal/MatrixFlow/actions/runs/52586347043).

These are CI qualification results, not proof of a persistent production deployment or external Cloudflare access.
