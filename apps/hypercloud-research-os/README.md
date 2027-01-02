# HyperCloud Research OS (preview)

A small FastAPI control-plane MVP for the MatrixFlow autonomous research lab.

## Current capabilities
- SQLite task queue with lease-based worker claiming and expiry recovery.
- Worker registration and heartbeat endpoints.
- Task completion API with lease-owner validation.
- Dashboard for queue state, worker status and event history.
- Health/readiness endpoints.

## Important limitations
This first preview is intentionally a safe public test surface: no login, no arbitrary shell execution, no GitHub write token, no secret management, and no repository merge/deploy controls. Anyone who discovers the URL can view the dashboard and submit tasks. Do not submit confidential information. A persistent Railway volume or managed database must be attached before treating the queue as durable across redeployments. Actual model execution and HyperCloud/GitHub worker adapters are subsequent milestones.

## Local run
```bash
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Open `/` for the dashboard, `/docs` for the worker API, and `/api/health` for health.
