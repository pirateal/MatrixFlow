# MatrixFlow Service Desktop

The Service Desktop is a browser-based control environment for a persistent MatrixFlow controller and independently enrolled Ubuntu workers.

## Local development

Requirements: Docker Compose and a recent browser.

1. Copy `.env.example` to `.env`.
2. Set unique values for the database password, operator password, session secret and worker enrollment token.
3. Run `docker compose up --build -d`.
4. Open `http://localhost:8080`.

Stop with `docker compose down`. PostgreSQL data is stored in the named Compose volume.

## Current implementation

### Stage 1 — qualified
- Operator login, cookie session and CSRF-protected logout.
- PostgreSQL schema migrations.
- React desktop shell and browser gateway.
- Bootstrap worker enrollment and authenticated worker inventory.
- Full Compose browser/API/database smoke qualification.

### Stage 2 — worker presence foundation
- Per-worker bearer credentials stored as hashes by the controller.
- Credential rotation on re-enrollment.
- Authenticated worker heartbeat endpoint.
- Live/stale worker state and CPU/RAM aggregate inventory.
- Linux worker inventory daemon for x86-64 and ARM64.
- Durable PostgreSQL job queue with worker claims, expiring leases, bounded retries and stored results.
- Built-in SHA-256, CPU-prime, FP4 truth-table and system-inventory tasks.
- Worker-local Ollama health and installed-model discovery, shown in Service Manager.
- Optional persistent authenticated MatrixFlow Mux transport for worker API traffic, using the shared network-node `tcp_mux.py` implementation.
- Named worker-to-worker Mux routes over the existing TLS 1.3 sessions. The first fixed services are an in-process echo endpoint and the worker-local Ollama API; routing is by authenticated worker ID, not a caller-supplied host or port.
- Operator Network Manager reports connected Mux workers, negotiated TLS version, peer-route counts and quotas, and can queue SHA-256-verified worker-to-worker probe jobs pinned to a selected source worker.
- Peer routes require a fresh target heartbeat and explicit target service capability advertisement; per-source and global route limits are enforced by the controller.
- Native C FP4 logic-fabric execution and controller fan-out of one FP4 workload into independently leased shards.
- Lease-scoped shared-file staging: files attached to a job are downloaded only by its assigned worker, then size and SHA-256 are checked in a temporary directory before the bounded resource-verification task runs.
- Worker daemon executes only allowlisted built-in tasks; no remote shell or arbitrary command execution.

See [Stage 2 Worker Fabric](../../docs/service-desktop/STAGE2_WORKER_FABRIC.md) for enrollment, daemon installation, distributed jobs and security boundaries. See [persistent controller deployment](../../deployments/controller/README.md) for systemd startup and PostgreSQL backups, and [Cloudflare deployment](../../deployments/cloudflare/README.md) for the existing-domain tunnel and Access setup.

## Worker daemon quick start

First enrollment (private HTTPS controller origin only; do not use the public Cloudflare Access browser hostname until the worker transport is integrated with MatrixFlow Mux/TUN). Set `MATRIXFLOW_WORKER_ENROLLMENT_TOKEN` in the process environment rather than passing it as a command-line argument; the worker removes it from its own environment after reading it.

```bash
python3 worker/matrixflow_worker.py \
  --controller https://YOUR-CONTROLLER-HOST \
  --worker-id worker-01 \
  --display-name "Ubuntu worker 01"
```

Subsequent starts use the saved credential:

```bash
python3 worker/matrixflow_worker.py --controller https://YOUR-CONTROLLER-HOST --worker-id worker-01
```

For localhost-only testing, pass `--allow-http-localhost` with `http://127.0.0.1:8080`.

## Deployment boundary

The persistent controller installer expects the repository at `/opt/MatrixFlow` and creates a root-only environment file at `/etc/matrixflow/service-desktop.env`. It defaults the operator session cookie to secure mode and mounts `/srv/matrixflow/data` for controller-side files. For multi-host network qualification, run `check_mux_connection.py` from every worker with repeated `--peer-target-worker-id` options, collect one JSON report per worker, then run `worker/verify_peer_mesh_reports.py` over the collected reports. See `docs/service-desktop/STAGE2_WORKER_FABRIC.md` for the full-mesh procedure.

Review the deployment guide before enabling the systemd service.

The Network Manager can queue a full directed peer-mesh acceptance run across 2–9 connected workers. It creates one source-pinned integrity job for every direction and reports each edge as it completes.

For an end-to-end test across separate Ubuntu x86-64 and ARM64 GitHub-hosted machines, use `.github/workflows/matrixflow-service-desktop-independent-mesh.yml`. It starts a temporary loopback-only controller, forwards only the TLS Mux port through Pinggy, authenticates workers with run-scoped GitHub OIDC, and tears down the temporary infrastructure at the end.

The local address is not a public service. Before Cloudflare publication, configure the existing domain, Cloudflare Access, origin restrictions, HTTPS, secret injection, backups and external acceptance tests. Do not expose worker enrollment, heartbeat, raw Ollama or arbitrary worker services to the public browser ingress.
