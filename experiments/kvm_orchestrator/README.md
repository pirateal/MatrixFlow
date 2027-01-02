# MatrixFlow KVM Orchestrator — control-plane prototype

This first increment builds the cluster control plane before guest execution.

## Implemented
- Host registration and heartbeat freshness tracking.
- x86-64 / ARM64 inventory with KVM, vCPU, memory and storage capacity.
- SQLite WAL/FULL durable resource reservations.
- Architecture-aware, KVM-aware placement with no CPU/RAM/storage overcommit.
- Dry-run by default, explicit atomic reservation, idempotent replay and release.
- Loopback HTTP API with bearer authentication and bounded JSON requests.
- Python standard library only; no CUDA, Tailscale, shell endpoint or external network dependency.

## Run
```bash
cd experiments/kvm_orchestrator
export MATRIXFLOW_ORCHESTRATOR_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
python3 orchestrator.py --database ./state/orchestrator.sqlite3
```
Default listener: 127.0.0.1:8765. Keep loopback-bound until TLS/mTLS worker identity exists. Do not publish directly through Cloudflare.

## API
Every request requires `Authorization: Bearer $MATRIXFLOW_ORCHESTRATOR_TOKEN`.
- `GET /health`
- `GET /v1/hosts`
- `POST /v1/hosts` — register/update host.
- `POST /v1/clusters/plan` — dry-run placement.
- Same plan endpoint with `X-MF-Commit-Plan: true` — atomically reserve capacity.
- `POST /v1/clusters/{cluster_id}/release` — release reservations.

A committed plan is a resource reservation, not proof that a VM was created or booted. Guest lifecycle execution, worker agents, encrypted remote transport, recovery/fencing, dashboard and Cloudflare ingress are later phases. The API accepts no shell commands, host paths, image paths or arbitrary QEMU flags.

## Tests
```bash
python3 -m unittest -v test_orchestrator.py
```
