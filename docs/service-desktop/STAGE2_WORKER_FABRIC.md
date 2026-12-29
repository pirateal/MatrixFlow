# Stage 2 — Worker Fabric and Live Telemetry

## Delivered scope

Stage 2 begins the transition from Stage 1 enrollment records to a real outbound worker presence protocol.

- A worker-specific random credential is issued at enrollment and shown only once.
- The controller stores only the SHA-256 hash of the worker credential.
- Re-enrollment rotates the credential and invalidates the prior credential.
- Workers send authenticated heartbeats over HTTPS.
- Heartbeats update live capability inventory, daemon version and telemetry.
- Operator inventory distinguishes ENROLLED, ONLINE and STALE workers.
- A summary endpoint reports online workers and aggregated CPU/RAM inventory.
- A small Python worker daemon inventories Linux hardware and sends heartbeats.
- The daemon stores its credential in a user-owned file with mode 0600.
- The daemon never accepts or executes remote shell commands.

## API additions

### Enrollment

`POST /api/v1/workers/enroll` remains protected by the bootstrap enrollment bearer token. A successful response includes `worker_credential`. Store it securely; it is returned only on that enrollment response. Re-enrollment rotates the credential.

### Heartbeat

`POST /api/v1/workers/heartbeat` accepts a per-worker bearer credential and a bounded JSON payload:

- capabilities: architecture, platform, CPU count, cache topology and runtime details.
- telemetry: CPU count, load average, RAM totals/availability, root filesystem capacity and hostname.
- daemon_version: worker daemon version.

A heartbeat response includes the worker identity and recommended interval (20 seconds).

### Operator inventory

- `GET /api/v1/workers`: authenticated worker list with state, telemetry and heartbeat age.
- `GET /api/v1/metrics/summary`: authenticated aggregate inventory.

A worker is ONLINE only after a successful heartbeat and while its last heartbeat is no more than 90 seconds old. Otherwise it is STALE. Enrollment alone is not considered online.

## Install and run a worker

On an Ubuntu x86-64 or ARM64 machine, copy `experiments/service_desktop/worker/matrixflow_worker.py` to the host. Python 3.10+ is sufficient; no third-party Python packages are required by the daemon.

First enrollment:

```bash
python3 matrixflow_worker.py \
  --controller https://YOUR-CONTROLLER-HOST \
  --worker-id worker-01 \
  --display-name "Ubuntu worker 01" \
  --enrollment-token "$MATRIXFLOW_WORKER_ENROLLMENT_TOKEN"
```

The daemon creates `~/.config/matrixflow/worker.token` with restrictive permissions. For now, the controller URL must be a private HTTPS origin reachable from the worker, not the public Cloudflare Access-protected browser hostname. Do not publish the heartbeat/enrollment routes through the public browser tunnel. The production worker transport will move onto the existing MatrixFlow authenticated Mux/TUN fabric in Stage 2.1. Subsequent starts can omit the enrollment token:

```bash
python3 matrixflow_worker.py \
  --controller https://YOUR-CONTROLLER-HOST \
  --worker-id worker-01
```

For local development only, HTTP can be enabled for localhost:

```bash
python3 matrixflow_worker.py --controller http://127.0.0.1:8080 \
  --worker-id worker-local --allow-http-localhost
```

Keep the bootstrap enrollment token out of shell history where possible. Do not publish worker credentials in logs, issue comments or workflow artifacts.

## Security and limitations

- Production worker connections require HTTPS. The daemon does not disable TLS certificate validation. The temporary heartbeat transport is for private-network qualification only; it is not the final network architecture.
- Worker credentials are bearer secrets; protect the host account and credential file.
- The bootstrap enrollment token is still a shared deployment secret. A later stage should replace it with operator-approved, single-use enrollment tickets or mTLS certificate issuance.
- Heartbeat authentication is separate from operator cookie/CSRF authentication.
- The daemon reports inventory only. It does not install services, start/stop processes, run jobs or execute commands.
- Controller high availability, database replication, fencing and automatic promotion remain unimplemented.
- Cloudflare Access protects the browser interface; worker endpoints must remain on the authenticated MatrixFlow worker ingress. Do not expose the enrollment or heartbeat API directly through a public browser route.

## Stage 2 acceptance gate

1. Controller schema migration adds telemetry, daemon version and hashed worker credential.
2. Invalid or missing worker credentials are rejected.
3. Enrollment returns a unique credential; re-enrollment rotates it.
4. A valid heartbeat changes state to ONLINE and updates telemetry.
5. An expired heartbeat becomes STALE in the operator inventory.
6. Operator-only inventory and metrics endpoints reject anonymous access.
7. Worker daemon compiles and runs on Ubuntu x86-64 and ARM64.
8. A real multi-runner qualification demonstrates at least three independent workers reporting distinct hardware and repeated heartbeats.
9. No remote command execution is exposed in this stage.

## Next work

Stage 2.1: integrate the worker daemon with the existing MatrixFlow authenticated Mux/TUN worker fabric, replacing the temporary HTTPS heartbeat transport for worker control messages. Stage 2.2: service registry and narrowly allowlisted service health/start/stop operations. Stage 2.3: real multi-worker qualification and browser monitoring.
