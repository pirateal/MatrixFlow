# Stage 2 — Worker Fabric and Live Telemetry

## Delivered scope

Stage 2 begins the transition from Stage 1 enrollment records to a real outbound worker presence protocol.

- A worker-specific random credential is issued at enrollment and shown only once.
- The controller stores only the SHA-256 hash of the worker credential.
- Re-enrollment rotates the credential and invalidates the prior credential.
- Workers send authenticated heartbeats over HTTPS.
- Heartbeats update live capability inventory, daemon version and telemetry.
- The daemon probes Ollama only on worker loopback (`127.0.0.1:11434`) and reports its health and installed model names/sizes; it never exposes or proxies that port.
- The operator Service Manager aggregates worker-local Ollama health and model inventory.
- Operator inventory distinguishes ENROLLED, ONLINE and STALE workers.
- A summary endpoint reports online workers and aggregated CPU/RAM inventory.
- A small Python worker daemon inventories Linux hardware, sends heartbeats and polls for approved jobs.
- The daemon stores its credential in a user-owned file with mode 0600.
- The daemon executes only four bounded built-in job types; it never accepts or executes remote shell commands.

## API additions

### Enrollment

`POST /api/v1/workers/enroll` remains protected by the bootstrap enrollment bearer token. A successful response includes `worker_credential`. Store it securely; it is returned only on that enrollment response. Re-enrollment rotates the credential.

### Heartbeat

`POST /api/v1/workers/heartbeat` accepts a per-worker bearer credential and a bounded JSON payload:

- capabilities: architecture, platform, CPU count, cache topology and runtime details.
- telemetry: CPU count, load average, RAM totals/availability, root filesystem capacity and hostname.
- daemon_version: worker daemon version.

A heartbeat response includes the worker identity and recommended interval (20 seconds). The daemon runs heartbeat and job polling on separate threads: heartbeat defaults to 20 seconds, while job polling defaults to every 2 seconds (and backs off only on transport errors). This prevents a slow heartbeat interval from throttling the distributed queue.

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
  --display-name "Ubuntu worker 01"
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

## Persistent Mux transport for worker API traffic

The worker daemon now includes an optional authenticated MatrixFlow Mux transport. Its local TLS/Mux proxy integration test is part of the Stage 2 qualification suite. It reuses the repository's existing `experiments/network_node/tcp_mux.py` implementation rather than introducing a second stream protocol.

- The worker establishes an outbound TLS connection to the controller's Mux listener.
- The controller sends a fresh random challenge; the worker proves possession of its bootstrap enrollment token or its individual worker credential using HMAC-SHA-256.
- After enrollment, the daemon rotates the Mux identity to the per-worker credential and reconnects.
- Worker HTTP API calls are sent through a loopback-only proxy on `127.0.0.1:18777`; the controller accepts only the `service_desktop_api` Mux stream and connects it to its own local API.
- The worker's API bearer credential and job lease remain independently validated by the FastAPI API.
- The controller API is not exposed as a public worker endpoint. The Mux listener is a separate TLS port and must be bound to a private controller interface and firewall-restricted to worker networks.
- TLS server certificate validation is performed by the worker using the configured CA file and server name.
- The worker Mux listener and client require TLS 1.3; older TLS versions are not negotiated.

### Enable the controller Mux listener

Create a private certificate on the controller. Use the exact DNS name that workers will use as the certificate SAN:

```bash
cd /opt/MatrixFlow/experiments/service_desktop
sudo mkdir -p secrets/mux
sudo openssl req -x509 -newkey rsa:3072 -sha256 -nodes -days 825 \
  -keyout secrets/mux/server.key -out secrets/mux/server.crt \
  -subj "/CN=controller.internal" \
  -addext "subjectAltName=DNS:controller.internal"
sudo chmod 0600 secrets/mux/server.key
sudo chmod 0644 secrets/mux/server.crt
```

Set these values in `/etc/matrixflow/service-desktop.env`:

```ini
MATRIXFLOW_MUX_ENABLED=true
# Inside the controller container, listen on its container interface.
MATRIXFLOW_MUX_BIND=0.0.0.0
MATRIXFLOW_MUX_PORT=9445
MATRIXFLOW_MUX_CERT_DIR=/opt/MatrixFlow/experiments/service_desktop/secrets/mux
# Docker publishes this listener only on the controller's private host interface.
MATRIXFLOW_MUX_HOST_BIND=PRIVATE_CONTROLLER_IP
MATRIXFLOW_MUX_HOST_PORT=9445
```

The Compose file maps host TCP 9445 to the controller container's Mux listener. `MATRIXFLOW_MUX_HOST_BIND` must be the controller's private interface address; the default in `.env.example` is `127.0.0.1` and is intentionally unreachable from remote workers until changed. Do not bind it to a public interface. Configure the host firewall to allow TCP 9445 only from the trusted worker network, then recreate the stack so Docker applies the port mapping:

```bash
cd /opt/MatrixFlow/experiments/service_desktop
sudo docker compose --env-file /etc/matrixflow/service-desktop.env up -d --build --force-recreate
sudo ss -lntp | grep ':9445'
```

The listener must appear on the private controller address, not `0.0.0.0` or the public browser hostname. The browser gateway remains separately bound to loopback and published through Cloudflare Access.

Copy `server.crt` securely to each worker as `/etc/matrixflow/mux-ca.crt`. Configure the worker environment:

```ini
MATRIXFLOW_MUX_CONTROLLER=PRIVATE_CONTROLLER_IP
MATRIXFLOW_MUX_PORT=9445
MATRIXFLOW_MUX_CA=/etc/matrixflow/mux-ca.crt
MATRIXFLOW_MUX_SERVER_NAME=controller.internal
```

The `MATRIXFLOW_MUX_SERVER_NAME` must match the certificate SAN. On first start, the worker reads the enrollment token from its service environment, removes it from the process environment, and uses it only to establish its bootstrap Mux session and enroll. The systemd unit does not place the token in process arguments. It then saves its individual credential with mode 0600, clears the bootstrap token from memory and reconnects using that credential. Remove the enrollment token from the worker environment file after enrollment. The worker's API requests, heartbeats and job claims then travel through the authenticated Mux stream; its local proxy listens only on `127.0.0.1:18777`.

### Worker-side TLS/Mux preflight

The installer also places `check_mux_connection.py` at `/opt/matrixflow/check_mux_connection.py`. After the worker has been enrolled once, the tool can independently verify its saved credential, the pinned controller certificate, the TLS 1.3 session and a real `GET /healthz` request routed through the controller Mux stream:

```bash
sudo python3 /opt/matrixflow/check_mux_connection.py \
  --controller controller.internal \
  --port 9445 \
  --worker-id worker-01 \
  --credential-file /var/lib/matrixflow-worker/worker.token \
  --ca /etc/matrixflow/mux-ca.crt \
  --server-name controller.internal \
  --peer-target-worker-id worker-02 \
  --peer-bytes 262144 \
  --report-file /var/lib/matrixflow-worker/qualification-worker-01.json
```

The preflight also captures a credential-free host profile: Ubuntu release, kernel, normalized architecture, CPU model/count, RAM, per-level CPU cache geometry, Python version, C compiler and native FP4 library availability. The JSON report is written with owner-only permissions and excludes the worker credential. With `--peer-target-worker-id`, the preflight sends a deterministic bounded payload over the named `matrixflow_echo` route and verifies the returned SHA-256. Add `--test-peer-ollama` to request `/api/tags` from the target's worker-local Ollama service; this requires Ollama to be running on that target. It does not change enrollment state, claim jobs or transfer shared files. If the worker daemon is already running under the same worker ID, the preflight briefly replaces that worker's Mux session; use a separate diagnostic worker ID where practical, or allow the daemon's reconnect loop to restore it after the check.

For a cohort of three workers, repeat the same source-host command on each host and list every other worker as a repeated option, for example:

```bash
sudo python3 /opt/matrixflow/check_mux_connection.py \
  --controller controller.internal --port 9445 \
  --worker-id worker-01 \
  --credential-file /var/lib/matrixflow-worker/worker.token \
  --ca /etc/matrixflow/mux-ca.crt --server-name controller.internal \
  --peer-target-worker-id worker-02 \
  --peer-target-worker-id worker-03 \
  --peer-bytes 262144 \
  --report-file /var/lib/matrixflow-worker/qualification-worker-01.json
```

Run the command once from each source worker, changing the source worker ID, targets and report filename. The checker runs one authenticated Mux session at a time; when run against the daemon's existing worker ID, the daemon reconnects after the preflight closes. Keep the per-host JSON files together on an operator workstation, then verify the complete directed mesh:

```bash
python3 experiments/service_desktop/worker/verify_peer_mesh_reports.py qualification-worker-01.json qualification-worker-02.json qualification-worker-03.json --output peer-mesh-summary.json
```

The aggregator requires one supported host report per worker and every directed edge, including both A-to-B and B-to-A. It checks that all route evidence used the same payload size, seed and SHA-256. A missing reverse route, missing worker report, duplicate edge, unsupported host or mismatched payload causes a non-zero exit. This gives a credential-free, auditable report of the actual independently hosted mesh.

Run this on every independent host before qualifying heartbeats, job claims, resource staging and reconnect behaviour across the host cohort.

### Real independent-host acceptance through Pinggy

The workflow `.github/workflows/matrixflow-service-desktop-independent-mesh.yml` launches three separate GitHub-hosted machines in one run: a PostgreSQL-backed controller, an Ubuntu x86-64 worker and an Ubuntu ARM64 worker. The controller binds both its HTTP API and TLS Mux listener to loopback. Pinggy forwards one dynamically assigned raw TCP endpoint to the Mux listener only; TLS 1.3 remains end-to-end from each worker to the controller. The operator API and browser desktop are not exposed by this workflow.

Workers authenticate with individual GitHub Actions OIDC JWTs. The controller validates GitHub's signing keys and requires the exact repository and repository ID, branch, workflow file, workflow run and attempt, GitHub-hosted runner environment, allowlisted worker ID and a worker-specific audience. OIDC tokens are neither uploaded as artifacts nor written to logs. The rendezvous artifact contains only the temporary Pinggy host/port, TLS server name and public CA certificate. Its retention is one day; the live tunnel and controller are stopped when the run ends.

The controller waits for both workers to enroll and establish authenticated Mux sessions, then queues a 1 MiB payload in every direction. The acceptance script requires both directed edges to finish with the expected byte count and SHA-256 and records per-edge duration/throughput in the result artifact. The test uses separate x86-64 and ARM64 GitHub-hosted VMs: it proves independent-host TCP/TLS/Mux operation across those hosted runners, not yet connectivity to a user's physical machines or a persistent production controller. It does not expose Cloudflare, SSH, the desktop UI, or generic worker ports.

### Full directed worker-mesh test

The Network Manager exposes **Run full directed mesh test** when 2–9 workers have live Mux sessions and advertise `matrixflow_echo`. The controller validates every worker's fresh heartbeat, live Mux session and capability before creating any jobs. For `n` workers it creates exactly `n × (n − 1)` durable route jobs. Each job is pinned to its source worker, so another worker cannot claim it.

The operator API is:

- `POST /api/v1/jobs/network-mesh-probes` with `worker_ids`, `byte_count` (1–1,048,576) and `seed`.
- `GET /api/v1/jobs/network-mesh-probes/{mesh_run_id}` for route-by-route status, successful/failed counts and average verified throughput.

The UI refreshes the durable job list every 15 seconds and shows every directed edge in the latest mesh run. A successful full-mesh run means every directed source-to-target edge completed its payload length and SHA-256 check. A queued run is not a passed run; wait for all directed edges to reach `SUCCEEDED`.

### x86-64 and ARM64 acceptance

The Stage 2 workflow now runs the worker-fabric integration suite on native Ubuntu x86-64 and ARM64 GitHub-hosted virtual machines. Each architecture compiles the same native C FP4 shared library, executes deterministic `lut2` and `alu4` shards through the production worker function, and checks the worker's reported architecture/cache inventory.

These are separate architecture VMs, not a real private-network cohort. For actual deployment qualification, run the peer preflight between independent hosts and retain each host's JSON report. Compare CPU/cache topology, available memory, native FP4 availability and route throughput before assigning cache-sensitive workloads.

### Qualification boundary

The Mux bridge and worker client passed an end-to-end local test with four simultaneous worker TLS/Mux sessions, concurrent API proxy traffic, and one forced reconnect while three peers stayed live in Stage 2 run #52595731993 (14 tests total). The production deployment still requires a real private-interface test across independent hosts, firewall qualification, reconnect testing and load testing before the Mux transport is considered production-qualified. The Mux port publication is now configurable in Compose, but a CI-local TLS/Mux test does not substitute for that host-level network proof.

## Local service discovery

The worker daemon currently performs a read-only Ollama probe against its own loopback API. It reports RUNNING/STOPPED, model count and bounded model metadata. The controller aggregates this into `GET /api/v1/services`, and the Service Manager displays which worker hosts each model. This is health/inventory discovery only: service start/stop and remote model execution remain future stages.

## Native FP4 shard jobs and batch fan-out

Workers compile `experiments/cache_circuits/fp4_logic_fabric.c` into `libmatrixflow_fp4.so` during installation when a C compiler is available. The daemon exposes the bounded `matrixflow.fp4_shard` task with two modes:

- `alu4`: composed four-bit add/XOR/AND/OR fabric.
- `lut2`: all 16 two-input Boolean truth-table functions.

Each shard is deterministic from its global start index, seed, mode and repetition count. The worker returns output length, elapsed time and SHA-256 digest rather than sending the full output buffer back to the controller. Compute Laboratory can submit a single batch of 1–64 independent shards. The controller partitions the index range, queues every shard independently, and exposes per-shard worker assignment and batch completion counts. This enables several connected workers to process one logical FP4 workload concurrently.

The CI test compiles the native C ABI, checks deterministic shard outputs, validates work budgets, distributes four shards to four distinct worker identities, verifies batch completion aggregation, and checks that Service Manager reports native FP4 fabric readiness. This is still a queue-level multi-worker qualification; actual four-host compute timing remains pending. The service desktop demo workflow itself remains a single-runner UI demo; it must not be described as a connected multi-worker deployment until a separate hosted multi-runner qualification has completed.

## Durable distributed job queue

The controller also exposes an initial persistent task queue:

- Operator creates and lists jobs through authenticated APIs.
- Workers claim one job using their per-worker credential.
- Each claim receives a random, time-limited lease token; only the assigned worker holding that lease can submit a result.
- Expired leases are reclaimed on the next claim; attempts are bounded and failed jobs are retried up to the configured maximum.
- Results and errors are stored in PostgreSQL.
- Payloads and results are limited to 64 KiB.

Initial allowlisted job types implemented in the worker daemon:

- `matrixflow.sha256`: hash a UTF-8 string up to 64 KiB.
- `matrixflow.cpu_primes`: count primes up to 2,000,000 using a sieve.
- `matrixflow.fp4_truth_table`: generate all 16 two-input Boolean truth tables.
- `system.inventory`: return the worker's current hardware inventory.

This is a safe built-in task runner, not arbitrary command execution. When the worker is configured with `MATRIXFLOW_MUX_CONTROLLER`, its API calls (including heartbeats, job claims and result submission) traverse the authenticated Mux stream. Without that setting, it uses the configured private HTTPS controller origin. The queue and Mux components have local integration coverage, but independent-host deployment and real multi-worker compute timing remain pending.


### Persistent Ubuntu service installation

For a persistent Ubuntu worker, clone the MatrixFlow repository on the worker and run:

```bash
cd MatrixFlow/experiments/service_desktop
sudo bash worker/install_worker.sh
sudo nano /etc/matrixflow/worker.env
sudo systemctl enable --now matrixflow-worker
sudo systemctl status matrixflow-worker
```

Set a unique `MATRIXFLOW_WORKER_ID` and a private HTTPS controller origin in the environment file. The installer creates a dedicated unprivileged `matrixflow-worker` account and a hardened systemd unit. After the first successful enrollment, remove the bootstrap enrollment token from `/etc/matrixflow/worker.env`; the per-worker credential remains in the protected state directory. The worker service has no shell-execution permission or sudo rule.

## Security and limitations

- Production worker connections require HTTPS. The daemon does not disable TLS certificate validation. The temporary heartbeat transport is for private-network qualification only; it is not the final network architecture.
- Worker credentials are bearer secrets; protect the host account and credential file.
- The bootstrap enrollment token is still a shared deployment secret. A later stage should replace it with operator-approved, single-use enrollment tickets or mTLS certificate issuance.
- Heartbeat authentication is separate from operator cookie/CSRF authentication.
- The daemon reports inventory only. It does not install services, start/stop processes, run jobs or execute commands.
- Controller high availability, database replication, fencing and automatic promotion remain unimplemented.
- Cloudflare Access protects the browser interface; worker endpoints must remain on the authenticated MatrixFlow worker ingress. Do not expose the enrollment or heartbeat API directly through a public browser route.

## Stage 2 acceptance gate

1. Controller schema migrations add worker telemetry, daemon version, hashed worker credentials and durable jobs.
2. Invalid or missing worker credentials are rejected.
3. Enrollment returns a unique credential; re-enrollment rotates it.
4. A valid heartbeat changes state to ONLINE and updates telemetry.
5. An expired heartbeat becomes STALE in the operator inventory.
6. Operator-only inventory and metrics endpoints reject anonymous access.
7. Worker daemon compiles and runs on Ubuntu x86-64 and ARM64.
8. Durable jobs can be created, leased, completed, retried and recovered from expired leases.
9. A real multi-runner qualification demonstrates at least three independent workers reporting distinct hardware and repeated heartbeats and processing jobs.
10. No remote command execution is exposed in this stage.

## Next work

- **Stage 2.1 — independent-host worker fabric qualification:** deploy the Mux listener on the controller's private interface; connect at least three independent Ubuntu workers; verify worker-specific authentication, heartbeat, queue claim/result traffic, reconnect, stale-worker handling and FP4 shard completion across the same Mux path. Retain HTTPS only as an explicit private-network fallback.
- **Stage 2.2 — controller-owned shared resources (operator UI + API): delivered.** Controller-owned shared-file APIs provide durable metadata, quota enforcement, SHA-256 integrity, safe filenames and atomic publication.
- **Stage 2.3 — lease-scoped worker staging: delivered in this branch.** Workers can download only files attached to their current job, under their worker identity and active lease. The daemon verifies content length and SHA-256 before the bounded resource-verification task runs.
- **Stage 2.4 — independent-host worker fabric qualification:** connect at least three independent Ubuntu x86-64/ARM64 hosts through the private TLS 1.3 Mux listener; verify repeated heartbeats, reconnect, queue claims, result submission and resource staging across independent machines.
- **Stage 2.5 — application integration:** connect Development Studio, Search, Automation and Database views to real service APIs; keep unimplemented modules visibly marked as planned rather than simulated.
- **Stage 2.6 — operational services:** add narrowly allowlisted service health/start/stop controls with audit logs, then remote desktop through a separately authenticated service gateway.

The Service Desktop live-demo workflow remains a one-runner UI demonstration. It does not yet prove a connected multi-worker workstation.


## Stage 2.2 — controller-owned shared resources (operator UI + API)

The controller now provides a first shared-file service for the operator desktop and future agent clients. File bytes are stored under `MATRIXFLOW_STORAGE_ROOT/files` (the Compose persistent `/data` volume); PostgreSQL stores the file ID, original safe filename, byte count, SHA-256 and opaque storage key.

- `GET /api/v1/files`: operator-authenticated metadata listing and quota usage.
- `POST /api/v1/files?name=...`: operator session plus CSRF required; raw binary request body, streamed to a temporary file before atomic publication.
- `GET /api/v1/files/{file_id}`: operator-authenticated download with `X-Content-SHA256`.
- `DELETE /api/v1/files/{file_id}`: operator session plus CSRF required.
- Per-file limit: 64 MiB; total controller storage quota: 1 GiB. Empty files and path-like filenames are rejected.
- Metadata uses UUID resource IDs; storage uses opaque random keys, never caller-supplied paths. Filesystem writes are atomic; the database and bytes persist on the controller volume.

The operator desktop integration is implemented. This is not yet a complete multi-user ACL/share-link system. Agent API identities and role-based resource permissions will be layered on the same resource IDs before agents receive access. Workers never receive direct controller filesystem access.

## Stage 2.1.1 — persistent Mux Network Manager visibility

The Service Desktop now exposes authenticated live transport status for its persistent worker Mux listener.

- `GET /api/v1/network/status` is operator-authenticated and returns listener state, listener port, the TLS minimum, observed negotiated TLS versions, connected worker IDs, and bounded route names. It does not expose certificates, credentials or filesystem paths.
- `GET /api/v1/workers` now includes `mux_connected` separately from heartbeat state, so an ONLINE worker using the HTTPS fallback is not misreported as Mux-connected.
- The Network Manager screen displays listener readiness, actual connected Mux sessions, per-worker heartbeat age and Mux link state, TLS status and the currently permitted named service routes.
- The view is deliberately scoped to the persistent Service Desktop Mux relay. The separate GitHub Actions TUN overlay and pair-only direct QUIC experiment are not presented as attached to this persistent controller.
- The persistent controller and worker continue to use the same repository `experiments/network_node/tcp_mux.py` stream protocol, TLS 1.3 and the Service Desktop's enrolled worker credentials. GitHub Actions OIDC admission remains confined to the ephemeral hosted-runner fabric.

This is operational visibility, not a general-purpose VPN interface. The Mux listener remains private-interface-only and must be firewall-restricted to trusted worker networks. Independent-host deployment and routing acceptance remain required.

## Stage 2.3 — lease-scoped worker resource staging

Shared files can now be attached explicitly to a `matrixflow.resource_verify` job. The worker only receives a resource when it claims that job and obtains its current lease token.

- Job creation accepts up to 20 explicit `resource_file_ids`; the controller verifies that every file exists.
- A claim response includes metadata for exactly those attached files: resource ID, safe filename, byte count and SHA-256.
- The worker downloads each item from `GET /api/v1/jobs/{job_id}/files/{file_id}` using its worker bearer credential and `X-Job-Lease` token.
- The controller validates worker identity, current job assignment, RUNNING state, unexpired lease, lease-token hash and membership in the job's attached resource list.
- The worker writes to a job-scoped temporary directory, checks the controller's metadata headers, exact byte count and SHA-256, then invokes the allowlisted resource-verification task.
- Temporary worker copies are removed when the job ends. The controller's original file remains in persistent storage.
- Deletion is rejected while a file is referenced by a PENDING or RUNNING job.
- No generic worker file browser, arbitrary path request or remote shell was added.

The Compute Laboratory exposes this as **Shared resource integrity check**, with an explicit file selector. The result reports verified file IDs, names, sizes and digests without returning worker-local paths.
