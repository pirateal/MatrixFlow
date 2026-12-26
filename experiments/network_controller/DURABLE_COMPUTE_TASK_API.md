# MatrixFlow Durable Compute Task API

Status: prototype validated by GitHub Actions on 26 December 2026.

This document describes the opt-in SQLite-backed task scheduler exposed by the MFC1 network controller. It coordinates short-lived or persistent MatrixFlow workers through authenticated controller identities.

## Architecture

~~~text
                 Admin / coordinator identity
                           |
                    HTTPS + MFC1 frame
                           |
                           v
+-----------------------------------------------------+
| MatrixFlow controller                               |
| Authentication / OIDC                               |
| Role and worker allow-list                          |
| HTTP API / MFC1 binary frame codec                  |
| SQLite WAL task queue                               |
| - queued / leased / succeeded / failed              |
| - fencing tokens / heartbeats                       |
| - retry count / delayed availability                |
| - payload and result SHA-256                        |
+-------------------------------+---------------------+
                                |
                 authenticated worker identities
                                |
                +---------------+---------------+
                |               |               |
             Worker 0        Worker 1         Worker N
             claim task      claim task       claim task
             compute         compute          compute
             commit result   commit result    commit result
~~~ 

The controller can run on an always-on Linux machine with persistent disk. GitHub-hosted runners are replaceable compute clients; they are not persistent machines. A controller launched inside a GitHub Actions job is also temporary, even though its SQLite database is durable for the life of that job. Moving the controller to a VPS or owned Linux host requires retaining the database directory and running the controller independently of the Actions job.

## Files

- experiments/network_controller/durable_task_queue.py — transport-neutral SQLite queue engine.
- experiments/network_controller/controller.py — optional HTTP API backed by the queue.
- experiments/network_controller/protocol.py — length-prefixed binary frame encoding/decoding.
- experiments/network_controller/compute_task_worker.py — generic binary/SHA task worker used for eight-runner queue experiments.
- experiments/network_controller/compute_task_coordinator.py — seeds and verifies generic distributed work.
- experiments/network_controller/compute_queue_worker.py — signed-INT8 MatVec worker, with optional native C backend.
- experiments/network_controller/compute_queue_demo.py — admin-side INT8 task submission and independent result verification.
- experiments/network_controller/test_durable_task_queue.py — queue storage/lease tests.
- experiments/network_controller/test_controller_task_api.py — HTTP and authorization integration tests.

## Configuration

The feature is disabled unless compute.enabled is explicitly true.

Example:

~~~json
{
  "compute": {
    "enabled": true,
    "database_path": "/var/lib/matrixflow/tasks.sqlite3",
    "max_payload_bytes": 262144,
    "workers": ["worker-0", "worker-1", "worker-2"]
  }
}
~~~

The referenced worker identities must exist in the controller's users section. The database path is resolved relative to the controller config file when it is not absolute. The configured queue payload limit is bounded to 16 MiB by the controller. A typical public-facing deployment should set a smaller limit appropriate to the application.

The queue creates its parent directory, enables SQLite write-ahead logging, uses synchronous=FULL, and obtains write locks with BEGIN IMMEDIATE for enqueue, claim, lease and completion state changes. Back up the database file using SQLite's backup API or a consistent snapshot process; copying an active WAL database file alone is not a safe backup strategy.

## Authentication and roles

The controller supports local bearer-token identities and GitHub Actions OIDC identities. OIDC validates the configured repository, immutable repository ID, branch/ref, workflow reference, audience and run ID policy.

For a normal one-workflow-run test, pin the OIDC verifier to the exact run ID. For a persistent controller that accepts separate, future worker workflow runs, the configuration may explicitly set:

~~~json
{
  "oidc": {
    "repository": "owner/repository",
    "repository_id": "123456",
    "ref": "refs/heads/approved-branch",
    "workflow_ref": "owner/repository/.github/workflows/approved-worker.yml@refs/heads/approved-branch",
    "allow_any_run": true
  }
}
~~~

allow_any_run is opt-in. Do not combine it with run_id. It does not mean trust any repository, branch or workflow: those values remain pinned. Use a dedicated worker workflow and carefully restrict who can modify it. A public repository permits untrusted pull-request code to run in CI, so a persistent control host must not execute arbitrary pull-request code with access to its long-lived credentials or data.

Roles are derived from the authenticated identity:

- Configured admin: submit tasks, read task status, read results and queue statistics.
- Configured compute worker: claim work, heartbeat its lease, complete work or report failure.
- Other authenticated users: cannot implicitly become compute workers or admins.

The worker ID is supplied by the authentication context, not trusted from the request body. completed_by records the authenticated worker identity that committed the result.

## HTTP endpoints

All endpoints except /health require a valid bearer token. JSON request bodies use application/json; binary task/result frames use application/vnd.matrixflow.frame.

| Method | Path | Role | Purpose |
|---|---|---|---|
| POST | /v1/tasks | Admin | Submit a binary task frame |
| POST | /v1/tasks/claim | Worker | Atomically claim next ready task |
| POST | /v1/tasks/heartbeat | Worker | Extend a live lease |
| POST | /v1/tasks/complete | Worker | Commit a binary result frame |
| POST | /v1/tasks/fail | Worker | Release task for retry or mark terminal failure |
| GET | /v1/tasks/{task_id} | Admin | Read task metadata and digests |
| GET | /v1/tasks/result/{task_id} | Admin | Download a completed result frame |
| GET | /v1/tasks/stats | Admin | Read queue counters |
| GET | /health | Public | Health probe |

### Submit

POST /v1/tasks accepts one MFC1 frame. Frame metadata fields include:

- task_id — stable identifier, reused only for an identical task.
- queue_name — logical queue, e.g. cpu.
- task_type — application-defined task type.
- max_attempts — retry limit.

The frame payload is an opaque byte string. The controller stores the payload and SHA-256 digest. Repeated submission of the same ID and identical immutable content is idempotent. Reusing an ID with different contents returns HTTP 409.

### Claim

POST /v1/tasks/claim JSON:

~~~json
{"queue_name":"cpu","lease_seconds":120}
~~~

Returns HTTP 204 when no work is ready, or HTTP 200 with an MFC1 frame. The response metadata includes task_id, queue_name, task_type, lease_token, lease_expires_at, attempts, max_attempts and payload_sha256. The worker must verify the payload hash before executing it.

### Heartbeat

POST /v1/tasks/heartbeat JSON:

~~~json
{
  "task_id": "tile-00001",
  "lease_token": "opaque-fencing-token",
  "lease_seconds": 120
}
~~~

A heartbeat only succeeds while the same worker owns the current unexpired lease. A stale or foreign lease returns HTTP 409.

### Complete

POST /v1/tasks/complete accepts an MFC1 frame with metadata task_id and lease_token, plus opaque result bytes. The controller checks current lease ownership and expiry inside a write transaction, writes the result and SHA-256 digest, records completed_by, commits, then acknowledges completion. Workers should treat task IDs as idempotency keys and must not discard their local result until the controller acknowledges it.

### Fail

POST /v1/tasks/fail JSON:

~~~json
{
  "task_id": "tile-00001",
  "lease_token": "opaque-fencing-token",
  "error": "temporary worker error",
  "retry_delay_seconds": 1
}
~~~

The task returns to queued until max_attempts is exhausted, then becomes failed.

## Delivery and recovery semantics

The queue provides at-least-once delivery, not exactly-once execution. A worker can perform a computation and lose its network connection before the result is committed; the lease then expires and the task can be executed again by another worker. Task implementations should therefore be deterministic or idempotent. The fencing token prevents an old worker from committing after the task has been reclaimed.

The controller reclaims expired leases during claim operations and through recover_expired_leases(). Attempts beyond the configured limit produce terminal failed state. The current API has heartbeat renewal, and clients should heartbeat during long tasks. The worker experiment uses tasks short enough to compute inside one lease.

The queue persists task payloads/results to local SQLite storage. It does not distribute the SQLite file to workers. Workers communicate with the controller over authenticated HTTPS/MFC1.

## Native INT8 MatVec experiment

compute_queue_worker.py accepts optional MFRC_MATVEC_LIB pointing to a compiled shared library containing mfrc_int8_matvec. When present, it uses the C kernel; when absent, it uses the Python implementation. The experiment workflow builds the C shared library separately on each Linux runner with warnings treated as errors and checks native outputs against the Python implementation. The coordinator still checks final result values with its independent Python-int64 reference.

The tested workload is signed INT8 matrix-vector multiplication with INT64 accumulation. The distributed workflow used 128×128 matrices, 128-element vectors, 64 tasks in two phases (one dedicated task per worker plus 56 shared-queue tasks). The initial pure-Python worker run passed. A native-C run was added subsequently; consult its specific workflow logs before treating native backend performance or success as validated.

## Tests and evidence

The following runs provide distinct validation stages:

- Queue and authenticated API regression suite, 52 tests: https://github.com/pirateal/MatrixFlow/actions/runs/51911953373
- Eight separate GitHub CPUs, 64 binary task results and all eight worker identities verified: https://github.com/pirateal/MatrixFlow/actions/runs/51912568548
- Eight separate GitHub CPUs, 64 signed-INT8 MatVec results verified against Python-int64: https://github.com/pirateal/MatrixFlow/actions/runs/51912369405
- Eight-worker Hermes 3 8B distributed forward and two KV-cache decode steps: https://github.com/pirateal/MatrixFlow/actions/runs/51911768682

These are correctness and connectivity results, not evidence of speedup. A meaningful performance comparison must include a same-run single-worker baseline, equivalent input/output, repeated samples, CPU model information, and transfer/queue overhead.


### Native-C benchmark result

Benchmark-enabled GitHub run [#51913320820](https://github.com/pirateal/MatrixFlow/actions/runs/51913320820) completed successfully on the controller and all eight workers. Five warmup calls and five paired samples of 50 calls were used per machine; native and Python outputs were checked byte-for-byte before timing. On the eight worker nodes, the median of per-worker native-C/Python speed ratios was **87.92×**, with a range of **77.49× to 108.98×**. Median worker timing across nodes was about **19.64 μs** for the native path and **1.924 ms** for the Python reference. This includes Python-side byte parsing, ctypes conversion and result encoding, making it representative of the worker compute functions. It is not an end-to-end distributed speedup: queue polling, HTTPS transport and result commits add substantial overhead.


## Runtime-dispatched AVX2 INT8 kernel

The native source now exposes three entry points:

- mfrc_int8_matvec: portable scalar fallback.
- mfrc_int8_matvec_avx2: x86 AVX2 implementation, compiled with a per-function target attribute rather than global -mavx2.
- mfrc_int8_matvec_auto: runtime dispatcher that selects AVX2 only when the current CPU reports support; otherwise it calls the portable scalar function.

The AVX2 loop sign-extends 16 input bytes to INT16, multiplies exactly, forms adjacent INT32 pair sums and accumulates those in INT64 lanes. Remaining columns use an exact scalar tail. The worker binds to mfrc_int8_matvec_auto when the symbol exists, and emits the selected backend (native-c-avx2 or native-c-portable). Older shared libraries without the dispatcher remain supported through the scalar symbol.

The current GitHub run after this change is still queued/running; the prior native-C benchmark (before AVX2 dispatch) is [#51913320820](https://github.com/pirateal/MatrixFlow/actions/runs/51913320820). Do not interpret its 87.92× Python-versus-native speed ratio as an AVX2 measurement. A separate successful run is required to validate runtime dispatch and measure the AVX2 implementation on all eight workers.
