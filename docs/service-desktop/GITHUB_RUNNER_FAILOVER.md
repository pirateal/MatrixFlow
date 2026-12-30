# MatrixFlow on GitHub-hosted runners: failover design

## Operating rule

GitHub-hosted runners are the compute fleet. No always-on user-owned Ubuntu host is required. Each hosted runner is disposable; MatrixFlow service identity and recoverable state must outlive an individual runner.

## First implemented primitive: fenced controller lease

`controller/runner_lease.py` implements an active/standby lease state machine with exclusive live ownership, expiry-based takeover, monotonically increasing generations, renewal restricted to the current owner and generation, stale-owner fencing after promotion, and a compare-and-swap storage contract.

The in-memory store exists strictly for deterministic unit tests. It is NOT a persistent cross-runner store and must not be used to claim production failover.

## Required production storage adapter

Before real runner failover, implement a durable, linearizable `LeaseStore` adapter. It must support atomic compare-and-swap across independent GitHub jobs. Candidates include a transactional external database or a carefully designed GitHub API-backed state service with conditional updates. A workflow artifact, Actions cache, runner filesystem, or unguarded Git branch write is not an atomic lease service.

The durable state service must store controller generation and owner lease, endpoint and relay rendezvous, worker registrations and heartbeats, durable job queue and results, and checkpoint manifests with content hashes. Never put secrets or worker credentials in public artifacts or repository commits.

## Runner topology and lifecycle

- Start a primary controller job and standby monitor on separate GitHub-hosted runners.
- The primary renews its lease and publishes a generation-bound endpoint.
- The standby remains read-only while the primary lease is valid.
- After expiry, standby attempts atomic acquisition; only the winner may promote.
- Every controller write and worker session is generation-fenced.
- Workers reconnect with bounded exponential backoff and reject stale generations.
- Start a replacement standby after promotion.
- Rotate runners before their configured job deadline; checkpoint and drain before exit.

GitHub-hosted jobs are finite. A workflow cannot turn a hosted runner into a permanently running VM. Successor jobs must coordinate through durable lease and state storage.

## Recovery semantics

Runner filesystems are scratch. Persist committed task state and outputs before acknowledging completion. On takeover, replay committed journal entries, expire orphaned leases, and retry idempotent tasks. Use task IDs and attempt IDs to prevent duplicate result acceptance. Non-idempotent tasks require an explicit recovery policy.

## Validation stages

1. Implemented here: lease state machine and deterministic concurrency, expiry and fencing tests on Ubuntu x86-64 and ARM64.
2. Next: durable CAS storage adapter and integration tests against that adapter.
3. Then: two concurrently running GitHub jobs, forced primary termination and standby promotion.
4. Then: worker reconnect, durable queue replay, relay handover and full-mesh requalification.
5. Finally: browser desktop entrypoint and automatic runner rotation.

Do not describe stage 1 as a deployed always-on server. Until stages 2–4 pass, this is a tested election primitive, not production failover.


## SQL-backed lease adapter milestone

The controller lease module now includes SQLAlchemyLeaseStore. It stores one
controller lease row in the existing service database and performs lease
transitions through a conditional SQL UPDATE, checking the previous owner,
generation and expiry. The database, rather than a process-local mutex,
decides which independent controller wins.

Migration 0007_controller_lease creates and seeds the singleton row. The
adapter supports the existing SQLAlchemy database configuration, including
PostgreSQL and SQLite. SQLite is used for deterministic CI tests; production
multi-controller deployment must use PostgreSQL or another database with
reliable transactional concurrency semantics.

The in-memory lease store remains test-only. The SQL adapter is a durable
backend implementation, but has not yet been validated against a live
multi-controller PostgreSQL deployment. The hosted runner pool workflow now
runs persistence, takeover, stale-CAS and initialization tests on both x86-64
and ARM64.

This milestone does not yet start controller processes on GitHub-hosted
runners, renew leases from live controllers, or automatically launch
successor cohorts.


## Controller lease HTTP API

When MATRIXFLOW_CONTROLLER_TOKEN is configured (minimum 32 characters), the
Service Desktop API exposes authenticated controller lease operations:

- POST /api/v1/controller/lease/acquire with owner
- POST /api/v1/controller/lease/renew with owner and generation
- POST /api/v1/controller/lease/release with owner and generation
- GET /api/v1/controller/lease for the authenticated lease view

All operations use the SQL-backed lease store and return HTTP 409 for a
competing active controller or stale generation. The bearer credential is
compared in constant time and is never stored in the lease table. Set
MATRIXFLOW_CONTROLLER_LEASE_TTL_SECONDS to tune the lease duration.

The API is now testable as part of Service Desktop. It still depends on the
controller's configured shared database and the 0007 migration being applied.
A GitHub-hosted runner can use this API as its election point once the shared
database endpoint and controller credential are provisioned. No claim is made
that hosted runner jobs are already running a continuous controller loop.


## Live GitHub-hosted controller agent

The new runner_controller_agent.py process runs directly on GitHub-hosted
x86-64 and ARM64 runners and connects to the shared PostgreSQL database.
Each process uses a unique workflow-run/attempt/slot/runner identity, tries
to acquire the same fenced lease, renews every 15 seconds, and polls for
takeover while on standby. A process that cannot renew its exact
owner/generation pair is fenced. Graceful shutdown releases the lease;
abrupt runner loss is recovered after the 45-second lease expires.

Workflow matrixflow-hosted-controller-pool.yml starts four agents per
cohort (two x86-64 and two ARM64) for 30 minutes. It is scheduled every 15
minutes, with no workflow concurrency lock, so a successor cohort overlaps
the previous cohort. This provides a planned 15-minute handover window.
GitHub-hosted VMs remain ephemeral and are discarded when their jobs end.

### Activation requirements and cost guard

Before scheduled operation, configure repository secret
MATRIXFLOW_RUNNER_DATABASE_URL with the shared PostgreSQL connection string
and repository variable MATRIXFLOW_RUNNER_POOL_ENABLED=true. The schedule is
opt-in to avoid consuming hosted-runner minutes before configuration. GitHub
only executes scheduled workflows from the repository default branch. Since
MatrixFlow work remains on matrixflow-service-desktop-v1 and main has not been
changed, this schedule is not active yet. The workflow can be manually
dispatched from the development branch once the secret is configured; an
-approved default-branch installation is required for automatic scheduling.
The database must already have Alembic migration 0007_controller_lease applied.

The agent implements controller election, renewal, fencing and graceful or
expiry takeover. It is not yet a full workload scheduler: the next
integration is to make the elected controller claim durable MatrixFlow jobs,
publish worker heartbeats and route/checkpoint work. CI tests cover the
agent state transitions; a real multi-runner PostgreSQL election requires
the shared database secret and a hosted workflow execution.


## Active-controller queue and worker recovery

The hosted controller process now includes controller_reconciler.py. While
(and only while) its owner/generation lease remains valid, the agent performs
bounded maintenance passes against the Service Desktop SQL database:

- Workers in ONLINE, ENROLLED or REGISTERED state with no heartbeat for
  90 seconds are marked OFFLINE. A later authenticated heartbeat may restore
  ONLINE status.
- RUNNING jobs whose 120-second worker lease has expired are recovered:
  attempts below max_attempts are returned to PENDING; exhausted jobs become
  FAILED. In both cases the worker assignment and job lease token are cleared.
- Each pass is bounded (default 250 workers and 250 jobs) to limit transaction
  time and database load.

The reconciler locks the singleton controller lease row and verifies the exact
owner, generation and expiry in the same SQL transaction as queue maintenance.
A standby cannot modify queue state. After promotion, the old generation is
rejected before it can sweep jobs. The SQL transaction serializes competing
takeover with any in-flight maintenance pass. This does not make an already
executing worker task exactly-once; it provides bounded at-least-once recovery,
so task handlers must remain idempotent and results remain protected by the
worker job-lease token.

Tests now cover active-controller cleanup, stale-worker detection, retry versus
attempt exhaustion, bounded batches, standby rejection and stale-generation
fencing on SQLite for both hosted runner architectures. PostgreSQL is the
required shared backend for real multi-runner operation.

The shared PostgreSQL secret is still an activation dependency. A passing
SQLite-backed CI test validates reconciliation logic, not a live PostgreSQL
deployment. The hosted controller workflow stays opt-in until the shared
database URL and migration are configured.


## PostgreSQL concurrency integration test

The Service Desktop Stage 1 workflow now runs a dedicated integration test
after applying Alembic migrations to its disposable PostgreSQL 16 service.
Two independent controller managers and database sessions race for the same
singleton lease; exactly one must acquire generation 1. The test then advances
the lease time to simulate controller expiry, confirms generation 2 takeover,
rejects the old generation, and runs the active controller reconciler against
real PostgreSQL worker and job rows. It verifies stale-worker offline marking,
job requeue, attempt exhaustion and stale-controller fencing. This is a
database-backed CI test, not an external production-database deployment.


The authenticated worker claim fallback now uses bounded SELECT FOR UPDATE
SKIP LOCKED recovery for expired jobs, matching the controller reconciler's
retry/exhaustion rules. A worker can reclaim an expired job on its next poll
without racing a concurrent controller sweep; tests verify that the same claim
request can recover and lease the work again.



## Controller-generation-fenced durable job queue

The active hosted controller agent already runs `ControllerReconciler`
against the shared Service Desktop database. Reconciliation now also detects
RUNNING jobs assigned under an older controller generation, even when the
worker's task lease has not expired. Such jobs return to PENDING for retry,
or become FAILED when the attempt budget is exhausted. Expired worker leases
continue to be recovered, and stale worker heartbeats continue to be marked
OFFLINE. Reconciliation remains batch-bounded and runs only under the matching
current controller lease.

Worker assignments record `desktop_jobs.controller_generation` through
migration `0008_job_controller_generation`. The job-claim endpoint stamps
the active generation. Claim, attached-resource download and result-submit
paths lock/check the controller lease and reject work from fenced generations.
While election has been enabled, worker claims pause if no unexpired active
controller owns the lease. Pre-election development databases retain the
generation-zero legacy behavior.

An end-to-end Service Desktop test covers: primary claims a task under
generation 1; standby takes over as generation 2; generation 1's result is
rejected; the task is reclaimed and completed under generation 2. Reconciler
tests prove an old-generation job is recovered immediately even if its worker
lease remains valid. The PostgreSQL integration test exercises independent
database sessions racing to win the lease and runs recovery against PostgreSQL.

A passing CI run validates this behavior against the disposable PostgreSQL
service in GitHub Actions. It is not yet a live multi-runner production
database test: that still requires `MATRIXFLOW_RUNNER_DATABASE_URL` and
activation of the hosted-controller pool. GitHub-hosted runners remain
finite, disposable VMs.


### Worker request lock compatibility

Worker claim, leased resource download and result-submission paths take a
PostgreSQL shared row lock (`FOR SHARE`) while validating the controller
owner/generation. Multiple worker API requests can therefore validate the
same current generation concurrently. The SQL lease compare-and-swap takeover
uses an UPDATE and must wait until those short request transactions finish.
This retains the generation fence without serialising all worker requests on
an exclusive controller-row lock. The active reconciler still uses an
exclusive row lock while performing its bounded maintenance transaction.


## GitHub-hosted runners as MatrixFlow compute workers

Every hosted controller-pool runner now also has a run-scoped SQL compute
worker identity. All four runners can claim CPU work while exactly one holds
the controller lease and performs queue reconciliation. Job claims and
completions take a shared lock on the active controller lease row before
locking the worker/job rows. The shared lock permits parallel worker claims
but makes a controller CAS/takeover wait for each short SQL transaction.
Every assignment carries the active controller generation; a result is
accepted only if the generation is still current, the job remains assigned
to that worker, the per-job lease token hash matches, and the worker lease
has not expired.

The worker uses the existing bounded task executor from
`experiments/service_desktop/worker/matrixflow_worker.py` and supports only
SHA-256, CPU prime sieve, system inventory, FP4 truth tables and FP4 shards. Arbitrary commands,
user-supplied code, shared-file staging and network probes are deliberately
excluded from this direct SQL execution path. The hosted workflow compiles
the native CPU FP4 library on each x86-64 and ARM64 runner before joining the
pool. Workers report CPU/cache capabilities, heartbeat every 20 seconds and
mark themselves OFFLINE on graceful shutdown. Raw worker credentials are
never stored or emitted.

SQLite tests cover registration, heartbeat, allowlisted task execution,
retry/exhaustion, takeover during compute, stale result rejection and
shutdown. A PostgreSQL 16 integration step races two independent worker
agents for the same job, then verifies that a controller takeover during
another task prevents the old generation from committing. Live production
execution still requires the shared PostgreSQL secret and migrations 0007
and 0008 on that database, plus jobs submitted through Service Desktop.


### Development-branch activation

The hosted pool now permits a push-triggered cohort on
`matrixflow-service-desktop-v1` when the repository variable
`MATRIXFLOW_RUNNER_POOL_ENABLED=true`. This avoids needing to merge the
workflow to the default branch merely to exercise a branch-scoped cohort.
The same variable also gates scheduled runs; GitHub scheduled workflows still
execute from the default branch only. A manually dispatched run remains an
explicit override. Before starting, each runner verifies that the shared
PostgreSQL endpoint is reachable and migrations 0007/0008 have created and
seeded the controller lease row and generation column. Missing database
configuration or migrations fails in preflight before the agent starts.


## Verified CI baseline — 30 December 2026

The following runs validate the generation-fenced SQL worker and controller
integration on the development branch:

- [Service Desktop Stage 1](https://github.com/pirateal/MatrixFlow/actions/runs/52698988970):
  78 passed, 2 skipped; PostgreSQL migrations 0007/0008 verified; independent
  PostgreSQL controller race/takeover test passed; independent PostgreSQL
  hosted-worker claim and stale-generation completion test passed; frontend
  build and Compose smoke test passed.
- [Runner Pool Acquisition and Rotation](https://github.com/pirateal/MatrixFlow/actions/runs/52699059399):
  38/38 controller, lease, recovery and SQL-worker tests on x86-64; 38/38 on
  ARM64; six registry tests on each architecture; four separate hosted
  runner acquisition jobs and cohort verification passed.
- [Stage 2 Worker Fabric](https://github.com/pirateal/MatrixFlow/actions/runs/52698988880):
  x86-64 and ARM64 jobs passed.
- [Runner Failover Lease](https://github.com/pirateal/MatrixFlow/actions/runs/52698989055):
  x86-64 and ARM64 jobs passed.

The pool CI also compiled and executed the native FP4 shard through the SQL
worker queue. Each architecture processed 262,144 elements for 16 repetitions
(4,194,304 configured work units) and produced the identical output SHA-256:
`30f3af37969d54204c29b39bea526109db72ace7a975375c847cbfef0e4b2b13`.
The observed single-run rates were approximately 431 million work units/s
on the x86-64 hosted runner and 829 million work units/s on the ARM64 hosted
runner. This is a short CI microbenchmark, sensitive to the hosted VM and
scheduler; it is not a controlled architecture comparison or a sustained
throughput guarantee.

The hosted controller-pool workflow was [skipped](https://github.com/pirateal/MatrixFlow/actions/runs/52699059532)
on the push because `MATRIXFLOW_RUNNER_POOL_ENABLED` was not true. Therefore
these runs prove SQL-backed controller/worker logic against a disposable
PostgreSQL CI service and prove runner acquisition, but do not prove that a
continuous external production pool is active. Live operation still requires
`MATRIXFLOW_RUNNER_DATABASE_URL` to point to a reachable PostgreSQL database
with migrations 0007 and 0008 applied, plus
`MATRIXFLOW_RUNNER_POOL_ENABLED=true` to opt into push/scheduled cohorts.
The push gate now permits activation from this development branch; GitHub's
scheduled event itself still runs only from the default branch. No changes
were made to `main`.



## Live two-runner PostgreSQL election and takeover experiment

The workflow .github/workflows/matrixflow-two-runner-postgres-failover.yml
runs one PostgreSQL host and two independent controller processes on separate
GitHub-hosted VMs (x86-64 and ARM64). The PostgreSQL instance is created for
the run on a third ephemeral hosted VM, migrated through Alembic to head, and
published through a temporary Pinggy TCP tunnel. PostgreSQL TLS is required;
the client runners verify the database certificate against the run's private
CA certificate.

Each controller runner creates an ephemeral X25519 key pair. Only its public
key is uploaded. The database host creates a distinct, short-lived PostgreSQL
login for each controller, then encrypts each connection payload using
X25519, HKDF-SHA256 and AES-256-GCM for that runner's public key. Raw passwords
and DSNs are not placed in artifacts or logs; private keys remain on the
runner that generated them.

The two controllers wait on a common start timestamp and race the actual
PostgreSQL compare-and-swap lease from different runner VMs. The winner must
acquire generation 1 and renew it repeatedly. It then stops renewing. The
standby waits for lease expiry and must take generation 2. The first controller
then proves that renewal and queue reconciliation under generation 1 are
rejected. The promoted controller recovers a deliberately RUNNING job whose
worker lease is still valid for another hour, proving that recovery is driven
by the controller-generation fence rather than ordinary worker-lease expiry.

The workflow passes only when exactly one runner initially wins, the other
runner takes over as generation 2, stale generation 1 operations are fenced,
and the old-generation job is recovered despite its unexpired worker lease.
The promoted runner then registers a run-scoped SQL worker, claims that recovered
SHA-256 task, and commits the result only under generation 2. The original
controller waits for that completed row and independently verifies the
generation and digest. Both runners upload structured results; the
database-host job validates both before reporting success.

This experiment proves separate GitHub-hosted VMs sharing one live PostgreSQL
server over a TLS-protected connection and a real TCP relay. The database
server itself is created on an ephemeral GitHub runner for the duration of the
workflow; it is not a persistent production database. Production activation
still requires the external shared PostgreSQL secret on the hosted controller
pool workflow.


## Live cross-architecture failover plus recovered-job execution — 30 December 2026

The latest extended end-to-end run passed:

- [Two-Runner PostgreSQL Controller Failover and Worker Execution](https://github.com/pirateal/MatrixFlow/actions/runs/52700438853)
- Separate jobs on GitHub-hosted x86-64 and ARM64 VMs both completed successfully.
- The ARM64 controller won the shared PostgreSQL lease at generation 1, renewed it three times, then stopped renewing. The x86-64 standby detected expiry and promoted to generation 2.
- Generation 1 renewal and reconciliation were rejected after promotion.
- A deliberately RUNNING job assigned to generation 1 had a worker lease valid for another hour. The generation-2 reconciler fenced and requeued it before worker-lease expiry.
- The promoted x86-64 runner registered a run-scoped SQL worker, claimed the recovered SHA-256 job, executed it, and committed SUCCEEDED under controller generation 2.
- The original ARM64 controller independently read the final database row and verified the generation and SHA-256 result matched the promoted worker's result.
- The shared temporary PostgreSQL host validated both runner result artifacts and then stopped the tunnel and removed the database.

The host log emitted
`MATRIXFLOW_TWO_INDEPENDENT_HOSTED_RUNNERS_POSTGRES_FAILOVER_AND_WORKER_PASS`,
`winner_generation=1 promoted_generation=2 stale_controller_fenced=true`,
and `generation_two_runner_recovered_and_executed_job=true`.

Other workflows on the same branch head also passed:

- [Service Desktop Stage 1](https://github.com/pirateal/MatrixFlow/actions/runs/52700438879): controller application 78 passed, 2 skipped; PostgreSQL migrations 0007/0008; frontend and Compose smoke test.
- [Runner Pool Acquisition and Rotation](https://github.com/pirateal/MatrixFlow/actions/runs/52700438922): 38 controller/pool/lease/recovery/worker tests on x86-64 and 38 on ARM64; six registry tests on each architecture; four separately acquired and qualified GitHub-hosted runners.
- [Runner Failover Lease](https://github.com/pirateal/MatrixFlow/actions/runs/52700438802): x86-64 and ARM64 passed.
- [Stage 2 Worker Fabric](https://github.com/pirateal/MatrixFlow/actions/runs/52700438901): x86-64 and ARM64 passed.
- [Independent Host Mesh via Pinggy](https://github.com/pirateal/MatrixFlow/actions/runs/52700438931): x86-64 worker, ARM64 worker and ephemeral controller passed.

The separate workflow `matrixflow-github-native-four-runner.yml` was also triggered by the push but has only a `workflow_dispatch` trigger and therefore produced a failed run with zero jobs; it is not included in the passing test totals.

This is now an actual cross-host PostgreSQL failover and task-recovery demonstration using disposable GitHub-hosted VMs and a temporary database. It does not create a permanent database or a continuously running hosted runner pool. The long-lived hosted pool remains opt-in and requires the external PostgreSQL secret and the explicit enable variable described above. The development branch is unchanged from the user's main branch; no merge to `main` was performed.
