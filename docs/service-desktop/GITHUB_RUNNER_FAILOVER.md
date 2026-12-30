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
