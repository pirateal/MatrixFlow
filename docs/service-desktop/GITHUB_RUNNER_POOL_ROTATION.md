# MatrixFlow GitHub Runner Pool and Rotation

Status: acquisition, qualification, pool lifecycle tests and durable cohort-history snapshots implemented. Continuous pool rotation is not yet qualified.

## Acquisition and hardware qualification

The GitHub Actions matrix acquires four independent hosted VMs per cohort:
two Ubuntu x86-64 and two Ubuntu ARM64. Each VM reports a run-scoped worker
identity, CPU count, memory, visible L3 cache and runner architecture. The
aggregation job verifies the complete cohort before recording it.

## Pool manager

- Thread-safe in-process pool lifecycle model.
- Architecture-aware admission and placement.
- Cache-first scheduling, then benchmark score and network RTT.
- Heartbeat expiry and worker health state.
- Replacement must be healthy and match the retiring worker's architecture.
- Drain prevents new work; active jobs must finish before retirement.
- Minimum healthy capacity is preserved during rotation.

## Durable cohort history

The successful aggregation job writes a privacy-minimised snapshot to the
dedicated `matrixflow-runner-state` branch at `state/runner-pool.json`.
The snapshot stores up to 25 cohorts, with unique run-scoped worker IDs,
architecture, CPU count, memory, L3 cache and run metadata. Hostnames are
excluded. The state branch is updated by a serialized workflow job using a
normal fast-forward push; it is not used as a live multi-writer lease service.

Worker lifecycle is explicitly recorded as `observed_not_live`. This is
intentional: GitHub-hosted VMs are ephemeral, and after the acquisition job
ends the recorded profile is historical evidence, not proof that the runner
is still online.

## Verified versus not yet verified

Verified by CI:
- four independent GitHub-hosted runner jobs acquired in one cohort;
- x86-64 and ARM64 coverage;
- hardware profiles collected and aggregated;
- pool lifecycle tests on both architectures;
- cohort snapshot schema tests;
- snapshot history is bounded, run-scoped and omits runner hostnames.

Not yet verified:
- a continuously running warm pool between workflow runs;
- real heartbeats from independently running worker processes;
- durable transactional controller leases or split-brain fencing;
- successor workflow launch and automatic 30-minute cohort overlap;
- checkpoint/replay of a real interrupted job;
- automatic drain and retirement of a live runner.

## Why the state branch is not the final coordination database

The state branch is a durable Git history for serial cohort snapshots. The
workflow's concurrency group serializes this writer for this workflow/ref.
It does not provide a general-purpose atomic compare-and-swap API for
independent controllers, nor is it suitable for high-frequency heartbeats or
job leases. Controller election and live worker state still require a
linearizable transactional store or a proven CAS adapter.

## Next acceptance gate

1. Validate repeated workflow runs append to the state branch without losing
   previous cohorts.
2. Add a durable lease and worker registry backend with concurrent-writer
   tests.
3. Have a controller schedule overlapping successor cohorts.
4. Test live worker interruption, task recovery and result integrity.
5. Retire old runners only after replacements are healthy and work is drained.

## Cohort overlap and checkpoint handover model

The controller now has a tested cohort-level state machine:
- acquire a successor while the active cohort remains active;
- qualify the successor with matching x86-64 and ARM64 coverage;
- promote only a fully qualified successor, then mark the old cohort draining;
- require a checkpoint digest and increasing checkpoint sequence before task handover;
- reassign a task to a same-architecture successor worker with a new fencing generation;
- reject completion from the old worker/generation;
- retire the old cohort only after its tasks have moved or completed.

The cohort registry and hosted controller agent now connect this lifecycle to
real worker registrations: a cohort waits for all four expected workers,
becomes ACTIVE under the current controller generation, yields its controller
lease when a successor is READY, and stops old-cohort workers from claiming
new jobs after handover. The scheduled workflow is still opt-in and requires
a persistent PostgreSQL secret; no default-branch schedule has been enabled.
The deterministic checkpoint handover model remains separate from durable
application-level checkpoint storage, which is a later acceptance gate.


## Durable live cohort registry (migration 0009)

A PostgreSQL-backed cohort registry is now part of the Service Desktop schema.
Each cohort has a stable ID, GitHub run/attempt identity, required worker count,
required architecture set and lifecycle state. Worker registrations can be
associated with a cohort through `workers.cohort_id`; the hosted controller
agent reads `MATRIXFLOW_COHORT_ID` and attaches its worker heartbeat to that
cohort.

The registry supports idempotent cohort registration, readiness qualification
from live ONLINE worker records, promotion under the current fenced controller
lease, automatic transition of the previous ACTIVE cohort to DRAINING, and
retirement only after no RUNNING jobs remain assigned to its workers. The
singleton controller lease row serializes promotion attempts in PostgreSQL.
The new tests cover identity reuse, architecture/capacity qualification,
stale-controller rejection, overlap promotion and drain-before-retire.

This is the durable coordination layer, not yet a self-launching workflow
scheduler. Successor workflow dispatch and real multi-cohort overlap testing
remain the next acceptance gate. The temporary PostgreSQL failover workflow
continues to be an experiment and is not a production database.
