# MatrixFlow Rolling Resource Handover — Experiment 1

## Objective

Qualify the control-plane rules for replacing one worker while preserving a
logical service. The target production cadence is a 15-minute worker rotation,
but this first experiment deliberately simulates the handover instantly. It
tests correctness without wasting runner minutes waiting for a timer.

## Scope

- Ubuntu x86-64 and Ubuntu ARM64 workers only.
- No Cloudflare or public DNS dependency.
- The existing internal MatrixFlow routing fabric is the intended transport.
- A worker is replaceable; service identity and committed state are not.

## Handover protocol

1. Acquire a candidate and verify architecture, health, capacity and identity.
2. Authenticate it using a short-lived, mutually authenticated worker credential.
3. Prepare the candidate and copy the committed state/checkpoint.
4. Verify the replica with a cryptographic digest.
5. Fence the old worker with a monotonically increasing epoch.
6. Promote the candidate and move the logical service route.
7. Verify health and a read/write probe on the new active worker.
8. Release the old worker only after the new route and state are confirmed.

The coordinator must never allow two workers to accept writes for the same
logical service. The fencing epoch is checked on every state-changing request.
A candidate that fails before promotion is discarded while the old worker
continues serving. If the active worker fails, only a previously prepared,
verified replica may be promoted.

## What this experiment actually proves

`handover.py` is a deterministic state-machine model. The unit tests qualify
cross-architecture handover, checksum validation, fencing against stale
workers, candidate failure rollback, and failover to a prepared replica.
GitHub Actions runs the same tests on both hosted x86-64 and ARM64 runners.

It does **not** yet acquire independent long-lived machines, transfer live
process memory, provide a distributed filesystem, or prove zero-downtime
network routing. Those require the next integration stages.

## Next experiments

1. Replace the in-memory model with a worker agent and coordinator API.
2. Use the existing internal authenticated overlay for worker-to-worker
   control and bulk state transfer.
3. Add a durable journal and checkpoint store with at least three replicas
   before attempting file-server semantics.
4. Run a 15-minute rotation soak: prepare a successor in parallel, verify
   data and route continuity, rotate one worker, and repeat.
5. Inject worker loss during prepare, during cutover, and immediately after
   cutover; measure interruption, recovery time and data loss (RPO).

## Storage caution

Two machines holding fragments are not automatically RAID. A storage service
needs a defined replication/parity layout, checksummed blocks, durable commit
records, repair/rebuild, fencing, and a failure-domain policy. Start with
three-way replication for the first durable prototype; only then compare
mirroring and erasure coding. Keep an independent offsite backup separate
from the live replicas.
