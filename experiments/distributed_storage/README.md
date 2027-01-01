# MatrixFlow Distributed Storage and Model Cache

**Status:** Initial local storage engine and unit tests pass on GitHub-hosted Ubuntu x86-64 and ARM64. Remote replication and failover are not yet qualified.

This subsystem provides durable file/chunk semantics to the existing MatrixFlow worker pool and handover controller. It is not a new networking stack and does not make a temporary GitHub runner's local disk permanent.

## First milestone

blob_store.py implements a standard-library-only content-addressed store:
- 16 MiB default chunks, independently verified by SHA-256.
- SQLite metadata using WAL and synchronous FULL.
- Content-addressed chunk files and deduplication.
- Missing-chunk manifests for resumable transfers.
- Whole-file verification before a blob is marked complete.
- Atomic reconstruction and local primary-to-standby replication.

Run:
    python3 -m unittest discover -s experiments/distributed_storage -p 'test_*.py' -v

## Target architecture

1. Storage engine: content-addressed chunks and manifests.
2. Storage node service: bounded named operations over the existing authenticated MatrixFlow MuxTunnel stream.
3. Replication manager: copies missing chunks to standby and records durable acknowledgements.
4. Failover integration: generation/lease fencing prevents an old primary from accepting writes after promotion.
5. Model cache gateway: resumable model acquisition and authenticated worker retrieval.
6. Optional Squid proxy: outbound proxying and cacheable HTTP resources; MatrixFlow's explicit model cache remains authoritative for model payloads.

A normal Squid CONNECT tunnel does not decrypt HTTPS payloads. It therefore cannot conventionally cache encrypted Hugging Face model bodies. The MatrixFlow model-cache client must store and serve those bytes explicitly.

## Persistence boundaries

- Runner-local data survives process replacement only while that runner's disk exists.
- A second live runner protects against one node loss only after it has acknowledged and verified every required chunk.
- GitHub Actions artifacts can carry bounded checkpoints between jobs, subject to retention and storage limits; they are not an unlimited permanent object store.
- If the entire runner cohort disappears, runner-local replicas disappear too. Fleet-wide durability needs an explicit independent durable object-store adapter.

## Security

Reuse the existing authenticated MatrixFlow reverse-link/MuxTunnel fabric. Bind each operation to the authenticated worker identity. Use named operations only, with strict frame/chunk/blob quotas. Verify digests before acknowledging writes. Fence stale controller generations and storage leases. Never put model tokens in manifests, logs or artifacts.

## Next qualification

Two-store replication, process restart/resume, primary-loss promotion, replacement-worker retrieval, then x86-64 and ARM64 hosted tests. Add real model acquisition only after storage and handover pass.


## Hosted foundation result

GitHub Actions run 53117017532 passed on both Ubuntu 24.04 x86-64 and Ubuntu 24.04 ARM64. Each architecture ran all seven unit tests successfully. This qualifies the storage primitive across the two supported runner architectures; it does not yet qualify network replication, durable handover, or model-download proxying.
