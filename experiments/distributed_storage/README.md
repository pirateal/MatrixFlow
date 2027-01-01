# MatrixFlow Distributed Storage and Model Cache

**Status:** Local content-addressed storage passed on Ubuntu x86-64 and ARM64. A named storage service is now integrated with the existing authenticated hardware-pool MuxTunnel sessions. Three-node MuxTunnel replication and primary-loss retrieval are covered by tests. The eight-worker live swarm qualification is in progress; do not treat it as passed until the workflow reports success.

This subsystem provides a SAN-style distributed **file volume** to MatrixFlow workers and the controller. It is not a kernel-mounted block device, iSCSI target, Fibre Channel SAN, FUSE mount, or POSIX shared filesystem.

## Architecture

1. **Storage engine — `blob_store.py`.** SQLite metadata with WAL and synchronous FULL; SHA-256 content-addressed chunks; deduplication; resumable chunk manifests; whole-file verification; atomic reconstruction; immutable completed blobs; verified chunk reads.
2. **Storage node — `storage_service.py`.** Every hardware-pool worker serves its local BlobStore through one exact named MuxTunnel stream. The service does not create a public listener.
3. **Controller client and volume.** The controller opens a stream to the selected authenticated worker and performs bounded storage RPCs. The volume supports an explicit primary plus one or more replicas and verified failover reads.
4. **Replica acknowledgement.** The target receives missing chunks, finalizes the blob, and recomputes the whole-file digest. The controller receives an acknowledgement only after target verification succeeds.
5. **Model cache gateway (next stage).** A download/cache manager will acquire upstream model bytes, make resumable chunks, and serve registered model artifacts to replacement workers without re-downloading.

## Current protocol

The storage stream metadata is exactly:

```python
{"kind": "storage-node", "protocol": "matrixflow-storage-v1"}
```

Only these named operations are accepted: `ping`, `begin_blob`, `manifest`, `put_chunk`, `get_chunk`, `finalize`, and `verify`.

- Control frames are limited to 64 KiB.
- Individual chunks are limited to 16 MiB.
- Chunk and whole-file SHA-256 values are checked.
- The transport is the existing authenticated worker TLS session and MuxTunnel.
- Worker identity is bound by the already-authenticated session, not by a worker-supplied identity field.
- Workers do not accept arbitrary inbound services, shell commands, or host/port forwarding through this storage API.

## Tests and workflows

Run local storage tests:

```bash
python3 -m unittest discover -s experiments/distributed_storage -p 'test_*.py' -v
```

`matrixflow-distributed-storage.yml` tests the storage engine and MuxTunnel storage service on Ubuntu 24.04 x86-64 and ARM64.

`matrixflow-swarm-storage.yml` provisions four x86-64 and four ARM64 workers over the existing reverse-link controller. It first exercises the hardware pool, then writes a synthetic model-cache fixture to an active worker, replicates it to two standby workers, and reads it back from replicas only. The test intentionally uses a synthetic fixture; it is not a download of a real public or private LLM model.

## Persistence and failure boundaries

- A worker's local cache lives on that runner's disk and is lost when the runner is destroyed.
- A replica protects against the loss of an individual worker only after that replica has acknowledged and verified all chunks.
- Replicas on GitHub-hosted runners are still ephemeral. If the whole runner cohort ends, those replicas disappear too.
- GitHub Actions artifacts can transfer bounded checkpoints between jobs, within the service's retention and storage limits. They are not an unlimited permanent SAN.
- Long-lived model caching therefore requires the next independent durable-object-store adapter, or a separately operated always-on storage pool, plus controller generation/lease fencing during failover.

## Model download and proxying

The MatrixFlow model-cache manager must explicitly download, hash, store and serve model files. A conventional Squid HTTPS CONNECT proxy cannot inspect encrypted Hugging Face model response bodies for caching. Squid can still provide outbound proxying and cache eligible plaintext/cacheable HTTP resources; the MatrixFlow chunk store remains authoritative for model payloads.

No Hugging Face tokens or model credentials belong in blob metadata, manifests, logs or GitHub artifacts.

## Remaining engineering work

1. Finish and pass the eight-worker x86/ARM storage qualification, including active-node loss and replica-only retrieval.
2. Fix and qualify storage placement, replica health, quorum policy, storage worker registration and controller takeover fencing using the existing pool manager / handover controller.
3. Add a real model acquisition gateway: upstream authentication, resumable ranged downloads, model metadata/index, verified retrieval and safe credential handling.
4. Add manifest pagination and streaming/list operations for very large models and large model collections.
5. Add an optional durable object-store adapter so cached models survive the end of an entire GitHub runner cohort.
6. Add cache policy: model version identity, deduplication, quota, eviction, pinning, and content-retention rules.
7. Add measurements for transfer throughput, replication overhead, read latency, storage capacity and recovery time on mixed x86/ARM workers.

The existing MatrixFlow network is reused. Do not add another overlay/VPN or expose a general-purpose file server.
