# MatrixFlow Distributed Storage and Model Cache

**Status:** The content-addressed storage engine, MuxTunnel storage service, streamed model-file gateway, multi-shard index, and worker-local materialization have passed the Ubuntu x86-64 and ARM64 foundation suite (15 tests on each architecture before the latest durable-archive tests were added). The first live eight-worker swarm qualification also passed: four x86-64 and four ARM64 workers, active-worker task failover, 5 MiB primary-to-two-replica storage, replica-only retrieval and SHA-256 verification. The optional S3-compatible durable archive is implemented and has a simulated full-runner-cohort replacement test; the latest expanded CI and live swarm runs are pending.

This is a SAN-style distributed **file volume** exposed through MatrixFlow's authenticated hardware-pool network. It is not yet a kernel-mounted block device, iSCSI/Fibre Channel SAN, FUSE mount, or shared POSIX filesystem.

## Architecture

1. **Storage engine — `blob_store.py`.** SQLite metadata with WAL and synchronous FULL; SHA-256 content-addressed chunks; deduplication; resumable chunk manifests; whole-file verification; atomic reconstruction; immutable completed blobs; indexed verified chunk reads.
2. **Storage node — `storage_service.py`.** Each hardware-pool worker serves its local BlobStore over one exact named MuxTunnel service. It exposes no new public listener.
3. **Controller volume.** `DistributedStorageVolume` selects a primary and explicit replica nodes. The controller opens authenticated streams to nodes and relays bounded data; there is no second network/overlay.
4. **Replica acknowledgement.** The target finalizes the blob and independently checks the whole-file digest. The controller acknowledges replication only after target verification succeeds.
5. **Worker-local materialization.** A controller can ask a node to reconstruct a verified model file beneath that worker's dedicated `materialized/` cache root. Relative paths are checked against traversal, and the worker returns a verified SHA-256 receipt.
6. **Model acquisition — `model_cache.py`.** `ModelCacheGateway` discovers files in a Hugging Face repository, resolves a moving branch/tag to an immutable commit SHA, selects weight shards plus configuration/tokenizer/index files, downloads them, and publishes a small model index. Multiple GGUF quantizations require an explicit `weight_patterns` selection.
7. **Durable object tier — `object_store.py`.** An optional S3-compatible archive stores deduplicated chunks by SHA-256 and publishes the blob manifest only after all chunks are stored. The controller can restore a complete blob onto a newly joined worker after the entire prior runner cohort disappears. Workers never receive object-store credentials.

## Current storage protocol

The named stream metadata is exactly:

```python
{"kind": "storage-node", "protocol": "matrixflow-storage-v1"}
```

Allowlisted operations are `ping`, `statfs`, `delete_blob`, `begin_blob`, `manifest`, `put_chunk`, `get_chunk`, `finalize`, `verify`, `put_blob_stream`, `export_blob`, `import_blob`, and `materialize`.

- Control frames are limited to 64 KiB; individual chunks are limited to 16 MiB.
- Manifests are paginated so large models do not create oversized control frames.
- Uploads stream over one MuxTunnel stream; the controller does not need a full temporary copy of a model.
- Replication pipes source chunks to the target over paired streams, verifying each chunk and the final whole-file digest.
- Interrupted uploads resume from a storage-node missing-chunk bitmap. When a partial blob has a fixed whole-file SHA-256 and size, the model gateway now requests only contiguous missing byte ranges from Hugging Face, validates every HTTP 206 `Content-Range`, streams those ranges directly through the existing MuxTunnel, and requires whole-file verification before replication. If the upstream ignores Range, the gateway falls back to the existing sequential streaming path; it never treats a partial blob as complete.
- Worker identity comes from the authenticated MuxTunnel session. The storage protocol does not accept arbitrary shell commands, host/port forwarding, or user-supplied worker identities.

## Hugging Face model cache API

The gateway uses the Python standard library for upstream requests; `boto3` is only needed when the optional S3-compatible durable archive is enabled.

```python
from storage_service import DistributedStorageVolume, StorageClient
from model_cache import ModelCacheGateway

# Construct StorageClient objects from the controller's authenticated MuxTunnel
# sessions. Use active/standby placement from the existing pool manager.
volume = DistributedStorageVolume(
    {"worker-x86": client_x86, "worker-arm": client_arm, "worker-arm-2": client_arm_2},
    replica_count=3,
)

# Optional durable tier; controller-only credentials are read from its environment.
from object_store import S3CompatibleObjectStore
durable = S3CompatibleObjectStore.from_environment()
gateway = ModelCacheGateway(volume, durable_store=durable)

receipt = gateway.cache_huggingface_model(
    "organization/model-name",
    revision="main",  # resolved to an immutable commit SHA in the receipt
    primary_node="worker-x86",
    replica_nodes=["worker-arm", "worker-arm-2"],
    max_total_bytes=80 * 1024**3,  # optional pre-download storage guard
)

# Materialize every model file on a worker before starting its model loader.
local_files = gateway.materialize_model_files(receipt, "worker-arm")
```

For R2, install `boto3` only in the controller environment and configure these protected environment variables:

- `MATRIXFLOW_OBJECT_STORE_ENDPOINT`: `https://<ACCOUNT_ID>.r2.cloudflarestorage.com`
- `MATRIXFLOW_OBJECT_STORE_BUCKET`: the selected R2 bucket
- `MATRIXFLOW_OBJECT_STORE_ACCESS_KEY_ID`
- `MATRIXFLOW_OBJECT_STORE_SECRET_ACCESS_KEY`
- Optional `MATRIXFLOW_OBJECT_STORE_SESSION_TOKEN`
- Optional `MATRIXFLOW_OBJECT_STORE_REGION` (defaults to `auto`)

The same adapter accepts an AWS S3 or other S3-compatible endpoint. Create a bucket-scoped object read/write credential and store it as a protected controller secret; do not place it in worker job variables, repository files, blob metadata, logs or GitHub artifacts. The controller streams chunks from a live storage node into the archive one bounded chunk at a time. Chunks are content-addressed, so identical chunks across files/revisions are stored once. The immutable manifest is published last; an incomplete archive is never advertised as a complete model file.

Hugging Face tokens are read from `HF_TOKEN` by default. They are only attached to the controller's upstream HTTPS request and are never written to blob metadata, model indexes, logs, worker environment variables or object keys.

The automated tests use deterministic in-memory HTTP responses and a fake S3-compatible API. The CI workflow does not yet download a real public or gated LLM from Hugging Face or access a real R2/AWS bucket. Real provider credentials and an initial bucket setup are needed before that final integration check.

## Tests and live qualifications

Run the storage, model-cache and archive suite:

```bash
PYTHONPATH=experiments/distributed_storage:experiments/network_node:experiments/hardware_pool \
  python3 -m unittest discover -s experiments/distributed_storage -p 'test_*.py' -v
```

`matrixflow-distributed-storage.yml` runs the local tests on Ubuntu 24.04 x86-64 and ARM64.

`matrixflow-swarm-storage.yml` provisions four x86-64 and four ARM64 workers on the existing reverse-link controller. The first full live test is recorded in [GitHub Actions run 53117867611](https://github.com/pirateal/MatrixFlow/actions/runs/53117867611). It authenticated all eight workers, exercised active-worker loss and standby promotion, wrote a 5 MiB synthetic cache file, replicated it to two standby workers, and verified a replica-only readback. It did not download a real model. The newest workflow run adds worker-local materialization and must complete before that addition is described as live-swarm-qualified.

The latest foundation tests for automatic model discovery passed on both x86-64 and ARM64 in [run 53119540150](https://github.com/pirateal/MatrixFlow/actions/runs/53119540150): 15 tests per architecture, including immutable commit resolution, multi-shard selection and GGUF quantization selection. The durable object archive tests were added after that run and are awaiting the latest CI result.

## Controller handover and durable state

MatrixFlow already has a separate controller/state handover track: branch `matrixflow-github-state-network-v1`, documented in `docs/hardware/MATRIXFLOW_GITHUB_STATE_NETWORK.md`. Its GitHub Branch Store provides dual-copy persistence for small, non-secret control/configuration objects (about 40 KiB per object). Keep that as the small control-plane state service; do not store model weights there.

The distributed model volume complements the existing handover system:
- Model bytes and chunks live on worker storage nodes for fast local retrieval.
- Model indexes, replica locations and recovery pointers are small control-plane objects and can be published through the existing state store when the integration is brought together.
- The optional S3-compatible tier is the durable byte store across an entire GitHub runner cohort rotation.
- A replacement controller reconnects over the existing network, reads the small control-plane pointer, restores any missing cache blob from object storage, and materializes it on new worker nodes.
- Do not introduce a second controller, VPN, heartbeat or handover service in this storage branch.

## Persistence and failure boundaries

- Worker-local cache and worker replicas survive an individual worker loss only while at least one replica remains alive.
- GitHub-hosted runner disks are ephemeral. If the entire runner cohort ends, every runner-local replica disappears.
- The small GitHub Branch Store preserves control-plane metadata, not multi-gigabyte weight files.
- GitHub Actions artifacts can transfer bounded checkpoints within service limits and retention; they are not an unlimited mounted SAN.
- The optional object archive is the mechanism intended to preserve model chunks across whole-cohort turnover. It is implemented and unit-tested with a fake S3 API, but no real bucket has yet been configured or live-tested.

## Model download and proxying

MatrixFlow explicitly acquires, hashes, stores, replicates and serves model files. A conventional Squid HTTPS CONNECT proxy cannot inspect encrypted Hugging Face response bodies. Squid can still handle outbound proxying and eligible cacheable HTTP resources; the MatrixFlow content-addressed chunk store remains authoritative for model payloads.

No Hugging Face token, signed CDN URL, object-store secret, session token or private key belongs in a blob manifest, metadata, logs or GitHub artifact.

## Remaining work

1. Pass the latest x86/ARM tests for the durable object archive and full runner-cohort replacement simulation.
2. Pass the latest eight-worker live run with materialization.
3. Configure a bucket-scoped S3-compatible object store and run a real archive/restore check against it.
4. Integrate small model manifest pointers with the existing `matrixflow-github-state-network-v1` handover store, rather than building another coordinator.
5. Add upstream HTTP Range resume so a replacement controller requests only missing source byte ranges.
6. Add storage quotas, cache pinning/eviction, replica health, measured throughput, read latency, replication overhead and recovery time.

The existing MatrixFlow network and controller handover work remain the source of truth. No parallel overlay or general-purpose public file server is introduced.


## Selective HTTP Range recovery (2027-01-02)

`ModelCacheGateway.cache_file" now detects an incomplete primary-worker blob and resumes it from the missing-chunk manifest when the original upload fixed a whole-file SHA-256 and total size. Adjacent missing chunks are coalesced into one HTTP Range request. Each response must be HTTP 206 with an exact `Content-Range" and matching byte count; the storage node then finalizes and verifies the complete file before replicas or the optional durable archive are updated.

The deterministic regression test interrupts a 91,337-byte synthetic model after its first 8 KiB chunk, then verifies that the gateway requests only the remaining byte range, uploads the 11 missing chunks, and obtains identical whole-file SHA-256 receipts from all three storage workers. The test uses an in-memory HTTP response and local MuxTunnel peers; it does not download a real model from Hugging Face.


## Model cache policy index (2027-01-02)

`model_cache_policy.py` adds an optional controller-side SQLite policy catalog. It stores only model identity, verified digest, worker residency, pin state, last-access time, replica health and worker capacity/latency measurements; model bytes remain in the existing worker BlobStores.

The gateway accepts `cache_index=ModelCacheIndex(path)`. Successful cache receipts (including resumed downloads and cache hits) are registered automatically. The index supports:

- **Pinning:** `index.pin(blob_id, node, True)` protects a worker-local copy from LRU eviction planning.
- **LRU accounting:** `touch(blob_id, node)` updates worker-local access time.
- **Quota planning:** `set_node_policy(node, quota_bytes=..., measured_used_bytes=...)` followed by `eviction_plan(node, incoming_bytes=...)` returns the oldest unpinned healthy entries needed to satisfy the configured quota.
- **Replica health:** `mark_replica_health(blob_id, node, healthy)` and `healthy_nodes(blob_id)` exclude failed replicas and unhealthy workers from eligible residency.
- **Placement ranking:** `rank_nodes(required_bytes=...)` filters workers without sufficient measured free capacity and ranks remaining workers by measured latency, then remaining capacity.

Example:

```python
from model_cache_policy import ModelCacheIndex
from model_cache import ModelCacheGateway

policy = ModelCacheIndex("/var/lib/matrixflow/model-cache-policy.sqlite3")
gateway = ModelCacheGateway(volume, durable_store=durable, cache_index=policy)

# After a cache receipt has registered its primary and replicas:
policy.pin(receipt["blob_id"], "worker-x86", True)
policy.set_node_policy(
    "worker-x86", quota_bytes=100 * 1024**3,
    measured_used_bytes=84 * 1024**3, latency_ms=4.2,
)
plan = policy.eviction_plan("worker-x86", incoming_bytes=20 * 1024**3)
```

**Safety boundary:** eviction currently produces an auditable plan; it does not delete worker data automatically. A caller must perform deletion through an authenticated storage-node operation and then call `forget_replica` only after remote deletion is confirmed. Capacity and latency values are operator/runtime measurements, not guessed from GitHub runner labels. The index is optional and does not create a second network service or store credentials.


## Authenticated capacity telemetry and safe eviction (2027-01-02)

The storage service now exposes two bounded operations over the existing authenticated MuxTunnel stream:

- `StorageClient.disk_usage()` requests filesystem `statvfs`-style totals from the worker's storage filesystem. `ModelCacheIndex.refresh_node_capacity(client, quota_bytes=...)` records the measured used bytes and an operator-configured quota. If no quota is supplied, the measured filesystem total is used as the quota.
- `StorageClient.delete_blob(blob_id)` removes one blob's manifest and chunk references on that worker. The worker deletes a content-addressed chunk file only after its SQLite reference check confirms no remaining blob refers to it. Chunks shared by another blob are retained.

`ModelCacheIndex.evict_replica(client, blob_id)` is the policy-controlled deletion path. It refuses pinned copies, unhealthy copies, and any deletion that would remove the last known healthy replica. The remote worker must confirm deletion before the controller removes the residency record. The LRU planner also excludes the last healthy copy, so a plan cannot propose deleting the only known healthy copy. `ModelCacheIndex.recover_replica(source_client, target_client, blob_id)` streams a replacement from a known healthy source using the existing worker-to-worker replication path, verifies the target's full digest and size, and only then records its residency.

The BlobStore serializes chunk publication and deletion/garbage reclamation with a process-local re-entrant lock. Run one BlobStore writer process per storage root (the normal StorageNode deployment); do not share one root between independent writer processes. This lock is not a distributed lock. The protocol still does not expose arbitrary filesystem paths or shell commands.

Capacity telemetry is real filesystem usage, not just model-cache accounting. It can include unrelated files on the same filesystem, so quota configuration remains an operator policy. The new tests exercise authenticated worker telemetry, shared-chunk retention, actual orphan chunk reclamation, pin protection, and last-healthy-replica protection using local MuxTunnel peers; they do not yet constitute a live multi-runner storage eviction qualification.


Replica recovery is deterministic and controller-driven: first identify a healthy source from the policy index, then call `recover_replica` with authenticated source/target StorageClients. If the source fails digest verification it is marked unhealthy and recovery aborts; the method never promotes an unverified target. It does not yet run as a background repair daemon or autonomously choose replacement workers.


## Replica health audits and bounded repair scheduling (2027-01-02)

`ModelCacheIndex.audit_replicas(clients, blob_ids=None)` performs a controller-initiated health pass over indexed copies. It checks that each supplied StorageClient identifies the expected worker, pings the worker, and verifies the blob's complete digest and size against the catalog. An unreachable worker is marked unavailable in node policy; a digest/size failure marks that individual replica unhealthy. A successful later ping restores node availability, but the replica still has to pass its own verification.

`recovery_plan(clients, max_repairs=16)` creates a bounded, inspectable plan using known healthy source copies and target workers with measured capacity. It excludes every node already recorded for that blob, including unhealthy copies, so the scheduler will not overwrite a potentially damaged local object. `run_recovery_cycle(clients, max_repairs=16)` executes the plan through the verified replication path and records each success or failure. A replacement enters the healthy catalog only after the target independently verifies the complete content.

This is an explicit controller-invoked repair cycle, not a background daemon. Operators should run audits periodically and invoke a bounded repair cycle after checking the plan. It does not yet provide continuous timers, exponential backoff, alerting, or durable repair-job leases. A lost node's stale local files are not remotely deleted by the scheduler.
