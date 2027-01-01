# MatrixFlow Distributed Storage and Model Cache

**Status:** The content-addressed storage engine passed Ubuntu x86-64 and ARM64 qualification. The first live eight-worker swarm test passed (four x86-64 + four ARM64 workers, task failover, 5 MiB primary-to-two-replica storage, replica-only retrieval and SHA-256 validation). The subsequent streaming model-cache gateway also passed earlier x86/ARM foundation tests. Worker-local materialization and the expanded multi-file model snapshot tests are implemented and currently awaiting their latest CI run.

This is a SAN-style distributed **file volume** exposed through MatrixFlow's authenticated hardware-pool network. It is not yet a kernel-mounted block device, iSCSI/Fibre Channel SAN, FUSE mount, or shared POSIX filesystem.

## Architecture

1. **Storage engine — `blob_store.py`.** SQLite metadata with WAL and synchronous FULL; SHA-256 content-addressed chunks; deduplication; resumable chunk manifests; whole-file verification; atomic reconstruction; immutable completed blobs; O(1)-indexed verified chunk reads.
2. **Storage node — `storage_service.py`.** Each hardware-pool worker serves its local BlobStore over one exact named MuxTunnel service. It exposes no new public listener.
3. **Controller volume.** `DistributedStorageVolume` selects a primary and explicit replica nodes. The controller opens authenticated streams to nodes and relays bounded data; there is no second network/overlay.
4. **Replica acknowledgement.** The target finalizes the blob and independently checks the whole-file digest. The controller acknowledges replication only after target verification succeeds.
5. **Worker-local materialization.** A controller can ask a node to reconstruct a verified model file beneath that worker's dedicated `materialized/` cache root. Relative paths are validated against traversal, and the worker returns a verified SHA-256 receipt. This provides a local file path for a model loader without downloading the source again.
6. **Model acquisition — `model_cache.py`.** `ModelCacheGateway` streams Hugging Face model files into the swarm, replicates them, and stores a small replicated model index listing each file's blob ID and digest.

## Current storage protocol

The named stream metadata is exactly:

```python
{"kind": "storage-node", "protocol": "matrixflow-storage-v1"}
```

Allowlisted operations are `ping`, `begin_blob`, `manifest`, `put_chunk`, `get_chunk`, `finalize`, `verify`, `put_blob_stream`, `export_blob`, `import_blob`, and `materialize`.

- Control frames are limited to 64 KiB; individual chunks are limited to 16 MiB.
- Manifests are paginated so a large model does not create an oversized control frame.
- Uploads stream over one MuxTunnel stream; the controller does not need a full temporary copy of a model.
- Replication pipes source chunks to the target over paired streams, verifying each chunk and the final whole-file digest.
- Interrupted uploads can resume from a storage-node missing-chunk bitmap. The upstream HTTP source is currently read again from its beginning after a controller restart; the node skips retransmission of chunks it already has. Selective HTTP Range resume is future work.
- Worker identity comes from the authenticated MuxTunnel session. The storage protocol does not accept arbitrary shell commands, host/port forwarding, or user-supplied worker identities.

## Hugging Face model cache API

The gateway uses the Python standard library; it does not require `huggingface_hub`.

```python
from storage_service import DistributedStorageVolume, StorageClient
from model_cache import HuggingFaceModelFile, ModelCacheGateway

# Construct StorageClient objects from the controller's authenticated MuxTunnel
# sessions, then pass the mapping into DistributedStorageVolume.
volume = DistributedStorageVolume(
    {"worker-x86": client_x86, "worker-arm": client_arm, "worker-arm-2": client_arm_2},
    replica_count=3,
)
gateway = ModelCacheGateway(volume)

# Prefer an immutable Hugging Face commit SHA for reproducible model identity.
spec = HuggingFaceModelFile(
    "organization/model-name",
    "0123456789abcdef0123456789abcdef01234567",
    "model-00001-of-00004.safetensors",
)
receipt = gateway.cache_file(
    spec, primary_node="worker-x86",
    replica_nodes=["worker-arm", "worker-arm-2"],
)

# A set of files (config, tokenizer, index and every required weight shard)
# can be cached and indexed together using cache_model_files(...).
# Its returned 'files' receipt can then be materialized on a worker:
local_files = gateway.materialize_model_files(receipt, "worker-arm")
```

The token is read from the controller environment variable `HF_TOKEN` by default. It is never written to blob metadata, model indexes, logs, or worker environment variables by this gateway. Use the minimum required Hugging Face token permissions and configure it as a protected controller secret.

The caller currently supplies the exact list of model files to cache. Automatic repository tree discovery and model-shard selection have not been implemented yet. The automated tests use deterministic in-memory HTTP responses; the CI workflow does not yet download a real public or gated LLM from Hugging Face. Use an immutable commit SHA rather than a moving branch name such as `main`: the revision is part of the blob identity.

## Tests and live qualifications

Run the local storage and model-cache suite:

```bash
PYTHONPATH=experiments/distributed_storage:experiments/network_node:experiments/hardware_pool \
  python3 -m unittest discover -s experiments/distributed_storage -p 'test_*.py' -v
```

`matrixflow-distributed-storage.yml` runs the storage tests on Ubuntu 24.04 x86-64 and ARM64.

`matrixflow-swarm-storage.yml` provisions four x86-64 and four ARM64 workers on the existing reverse-link controller. The first full live test is recorded in [GitHub Actions run 53117867611](https://github.com/pirateal/MatrixFlow/actions/runs/53117867611). It:
- authenticated all eight workers over the existing MatrixFlow tunnel;
- executed an active-worker loss and promoted a standby to finish the pending task;
- wrote a 5 MiB synthetic model-cache file to the promoted active worker;
- replicated the file to two standby workers with two verified replica acknowledgements;
- read the file from a standby replica only and verified its whole-file SHA-256.

That first live run is a synthetic storage qualification, **not** a real model download. The newer live workflow also tests worker-local materialization; it must complete successfully before that behaviour is described as live-swarm-qualified.

## Controller handover and durable state

MatrixFlow already has a separate controller/state handover track: branch `matrixflow-github-state-network-v1`, documented in `docs/hardware/MATRIXFLOW_GITHUB_STATE_NETWORK.md`. Its GitHub Branch Store provides dual-copy persistence for small, non-secret control/configuration objects (40 KiB per object) and has already passed a hosted x86-to-ARM worker handoff qualification. Keep that as the small control-plane state service; do not store model weights there.

The distributed model volume complements the existing handover system:
- model bytes and chunks live on worker storage nodes;
- model indexes and recovery pointers are small control-plane objects and can be published through the existing state store when the integration is brought together;
- a replacement controller can reconnect over the existing network and use a known model/revision identity to locate and verify replicas;
- do not introduce a second controller, VPN, heartbeat or handover service in this storage branch.

The two-branch GitHub state store is not a large-file store or independent disaster-recovery domain. A repository/account-level failure can affect both branches.

## Persistence and failure boundaries

- A worker's local cache is stored on that runner's local disk and disappears when that runner is destroyed.
- Verified replicas protect against loss of an individual worker while at least one replica worker remains alive.
- GitHub-hosted runners are still ephemeral. If the entire runner cohort ends, every runner-local replica disappears.
- GitHub Actions artifacts can transfer bounded checkpoints between jobs within service limits and retention; they are not an unlimited permanent SAN.
- A true durable cache across complete runner-cohort cycling requires an optional persistent object-store tier (for example, an S3-compatible bucket) or a separately operated always-on storage pool. That adapter is not implemented or enabled yet.

## Model download and proxying

The MatrixFlow gateway explicitly acquires, hashes, stores, replicates and serves model files. A conventional Squid HTTPS CONNECT proxy cannot inspect encrypted Hugging Face response bodies. Squid can still handle outbound proxying and eligible cacheable HTTP resources; MatrixFlow's content-addressed chunk store remains authoritative for model payloads.

No Hugging Face token, signed CDN URL, private key or credential belongs in a blob manifest, metadata, logs or GitHub artifact.

## Remaining work

1. Pass the latest x86/ARM tests for the worker materialization endpoint, safe path validation, multi-file manifest and current streaming path.
2. Pass the latest eight-worker run with the materialize operation included.
3. Integrate small model manifest pointers with the existing `matrixflow-github-state-network-v1` handover service, rather than building another coordinator.
4. Add automatic Hugging Face repository file discovery and selection of all shards referenced by safetensors/pytorch index files.
5. Add upstream HTTP Range resume so a replacement controller can retrieve only missing source byte ranges.
6. Add a durable optional S3-compatible object-store adapter so model bytes survive the end of an entire GitHub runner cohort.
7. Add capacity quotas, cache pinning/eviction, replica health, measured throughput, read latency, replication overhead and recovery time.

The existing MatrixFlow network and controller handover work remain the source of truth. No parallel overlay or general-purpose public file server is introduced.
