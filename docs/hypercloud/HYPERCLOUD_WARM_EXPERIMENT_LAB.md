# HyperCloud Warm Experiment Lab

**Branch:** \`matrixflow-hypercloud-warm-lab-v1\`  
**Base:** \`matrixflow-hypercloud-virtualization-v1\`  
**Status:** first local warm-cache/runtime prototype; x86-64 and ARM64 qualification pending.  
**Main:** untouched.

## Objective

Stop rebuilding the experimental environment for every inference experiment. HyperCloud should maintain a warm pool of worker environments, verified model artifacts, resident inference servers, and stable private proxy routes. An experiment should normally change a slot's model/runtime settings or routing, not recreate the entire worker fleet.

This extends the existing HyperCloud control plane, HardwarePool, QEMU manager, authenticated MuxTunnel, model manifest, replica gateway, and content-addressed storage. It must not introduce a second worker registry or a second network.

## Proposed warm-pool layout

Each persistent worker has:

- a worker-managed Linux environment with the required CPU runtime binaries and Python environment preinstalled;
- a persistent model-cache volume, addressed by SHA-256 and indexed by immutable model manifests;
- one or more named inference runtime slots (for example \`small-chat\`, \`qwen-7b\`, \`moe-capacity\`);
- a local SQLite runtime inventory and per-slot logs;
- an authenticated private MuxTunnel route to the existing HyperCloud control plane;
- the existing replica-gateway adapter, with a resident OpenAI-compatible proxy daemon to be added as a separate service integration.

The existing QEMU microVM manager supplies the guest lifecycle. The warm lab is intended to run inside a long-lived guest or on a worker host under the same authenticated worker lease. It does not bypass VM ownership, execution leases, or worker fencing. A guest or host environment is only considered persistent when its backing disk/cache is on storage that survives the worker/job lifecycle.

### Warm vs cold resources

| Resource | Keep warm? | Persistence rule |
|---|---|---|
| OS image and base environment | Yes | Reusable VM base image; experiment changes use a separate writable overlay |
| Python/runtime dependencies | Yes | Prebuilt environment stored on the persistent VM disk |
| llama.cpp CPU binaries | Yes | Build once per architecture/runtime revision; record version and build flags |
| Model files | Yes, on disk | SHA-256 content-addressed cache; immutable after verification |
| Model weights in RAM | Selectively | Keep only the chosen hot models loaded within each worker's RAM budget |
| Inference server processes | Yes | Named slots; leave healthy servers running between tests |
| Inference proxy | Yes (planned) | Wrap the existing replica-gateway adapter as a long-lived service; update routes independently of model process lifecycle |
| Experiment state and logs | Yes | Durable SQLite records and bounded per-slot logs |
| Failed experiment | Preserve evidence | Stop or quarantine only the failed slot; retain verified model files and healthy services |

A cache can hold many models on disk, but that does not mean all weights should be resident in RAM at once. The current hosted-runner qualification has roughly 16 GiB guest RAM per worker; actual warm model residency must be admitted against live free memory and other resident services. Do not treat the eight workers' aggregate RAM as one address space.

## First implementation in this branch

\`experiments/hypercloud/warm_lab.py\` provides:

1. A content-addressed per-worker model cache keyed by SHA-256.
2. Streaming size and digest verification during cache installation.
3. Re-verification before an existing cached model is reused.
4. Immutable model paths and manifest sidecars.
5. Named \`llama-server\` runtime slots persisted in SQLite.
6. Process launch without a shell, with explicit \`--n-gpu-layers 0\`.
7. Bind restrictions to loopback or a private/overlay IP; wildcard/public binds are rejected.
8. Health checking before a slot is marked ready.
9. Explicit slot status and stop operations, leaving model artifacts cached.

This first adapter accepts a local model file that has already been acquired. It does not yet download from Hugging Face, provision VMs, install system packages, dynamically rewrite gateway routes, or orchestrate all eight workers. Those are subsequent control-plane integrations, not capabilities to infer from this prototype.

## Example use on a persistent worker/guest

Set the root to a directory on the worker's persistent VM disk or durable host volume:

\`\`\`bash
export MATRIXFLOW_WARM_LAB_ROOT=/var/lib/matrixflow/warm-lab
export PYTHONPATH=experiments

# Install once after the model has been downloaded and its manifest prepared.
python -m hypercloud.warm_lab cache-install \\
  --manifest /etc/matrixflow/models/gemma3-1b.json \\
  --source /var/cache/model-downloads/gemma3-1b-q4.gguf

# Start a CPU-only server in a named slot.
python -m hypercloud.warm_lab start \\
  --slot small-chat \\
  --manifest /etc/matrixflow/models/gemma3-1b.json \\
  --source /opt/matrixflow/bin/llama-server \\
  --host 127.0.0.1 --port 12401 --threads 4 --context 4096

# Inspect all loaded slots and verified cached models.
python -m hypercloud.warm_lab status

# Stop only the selected runtime; its verified model remains cached.
python -m hypercloud.warm_lab stop --slot small-chat
\`\`\`

For a remote worker, bind the runtime to its assigned private MatrixFlow overlay address instead of loopback, and allow the route only through the existing authenticated service-port policy. Never expose llama.cpp RPC or model servers directly to the public internet. The existing `ReplicaGateway` is currently a library adapter, not yet a resident HTTP proxy daemon; that daemon must be integrated with the existing control plane before this becomes a complete client-facing service.

## Experiment workflow after warm-pool qualification

1. **Prepare once:** provision x86-64/ARM64 guest environments, build CPU-only runtimes, install Python dependencies, start the private proxy and worker services.
2. **Stage models:** download each approved immutable model revision once; verify its full artifact digest; distribute it to selected worker caches using the existing content-addressed storage/replication path.
3. **Warm selected slots:** load only the models that fit the worker's memory budget; record model digest, runtime build, context, thread count, endpoint and health.
4. **Change experiments in place:** add a slot, stop/restart one slot, change the selected model or thread/context settings, or update a gateway route. Do not rebuild unrelated environments.
5. **Retain failure evidence:** record the attempted configuration and logs; mark only the affected slot unhealthy; keep other slots and cached models available.
6. **Recover selectively:** restart the failed slot or use another compatible worker; preserve the previous known-good configuration for comparison.
7. **Reclaim intentionally:** unload cold models and stop idle guests only under an explicit pool policy. Do not let a benchmark workflow tear down the warm pool on exit.

## Integration work still required

- A worker-side warm-lab service under systemd, supervised by the existing host lease supervisor.
- A resident OpenAI-compatible proxy daemon that wraps the existing `ReplicaGateway` and reads current replica observations/endpoints from the existing control plane (no second worker registry).
- Durable worker-local model caches on real persistent disks; GitHub Actions temporary disks are not sufficient.
- Model acquisition by immutable repository revision and safe resumable download, followed by manifest digest verification.
- Model distribution through the existing blob store and verified replica mechanism.
- A resource-aware admission controller for RAM, CPU threads, model context/KV-cache reservation, disk capacity and port allocation.
- A typed desired-state record in the existing HyperCloud database, tied to the worker execution lease and VM identity.
- Gateway route registration/withdrawal through the existing private service routing; never accept arbitrary public endpoints.
- VM base-image/environment preparation and copy-on-write experiment overlays.
- Failure injection: kill one runtime, restart its supervisor, stop one guest, lose a worker lease, and verify that stale routes disappear without disturbing healthy slots.
- Full qualification on x86-64 and ARM64.

## Important persistence boundary

The eight-worker and VM tests so far use GitHub-hosted runners as the underlying machines. Those runner VMs disappear when their Actions jobs end. The existing VM checkpoint and content-addressed storage work can preserve stopped guest disks, but it does not preserve live process memory, a running llama-server, or an active network session across runner destruction. A true always-warm pool therefore needs long-lived worker hosts/VMs with persistent attached disks. Actions should qualify and update that pool, not act as the pool itself.

## Qualification

The new workflow \`.github/workflows/matrixflow-hypercloud-warm-lab.yml\` runs the cache and runtime lifecycle tests independently on Ubuntu x86-64 and ARM64. Passing these tests qualifies the local warm-cache/runtime component only; it does not qualify persistent VM hosting, eight-worker deployment, model download/distribution, or end-to-end inference routing.
