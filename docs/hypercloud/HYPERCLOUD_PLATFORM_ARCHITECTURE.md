# MatrixFlow Hypercloud — Platform Architecture and Build Plan

**Status:** Foundation specification on an isolated experimental branch. This document composes existing MatrixFlow subsystems; it does not claim a production cloud service is deployed.

## 1. Definition

**Hypercloud** is the distributed computing environment built on MatrixFlow. It combines a pool of heterogeneous CPU workers, a routed virtual network, distributed content-addressed storage, model/runtime caching, and task-oriented AI services behind one control plane and operator console.

The design goal is to make a collection of independent machines behave like one managed computing fabric without pretending that the machines share physical memory or a single processor. Each worker remains an ordinary Linux host or ephemeral runner. MatrixFlow supplies identity, discovery, routing, placement, leases, data movement, recovery and observability.

The first implementation target is CPU-first Ubuntu x86-64 and ARM64. GPU acceleration is an optional later worker capability, not a prerequisite.

## 2. Existing building blocks to reuse

| Hypercloud service | Existing MatrixFlow implementation | Current boundary |
|---|---|---|
| Worker inventory and compute pool | `experiments/hardware_pool/worker.py`, `pool_manager.py`, `pool_fabric.py` | Eight-worker registration, capability scheduling, leases and standby promotion have prior hosted qualification. The pool is not yet a general production scheduler. |
| Virtual network and service routing | `experiments/network_node/routed_device.py`, `tun_mux_overlay.py`, `tcp_mux.py`, reverse-link controller | Authenticated user-space service routing and four-runner routed stream qualification pass. Kernel TUN and controller HA remain separate qualifications. |
| Distributed file storage | `experiments/distributed_storage/blob_store.py`, `storage_service.py` | Content-addressed chunks, integrity verification, named storage RPC and replica tests exist. Runner-local replicas are ephemeral; this is not a POSIX filesystem or block SAN. |
| Agent and model execution | `experiments/agent_network/`, `experiments/embodied_intelligence/` | Default-deny task protocol and embodied perception relay exist. Full scene reasoning, model scheduling and autonomous control are not yet complete. |
| Operator experience | MatrixFlow Swarm Deck and embodied operator console | Existing consoles provide useful status and observation surfaces; Hypercloud needs one consolidated service view. |

Do not create a second VPN, network overlay, worker pool, storage engine or agent protocol when an existing component can be extended.

## 3. Logical architecture

```text
                    MATRIXFLOW HYPERCLOUD
              ┌─────────────────────────────────┐
              │       Operator / API Layer      │
              │  Swarm Deck · CLI · task API    │
              └────────────────┬────────────────┘
                               │
              ┌────────────────▼────────────────┐
              │       Hypercloud Control        │
              │ identity · registry · policy    │
              │ scheduler · leases · health     │
              │ placement · events · recovery   │
              └───────┬──────────┬───────────────┘
                      │          │
          ┌───────────▼───┐  ┌───▼────────────────┐
          │ Routed Fabric │  │ Storage / Cache    │
          │ virtual IPs   │  │ blobs · replicas   │
          │ Mux / HTTPS   │  │ manifests · models │
          └───────┬───────┘  └───┬────────────────┘
                  │              │
          ┌───────▼──────────────▼────────────────┐
          │          Heterogeneous Workers        │
          │ x86-64 · ARM64 · CPU first · optional │
          │ GPU / AI / storage / network roles    │
          └───────────────────────────────────────┘
```

The control plane decides *who may do what and where*. The data plane moves bounded task and storage payloads over already authenticated worker sessions. Applications address named MatrixFlow services, not ephemeral runner IP addresses or transport details.

## 4. Core control-plane objects

Use versioned, validated records. Keep the first version small and map it onto existing pool and routed-device state rather than duplicating it.

- **Node:** stable logical worker ID, authenticated principal, architecture, CPU/cache/memory inventory, capabilities, software versions, lifecycle state and current generation.
- **Service:** named capability such as `compute.fp4.vector_add`, `storage.blob.v1`, `vision.detect.v1` or `agent.reason.v1`; protocol version, resource requirements and policy.
- **Task:** task ID, service, input manifest/digest, constraints, deadline, idempotency key, attempt count and audit correlation ID.
- **Lease:** worker ID, generation, opaque lease token, expiry and heartbeat sequence. Results are accepted only from the current lease holder.
- **Artifact:** immutable content digest, size, chunk manifest, media/type metadata, provenance and retention policy.
- **Route:** virtual destination, named service, authenticated target node, allowed source roles and route generation.
- **Event:** append-only state transition with timestamp, actor, correlation ID and bounded structured detail.

Do not expose lease tokens, tunnel bearer credentials, OIDC tokens or model-provider credentials in status output, artifacts, logs or operator-visible summaries.

## 5. Worker lifecycle

1. A worker starts with a minimal, explicitly configured runtime.
2. It authenticates through the existing MatrixFlow reverse-link/TLS identity flow.
3. It registers inventory and a default-deny capability list.
4. The control plane assigns active or standby role and grants only named service routes.
5. The worker advertises readiness only after required local services pass health checks.
6. Tasks are placed using capability, architecture, memory/cache requirements, locality and current load.
7. A task starts only after a lease is granted. The worker returns a bounded result plus digest.
8. The controller verifies lease generation, result schema and digest before committing completion.
9. Heartbeat loss withdraws routes and expires leases. Eligible tasks are retried within bounded policy.
10. On worker replacement, immutable artifacts and model caches are recovered from verified replicas or reacquired from their source.

A worker must never receive arbitrary shell execution as a consequence of joining the pool. New capabilities are explicit, versioned task handlers.

## 6. Scheduling and placement

Start with deterministic scheduling, not a complex optimizer.

1. Filter by authenticated online status and declared capability.
2. Enforce hard requirements: architecture, memory, accelerator, software ABI and policy.
3. Prefer data locality when input artifacts already exist on a worker or its storage peer.
4. Consider cache size and measured throughput for cache-sensitive MatrixFlow workloads.
5. Balance active capacity and reserve warm standby capacity for recovery.
6. Issue a lease with a finite deadline and bounded retry budget.
7. Record why each candidate was accepted or rejected so placement is explainable.

For MatrixFlow circuit and tensor experiments, benchmark scalar CPU, cache-blocked, fused-tile and multidimensional implementations on the same worker inventory. Never infer performance from advertised CPU model alone; record actual guest-visible cache topology and measured results.

## 7. Storage and model cache

Use the existing content-addressed chunk store and named MuxTunnel storage service.

- Content identity is SHA-256 over the complete artifact; chunks are independently verified.
- A replica counts only after finalization and full digest verification.
- A task references immutable artifact digests, not mutable file paths.
- Model metadata includes model ID, exact revision, quantization, format, size, source and digest.
- Credentials are supplied only at acquisition time and are never stored in manifests or logs.
- Cache policy adds pinning, quotas, eviction, replica placement and retention.
- Runner-local storage is a cache, not durable storage. Add a separately qualified durable object-store adapter before claiming persistence across the loss of the whole runner cohort.
- Do not claim a mounted shared filesystem or block SAN; the current interface is a distributed file-volume API.

## 8. Network and security

Reuse the MatrixFlow routed device and authenticated MuxTunnel fabric. Prefer direct transport only when it has been measured healthy; otherwise use the reverse relay, with HTTPS as a bounded fallback. Direct UDP is an optimization, not a dependency.

Security invariants:

- Authenticate node identity before registry, route or task operations.
- Bind the RPC principal to the authenticated transport session; ignore caller-supplied worker identity.
- Default deny: only explicitly registered service names, ports, message types and task capabilities are accepted.
- Bound message size, queue depth, in-flight work, stream count, retries and deadlines.
- Fence stale worker/controller generations; reject late results and stale leases.
- Separate control-plane credentials from data-plane payloads.
- Audit task dispatch, route changes, replica acknowledgements, failover and operator actions.
- Keep temporary CI tunnels short-lived and private. No permanent Cloudflare ingress or public service is part of this foundation.
- No Tailscale, general-purpose proxy, remote shell or arbitrary host/port forwarding.

## 9. Hypercloud service API — initial shape

The first API should be a small internal Python interface, then a versioned RPC over the existing fabric:

- `nodes.list()` — inventory and health, with secrets redacted.
- `services.list()` — registered service capabilities and versions.
- `tasks.submit(service, input_artifact, requirements, deadline)` — validate and enqueue a typed task.
- `tasks.status(task_id)` — queued, leased, running, completed, failed or expired.
- `artifacts.put(stream, metadata)` / `artifacts.get(digest)` — verified content-addressed transfer.
- `routes.list()` — currently authorized service routes.
- `events.query(correlation_id)` — bounded operational history.

This is an interface target, not a claim that these public methods are already implemented. Keep adapters around the existing pool manager and storage volume so the current tested protocols remain authoritative.

## 10. Delivery milestones and acceptance gates

### H0 — Foundation and inventory
- Keep this architecture in an isolated branch.
- Map existing pool, network, storage and agent interfaces.
- Add a cross-subsystem integration test harness.
- Report current component health without credentials.

### H1 — Unified node and service registry
- Build a thin Hypercloud facade over the existing authenticated pool and routed-device registries.
- Register a worker once and expose its named services consistently.
- Reject duplicate/stale generations and unauthorized service advertisements.
- Test x86-64 and ARM64.

### H2 — End-to-end compute task
- Submit a bounded FP4 task through the Hypercloud API.
- Schedule it to a remote worker, lease it, execute it, verify the digest and retrieve the result.
- Kill the worker after claim; recover the lease and complete on a promoted standby.
- Preserve a complete event trace.

### H3 — Data-local task and model cache
- Place an immutable artifact on a primary and verified replicas.
- Schedule a task where the artifact is local.
- Remove the primary and retrieve from a verified replica.
- Measure bytes transferred, cache hit ratio, transfer time and recovery time.

### H4 — Multi-service application
- Route compute, storage and an AI inference worker through the same node/service registry.
- A task may read a stored input, invoke a named AI or compute service, and write a result artifact.
- Enforce capability policy and bounded resource use at every stage.

### H5 — Controller durability and operator console
- Qualify controller replacement with generation fencing and durable state.
- Add one Hypercloud view for nodes, services, tasks, routes, storage replicas and failures.
- Keep operator actions auditable and explicitly authorized.

### H6 — Persistent deployment
- Only after CI qualification, deploy to user-controlled persistent Ubuntu x86-64/ARM64 hosts.
- Add durable object storage, stable authenticated ingress, backups, upgrades and monitoring.
- Treat production credentials and public exposure as a separate security review.

## 11. Immediate engineering sequence

1. Build the thin facade over `HardwarePool`, `MatrixFlowRoutedDevice` and `DistributedStorageVolume`; do not fork their state machines.
2. Add a single node/service registration contract and tests for generation fencing and capability allowlists.
3. Implement one end-to-end remote FP4 task through that facade.
4. Extend the same task to read an input artifact and write its verified output to distributed storage.
5. Add a small status snapshot for the existing Swarm Deck.

The first demonstration should be deliberately modest and measurable: submit one FP4 computation, execute it on a selected remote x86-64 or ARM64 worker, store its result, retrieve it from a replica, and show the complete trace in one operator view.

## 12. What Hypercloud is not yet

Hypercloud is not currently a production public cloud, Kubernetes replacement, shared-memory computer, physical FPGA fabric, POSIX network filesystem, block SAN, or guaranteed always-on service. GitHub-hosted runners are experimental ephemeral workers. The milestones above must be passed independently before any broader claim is made.
