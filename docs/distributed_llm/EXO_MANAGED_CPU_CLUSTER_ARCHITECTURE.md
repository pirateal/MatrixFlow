# MatrixFlow exo Managed CPU Cluster Architecture

Status: design and test plan; not yet a verified failover implementation.

## Why the first exo attempt failed

Run 52753930338 brought up exo on workers 02, 03, and 04, but no worker completed the MatrixFlow authenticated join. The controller did publish a rendezvous record. The worker-side call to `find_rendezvous` rejected the published `ws://` endpoint because the worker command omitted `--allow-plain-ws`. The reverse bridge requires the separate pinned inner TLS fingerprint when this mode is enabled. The corrected test invocation now includes `--allow-plain-ws`.

This was a control-plane join failure, not a model-loading or inference failure. No token-speed result was produced.

## Target topology

Separate control plane from compute plane. Do not make worker-01 both the manager and an ordinary exo worker.

```text
                    User / benchmark client
                              |
                    Manager API / scheduler
                              |
                Active manager + router service
                              |
              authenticated MatrixFlow transport
                 /            |             \
             worker-01     worker-02      worker-03 ... worker-N
                 \            |             /
                     exo CPU execution fabric
                              |
                     model placement / metrics

              Standby manager (hot/warm standby)
                    | replicated control state
                    +---- fenced takeover on lease expiry
```

### Components

1. **Manager API** — owns cluster membership, desired model, model placement request, benchmark lifecycle, and result collection. Exposes health and status endpoints. It does not need to hold model weights.
2. **Router** — authenticated, allowlisted worker-to-worker transport. Workers establish outbound connections; the router provides explicit routes and a relay fallback. No dependency on multicast discovery for manager or worker registration.
3. **Worker agent** — starts exo, registers a stable worker ID, reports CPU/RAM/cache/architecture, exo version, health, and model memory. Reconnects with bounded exponential backoff.
4. **Standby manager** — receives replicated membership and task state, monitors active-manager heartbeats, and can take over after lease expiry.
5. **Lease and fencing** — manager ownership must be a monotonically increasing epoch with a unique run/cluster ID. Every worker command and route update carries the epoch; stale managers are rejected. Do not rely on a GitHub issue comment as an atomic lock.
6. **Model scheduler** — chooses exo placement from measured free memory and node compatibility. It must record the actual nodes used before inference is counted as distributed.
7. **Benchmark client** — submits one model at a time, captures placement, TTFT, output-token count, generation duration, and tokens/sec. It records failures and never reports an unverified speed.

## Required failover sequence

1. Active manager renews a short lease and publishes health heartbeats.
2. Standby observes lease expiry and independently verifies that the active manager is unreachable.
3. Standby acquires the next fencing epoch from an atomic coordination primitive.
4. Standby starts the manager API/router endpoint and publishes the new endpoint plus epoch.
5. Workers detect the old connection loss, fetch the newest valid manager record, authenticate to the new endpoint, and re-register.
6. Scheduler reconciles model placement and task state. In-flight inference is marked interrupted unless the model runtime confirms safe continuation; it is not silently counted as resumed.
7. Manager records a failover event with old/new epochs, affected workers, reconnect time, and lost/retried tasks.

## Staged acceptance gates

- **Gate A — deterministic join:** one dedicated manager/router job plus four independent workers; all four authenticate and exchange bidirectional checksummed traffic. The manager is not one of the compute workers.
- **Gate B — exo cluster formation:** all worker agents report the same exo build/namespace; manager observes all four nodes; no inference yet.
- **Gate C — small-model inference:** run the smallest model first, verify multi-node placement, then measure tokens/sec. Scale model size only after this passes.
- **Gate D — failover:** terminate the active manager deliberately; standby takes a higher epoch; all workers reconnect; route and health checks pass; then run a fresh inference.
- **Gate E — larger model:** try larger Qwen variants only after measured aggregate memory and model placement prove they fit.

## Current limitations and guardrails

- The current workflow is still the first single-controller prototype; worker-01 currently hosts the controller and is also intended to host an exo worker.
- The current overlay's issue-comment rendezvous is discovery metadata, not a durable database or atomic leader-election service.
- The current exo Zenoh multicast relay is a bounded compatibility shim, not the intended long-term routing protocol.
- No failover claim is valid until Gate D passes.
- Keep all experiments on `matrixflow-exo-cpu-cluster-test`; do not merge to `main` without explicit approval.
