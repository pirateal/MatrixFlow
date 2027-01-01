# MatrixFlow Internal Networking Operations Runbook

**Status:** documented operational baseline; not a production service deployment guide  
**Scope:** hosted Ubuntu x86-64 and ARM64 workers, authenticated controller relay, constrained worker routing, recovery and hardware-pool control traffic  
**Architecture source:** `docs/networking/INTERNAL_RUNNER_NETWORK_SECURITY.md`  
**Implementation baseline:** `matrixflow-hardware-pool-remote-v2`

## 1. Operating rules

1. **Reuse the existing MatrixFlow fabric.** The reverse-link controller, inner TLS, MuxTunnel, run-scoped rendezvous, route policy and overlay recovery protocol are the networking foundation. Do not create a second networking stack for the hardware pool, agents, BBS or workstation.
2. **Workers connect outward.** Hosted runners are not assumed to accept unsolicited inbound connections. Each worker opens its own outbound WebSocket/relay connection to the controller.
3. **The controller is the rendezvous and routing authority.** It binds authenticated sessions to worker IDs and permits only configured worker/service or virtual-address/port routes.
4. **Keep inner authentication.** External ingress (including Cloudflare) is transport reachability only. Worker identity is checked inside MatrixFlow's pinned TLS/application-authenticated channel.
5. **No Tailscale.** Do not introduce Tailscale or a parallel VPN overlay.
6. **No general-purpose gateway.** No arbitrary shell, arbitrary host/port proxy, public worker listener, unrestricted SOCKS, default-route forwarding or public exposure of the TUN subnet.
7. **Fail closed.** Unknown workers, stale rendezvous, expired generations, unapproved destinations, invalid frames and failed authentication must be rejected.
8. **No automatic merge to main.** Changes remain on an isolated branch until explicitly approved.

## 2. Reference topology

```text
GitHub Actions control plane
  | run/job identity, short-lived API token, rendezvous metadata
  v
Controller runner / controller process
  |-- MatrixFlow inner TLS 1.3 endpoint (certificate fingerprint pinned by workers)
  |-- MuxTunnel session registry and route policy
  |-- overlay packet router (only when TUN overlay is enabled)
  |-- HardwarePool SQLite manager / pool-control stream
  |
  +---- optional temporary or managed edge ingress
  |       Cloudflare Quick Tunnel / other supervised provider
  |       Edge is NOT worker identity authority
  |
  +<--- outbound WSS + inner TLS --- Worker A (Ubuntu x86-64 or ARM64)
  +<--- outbound WSS + inner TLS --- Worker B
  +<--- outbound WSS + inner TLS --- Worker ...
```

This is a controller-routed hub-and-spoke data path. Applications can initiate streams in either direction, but bytes are relayed through the controller unless a separately qualified direct path is explicitly selected. It is not a physical full mesh.

## 3. Component map: what owns what

| Concern | Existing implementation | Operational meaning |
|---|---|---|
| Worker reverse connection, challenge proof, rendezvous lookup | `experiments/network_node/reverse_tcp_bridge.py` | Workers discover the current controller endpoint and connect outbound. |
| TLS inside WebSocket byte stream | `experiments/network_node/secure_tls_stream.py` | Protects application bytes across an outer edge relay; workers pin the controller certificate fingerprint. |
| Multiplexed logical streams | `experiments/network_node/tcp_mux.py` | Carries independent streams on each authenticated worker session. |
| Worker/service routing | `experiments/network_node/virtual_port_map.py`, `reverse_tcp_bridge.py`, `tcp_mux_fabric.py` | Maps authenticated worker identity and explicit service/port policy to destinations. |
| Overlay packet routing and generation lifecycle | `experiments/network_node/tun_mux_overlay.py`, `overlay_generation.py` | Builds the private TUN overlay and fences stale generations. |
| Ingress lifecycle and endpoint publication | `experiments/network_node/ingress_watchdog.py` | Supervises a tunnel process, probes readiness, atomically publishes endpoint generations and can use a configured one-time provider fallback. |
| Hardware-pool control protocol | `experiments/hardware_pool/pool_fabric.py` | Carries bounded register/heartbeat/claim/complete/fail RPCs over an already authenticated MuxTunnel session. |
| Durable task/lease state | `experiments/hardware_pool/pool_manager.py` | SQLite WAL task/worker registry, leases, retries, audit events and standby promotion. |
| Recovery design and hosted evidence | `experiments/network_node/OVERLAY_RECOVERY_PROTOCOL.md` | Whole-overlay generation rebuild after worker/ingress session loss. |

Do not duplicate these responsibilities in a new networking package or agent-specific transport.

## 4. Connection and admission lifecycle

### Controller

1. Create a run-scoped controller identity and short-lived TLS certificate/key.
2. Start the MatrixFlow controller listener on loopback.
3. Start the optional edge ingress process only when the controller is not directly reachable.
4. Wait for a real WebSocket upgrade and, when configured, a pinned inner-TLS readiness probe before advertising the endpoint.
5. Publish rendezvous bound to repository, workflow run, branch, head SHA, expected worker IDs, generation/epoch, controller URL, TLS fingerprint and expiry.
6. Admit only the exact expected worker identities for that run/generation.
7. Enable routes only after the expected worker set and required data-plane links are ready.

### Worker

1. Query the authenticated run-scoped rendezvous source.
2. Reject expired, stale, wrong-run, wrong-ref/SHA or wrong-worker records.
3. Connect outbound to the published WebSocket endpoint.
4. Establish inner TLS and validate the controller certificate fingerprint before presenting the short-lived worker/job credential.
5. Complete challenge-response/run/job validation.
6. Establish MuxTunnel and only then register approved streams/routes.
7. Send heartbeats and use bounded retry/backoff if the session is lost.

A published URL, open TCP port, tunnel process or virtual IP alone does not mean the worker is authenticated or routable.

## 5. Reconnect and generation recovery

**Current implemented recovery is a whole-overlay rebuild, not seamless socket migration.**

When an authenticated worker session or the ingress path fails:

1. The controller marks the matching current generation DEGRADED.
2. The controller supervisor fences that generation and drains its Mux sessions, pending streams, keepalive loops and router links.
3. A fresh generation number and random epoch are created.
4. The controller publishes a new run-scoped rendezvous record (and a new ingress URL if the edge tunnel was restarted).
5. Workers discard old sessions, rediscover the latest unexpired record, reauthenticate and rebuild their Mux/TUN links.
6. Routes become active only after the expected set has joined the new generation.

Stale-generation callbacks and OPEN requests must not alter or enter the new generation. A single worker loss can trigger a complete overlay rebuild in the current policy.

### Ingress watchdog

`ingress_watchdog.py` supervises Cloudflare or Pinggy processes, validates the discovered endpoint, probes the live WebSocket origin, can require pinned inner TLS, writes state atomically, periodically health-checks, restarts within a configured limit and can switch once to a configured fallback provider. The process does not authenticate workers or route MatrixFlow payloads.

### What this does not do

- It does not migrate an existing TCP stream to a new ingress URL.
- It does not elect a new controller leader after a controller process/VM crash.
- It does not automatically replay application work.
- It does not make the SQLite database survive replacement of an ephemeral runner unless the database is transferred to a durable/shared backend.
- It does not provide direct peer routing as an automatic replacement for the relay.

Use durable task IDs, lease tokens, bounded retries, idempotent result commits and an independently durable state store for workload recovery.

## 6. Routing model and safety boundaries

Use the narrowest routing mode that satisfies the workload.

| Mode | Meaning | Qualification boundary |
|---|---|---|
| Named service stream | A Mux stream to a named allowlisted service on a target worker | Explicit source/target/service policy; no arbitrary host/port. |
| Virtual TCP port map | Controller resolves a MatrixFlow virtual worker address and allowlisted TCP port to a named worker-local service | Address plan and port policy must be fixed and tested. It is not a host IP interface. |
| TUN IPv4 overlay | Worker IP packets are carried over authenticated Mux links through the controller router | Fixed private subnet, registered source identity, registered destinations, MTU/quotas and protocol policy. No host default-route forwarding. |
| Direct UDP/QUIC | Experimental direct peer path | Pair-only qualification; not the default and not an automatic overlay upgrade. Relay remains required fallback. |
| Artifact handoff | Files/results moved through workflow artifacts | Storage-mediated handoff, not a live network data plane. |

For every new route, verify both initiation directions independently. A successful response to A's stream does not prove B can initiate a new stream to A.

The hardware-pool protocol is a good example of reuse: `pool_fabric.py` binds the control stream to the worker identity already authenticated by the reverse-link session. RPC frames are length-prefixed and bounded to 64 KiB; operations are register, heartbeat, claim, complete and fail. It does not create a second listener or accept an identity supplied by the worker's RPC payload.

## 7. Hosted-runner operating checklist

Before a run:
- [ ] Use Ubuntu 24.04 x86-64 and/or ARM64 as the declared target.
- [ ] Pin the branch, commit SHA, workflow run and expected worker IDs.
- [ ] Generate run-scoped TLS material; keep private keys and credentials out of logs/artifacts.
- [ ] Confirm controller listener is loopback-bound unless a specific, reviewed deployment requires otherwise.
- [ ] Confirm edge ingress points only to the MatrixFlow endpoint.
- [ ] Confirm rendezvous expiry and generation match this run.
- [ ] Confirm exact worker/service and virtual port allowlists.

During a run:
- [ ] Record worker admission, generation, architecture and heartbeat health.
- [ ] Check controller session count against expected workers.
- [ ] Check Mux stream errors, queue depth, route drops and byte counters.
- [ ] Verify payloads with independently calculated hashes.
- [ ] Treat stale-generation, unknown-worker and unapproved-route attempts as failures.
- [ ] Do not publish raw tokens, private keys, public endpoint secrets or sensitive endpoint records in logs/artifacts.

After a run:
- [ ] Verify both directions for each required peer pair.
- [ ] Verify all expected workers exit or disconnect cleanly.
- [ ] Preserve sanitized logs, inventory, test summaries and workflow artifacts.
- [ ] Record which topology was actually tested: local process, separate VM, cross-runner relay, direct peer, or artifact handoff.
- [ ] State limitations explicitly; do not generalise a loopback test into a WAN result.

## 8. Existing validation commands

From the repository root, with Python 3.12 and the required dependencies installed:

```bash
python -m unittest discover -s experiments/network_node -p '*test.py' -v
PYTHONPATH=experiments/network_node python experiments/network_node/tcp_mux_fabric_test.py
PYTHONPATH=experiments/network_node python experiments/network_node/reverse_tcp_bridge_test.py
PYTHONPATH=experiments/network_node python experiments/network_node/reverse_tcp_bridge_resilience_test.py
PYTHONPATH=experiments/network_node python experiments/network_node/ingress_watchdog_test.py
PYTHONPATH=experiments/network_node python experiments/network_node/overlay_generation_test.py
PYTHONPATH=experiments/hardware_pool:experiments/network_node python -m unittest discover -s experiments/hardware_pool -p 'test_*.py' -v
```

Some integration tests require Linux, OpenSSL, local sockets or workflow-provided credentials. Unit tests do not substitute for a cross-runner hosted qualification. Use the documented GitHub Actions workflows for the hosted tests; do not run credential-bearing workflows from an unreviewed branch.

## 9. Qualification evidence already recorded

The current networking documentation records hosted evidence for:
- Two-worker and four-worker authenticated reverse-link routing with bidirectional byte/hash checks.
- Four-worker TUN overlay route checks and worker-disconnect recovery through a new generation.
- Ingress process restart and a tested Cloudflare-to-Pinggy provider transition.
- A separate-runner controller takeover for the hardware pool using a transferred SQLite artifact, followed by worker reauthentication and new task execution.
- Pair-only direct UDP/QUIC experiments.

These results are not interchangeable. In particular, the controller-takeover artifact test is a bounded workflow handoff, not a permanent replicated database; direct QUIC is not yet an automatic overlay transport; and a temporary Quick Tunnel is not production ingress.

Detailed evidence:
- `docs/networking/INTERNAL_RUNNER_NETWORK_SECURITY.md`
- `docs/networking/NETWORK_SCENARIO_MATRIX.md`
- `experiments/network_node/OVERLAY_RECOVERY_PROTOCOL.md`
- `docs/hardware/MATRIXFLOW_EIGHT_WORKER_AUTONOMOUS_POOL.md`
- `docs/networking/DYNAMIC_DNS_AND_TUNNEL_OPERATIONS.md`

## 10. Next engineering priorities

Ordered by dependency:

1. **Unified node registry and capability contract.** Define one schema for authenticated worker identity, architecture, capabilities, generation, heartbeat, route eligibility and lifecycle. Reuse the existing pool registry rather than creating a parallel registry.
2. **Controller lifecycle and durable state.** Move controller generation/rendezvous ownership and task/route state to a durable backend or replicated journal. Define fencing and recovery before automatic controller replacement.
3. **Reconnect qualification under repeated faults.** Test worker disconnect, ingress restart, controller restart and simultaneous multi-worker loss with bounded recovery deadlines and stale-generation rejection.
4. **Route registration and observability.** Make route registration/removal generation-scoped and expose sanitized route/session/queue/heartbeat metrics to the Swarm Deck.
5. **Direct-path optimisation.** Only after relay behavior is stable, integrate direct QUIC as an optional per-peer route with health checks and automatic fallback to the existing relay. Keep relay as authoritative fallback.
6. **Production external ingress.** Only after internal identity, route policy, controller recovery and audit are complete, configure a named Cloudflare Tunnel and narrow Access policy. Do not expose worker services directly.

The immediate next implementation should be the unified node capability/heartbeat contract and its tests, followed by a four-worker hosted reconnect matrix. Avoid adding another network transport or public gateway before those foundations are complete.
