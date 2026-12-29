# MatrixFlow Overlay Recovery Protocol

**Status:** Implemented and hosted-qualified for worker-session loss, Cloudflare Quick Tunnel process restart, and the tested Cloudflare-to-Pinggy transition.  
**Branch:** matrixflow-internal-network-secure-v1  
**Last qualification audit:** 2026-12-30

This protocol describes whole-overlay re-formation after an established worker or ingress session fails. It does not provide seamless socket migration, controller-process high availability, or automatic replay of application work.

## 1. Recovery model

The controller and workers recover by forming a completely new overlay generation. If an authenticated worker session fails after READY, the controller fences and drains the current generation and all four workers authenticate again. Existing TLS and MuxTunnel sessions are never resumed across generations.

This design deliberately favours a simple, auditable reset over partial mesh repair. A failed worker does not silently retain its old routes while the other workers move to a new generation.

## 2. Identity and generation fencing

Each formation uses a monotonically increasing generation number and a fresh random 128-bit epoch. The run-scoped rendezvous binds repository, workflow run, branch, head SHA, generation, epoch, expected worker IDs, controller WebSocket URL, TLS certificate fingerprint, and expiry.

Workers validate the current rendezvous and authenticate against the pinned controller TLS identity. Worker proof is bound to the current run and generation. Mux OPEN handlers capture the generation/epoch admitted for that session and reject stale-generation opens. Delayed callbacks from an older generation cannot degrade a newer READY generation.

The generation fence is used by the live controller and worker join path. It is not merely a standalone state-machine test.

## 3. Controller and worker state transitions

Controller:
1. FORMING(g): admit only the exact expected worker identities for generation g.
2. READY(g): all expected workers are authenticated, all TUN links are registered, and routing is enabled.
3. DEGRADED(g): unexpected MuxTunnel EOF, protocol failure, or heartbeat send failure marks the matching current generation as failed.
4. DRAINING(g): the single controller supervisor closes generation-scoped MuxTunnel sessions, pending streams, keepalive loops, router links and report state.
5. FORMING(g+1): a fresh epoch is created, rendezvous is published, and the complete worker set is admitted again.

Worker:
1. DISCOVER: retrieve the newest unexpired rendezvous for the exact run and worker.
2. AUTHENTICATE: verify TLS pin, run identity, generation, epoch, and challenge proof.
3. JOIN: establish Mux/TUN streams and wait for the matching generation's READY.
4. ACTIVE: exchange only current-generation traffic.
5. BACKOFF: after transport loss, close old streams and retry rendezvous with bounded retry/backoff. No old stream is reused in a new generation.

A single worker loss can invalidate the whole generation. A failure quorum distinguishes an isolated worker failure from a relay-wide failure. For a relay-wide failure, the controller waits for a later ingress generation when a supervised public URL is in use; a configured alternate provider may then be selected.

## 4. Hosted qualification evidence

- [Worker disconnect recovery](https://github.com/pirateal/MatrixFlow/actions/runs/52460396535): all four workers passed 12 directed routes in generation 1, worker-01 was deliberately disconnected, all four reauthenticated into generation 2, and the same 12 routes passed again with matching SHA-256.
- [Pinggy worker recovery](https://github.com/pirateal/MatrixFlow/actions/runs/52464302543): the same four-worker recovery sequence passed on the temporary Pinggy raw-TCP ingress. This test did not restart the Pinggy tunnel process or replace its endpoint.
- [Cloudflare ingress-process restart](https://github.com/pirateal/MatrixFlow/actions/runs/52464302657): Cloudflare Quick Tunnel was deliberately terminated, a different trycloudflare.com endpoint was published, all workers reauthenticated into generation 3, and all 12 directed routes passed. The run also proved the controller correctly classified a single-worker fault separately from the later relay-wide failure.
- [Cloudflare-to-Pinggy provider switch](https://github.com/pirateal/MatrixFlow/actions/runs/52503307349): the workflow passed through three generations, moved from Cloudflare to Pinggy after a deliberate ingress interruption, and revalidated all 12 directed routes after re-formation.

The route checks used four workers, so there were 12 directed source-to-destination paths per generation. The tests validated payload bytes and SHA-256, and the recorded router totals showed zero drops for the reported generations.

## 5. Failure and shutdown rules

- A generation is not READY until every expected worker is authenticated and every TUN link is registered.
- Any unexpected worker Mux failure fences the current generation; graceful SHUTDOWN/ACK is not treated as a transport failure.
- The first recovery policy rebuilds the entire worker set, not just the worker that disconnected.
- Old-generation callbacks and OPEN messages are rejected after the epoch changes.
- The controller uses one supervisor to own drain and re-formation; individual callbacks do not independently rebuild the overlay.
- Recovery attempts and deadlines are bounded. If the expected worker set cannot reform, the workflow fails closed.
- No application task is automatically replayed by this protocol. Use task IDs, durable leases, idempotency, acknowledgements and durable result commits for workload recovery.

## 6. What is not qualified

- Controller-process crash, controller leader election, and warm-standby takeover.
- Durable in-flight task or message replay.
- Seamless migration of an existing TCP byte stream between ingress providers.
- Pinggy tunnel-process restart and Pinggy hostname replacement.
- Reverse Pinggy-to-Cloudflare provider failover.
- Permanent named Cloudflare Tunnel plus Access policy.
- Direct QUIC integration into the live overlay or automatic relay-to-direct and direct-to-relay stream selection.
- Four-worker direct UDP/QUIC mesh, complete ICE candidate handling, TURN relay, or recovery after NAT rebinding.
- Browser HTTP/WebSocket access to the operations dashboard through the MatrixFlow gateway.

## 7. Test references

- Controller state and worker session code: experiments/network_node/tun_mux_overlay.py
- Generation fence primitive and tests: experiments/network_node/overlay_generation.py and overlay_generation_test.py
- Mux failure callback and graceful-shutdown tests: experiments/network_node/tcp_mux.py and tcp_mux_test.py
- Ingress restart supervisor: experiments/network_node/ingress_watchdog.py
- Ingress parsing, health and pinned TLS tests: experiments/network_node/ingress_watchdog_test.py and ingress_watchdog_tls_integration_test.py
- Hosted recovery workflow: .github/workflows/matrixflow-secure-ingress-failover.yml
- Full scenario matrix: docs/networking/NETWORK_SCENARIO_MATRIX.md

The historical implementation notes from the former version are consolidated into the current status and run evidence above. Source history and implementation commits remain available in Git.
