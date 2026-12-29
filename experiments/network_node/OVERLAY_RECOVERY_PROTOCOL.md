# MatrixFlow Overlay Recovery Protocol

**Status:** design specification plus isolated generation-fence primitive and unit tests; controller/worker integration and hosted-runner fault-injection tests pending  
**Scope:** coordinated recovery after a worker, controller relay, or ingress connection fails after the IPv4 overlay has reached READY.

## 1. Recovery model

The first recovery implementation will use **whole-overlay re-formation**, not per-worker hot replacement. If any authenticated worker session fails after READY, the controller invalidates the current overlay generation and all workers reconnect. This is deliberately simpler to reason about than preserving a partially connected mesh or migrating live streams.

A reconnect is a new security session. It is never a continuation of the old TLS or MuxTunnel session.

## 2. Overlay generation identity

Each formation attempt receives a monotonically increasing generation number and a fresh random 128-bit epoch identifier. The controller's rendezvous record must bind all of the following:

- repository full name;
- workflow run ID;
- branch and exact head SHA;
- generation number and random epoch;
- exact authorized worker ID set;
- controller WebSocket URL;
- controller TLS certificate SHA-256 fingerprint;
- creation and expiry times.

The controller publishes the new record only after the new listener and TLS certificate are ready. Workers select only the newest unexpired record matching repository, run ID, branch, head SHA and worker membership. A record from an older generation must never be selected after a newer generation has been observed.

The worker challenge proof must bind the epoch and generation in addition to the existing nonce, worker ID and run ID. TLS pinning and GitHub Actions job-token validation remain mandatory on every generation.

## 3. State machine

Controller states:

1. **FORMING(g)** — accept only workers authenticated for generation g.
2. **READY(g)** — all expected workers are authenticated, all TUN links are registered, and the router is active.
3. **DEGRADED(g)** — any MuxTunnel or worker link reports failure. Stop forwarding immediately.
4. **DRAINING(g)** — close every old mux and packet socket, discard all old routes and stream state, and invalidate generation g.
5. **FORMING(g+1)** — publish a fresh rendezvous record and accept a complete new worker set.

Worker states:

1. **DISCOVER** — retrieve a fresh, valid rendezvous record.
2. **AUTHENTICATE** — verify TLS fingerprint and complete fresh challenge/proof plus GitHub job authorization.
3. **JOIN** — establish the TUN stream and wait for the controller's READY signal for the same generation.
4. **ACTIVE** — exchange packets only while the session's generation remains active.
5. **BACKOFF** — on transport loss, stop packet I/O, close old streams, retain no old mux/session state, and retry discovery with bounded exponential backoff and jitter.

A worker must not send packets from an old TUN stream into a new generation. A controller must not route packets between generations.

## 4. Failure rules

- One worker loss invalidates the whole generation in the initial implementation.
- A failed controller ingress or relay session is treated as a generation failure, not as a transparent socket migration.
- No worker identity may be silently transferred from one TLS session to another.
- Every reconnect repeats TLS certificate pin verification, a fresh server nonce, proof-of-possession, GitHub Actions job identity validation and exact run/commit checks.
- A stale, expired, wrong-branch, wrong-SHA, wrong-run or wrong-epoch rendezvous record is rejected.
- A new generation receives fresh router, mux and TUN stream state.
- No in-flight application task is automatically replayed. Compute tasks require a separate durable lease/idempotency protocol.
- Recovery attempts are bounded. If the full worker set cannot reform before the deadline, the workflow fails closed and reports the missing workers and last failure class.

## 5. Acceptance tests

The hosted-runner qualification must use four independent workers and demonstrate:

1. Initial generation g reaches READY and passes all 12 directed peer checks with SHA-256 integrity.
2. The controller deliberately drops one established worker session.
3. All four workers detect the generation failure, discard old streams and authenticate again.
4. The controller publishes generation g+1 with a fresh epoch and TLS certificate.
5. All four workers join generation g+1 and pass the same 12 directed peer checks.
6. An old-generation rendezvous record and an old proof are rejected.
7. A delayed worker from generation g cannot register a TUN link in generation g+1.
8. A second fault (controller/relay interruption) either recovers within the configured deadline or fails closed without stale routing.
9. Worker and controller jobs exit cleanly after an explicit shutdown acknowledgement.

Record per-generation formation time, reconnect attempts, TLS/authentication outcomes, peer reachability, bytes, packets, drops and final shutdown status.

## 6. Implementation order

1. Add epoch/generation fields to rendezvous records and challenge proofs, with backwards compatibility disabled for the secure overlay path.
2. Extract worker connection/session lifecycle from `worker_main` so a failed session can be torn down and recreated without destroying the Linux TUN device or local service listeners.
3. Add a controller supervisor that detects any post-READY MuxTunnel failure, drains the complete generation, increments the epoch and re-forms the entire worker set.
4. Add deterministic local tests for stale epochs, duplicate workers, old-session cleanup races, and controller generation transitions.
5. Add a short four-runner hosted fault-injection test; do not expose the service externally until it passes repeatedly.
6. Add bounded multi-minute stability and traffic tests before describing the fabric as persistent.

## 7. Generation-fence implementation status

`overlay_generation.py` now provides a thread-safe, socket-independent generation fence. It implements FORMING/READY/DEGRADED/DRAINING transitions, a fresh 128-bit epoch per generation, exact worker admission, duplicate rejection, and stale-generation callback rejection. `overlay_generation_test.py` covers readiness, unknown/duplicate worker rejection, full re-formation, old-epoch rejection and invalid transitions. These tests are part of the secure network preflight.

This is a tested state primitive, **not yet the live network recovery implementation**. `OverlayController`, the rendezvous record, challenge proof, and worker session loop do not yet consume the generation/epoch fields. No established-session disconnect/reconnect claim should be made until those live paths are wired together and the hosted fault-injection acceptance test passes.

## 8. Current boundary

The current implementation supports bounded retries during initial formation and safe cleanup of a failed pre-READY worker slot. The four-runner IPv4 overlay has passed real cross-runner bidirectional traffic tests. Explicit MuxTunnel shutdown is being qualified separately. **Coordinated recovery after an established session drops is not implemented yet.** This document is the implementation contract for that next milestone.


### Live generation identity binding (initial integration)

The secure overlay now creates a generation fence inside `OverlayController`. The controller publishes the generation number and fresh 128-bit epoch in the run-scoped rendezvous record. Workers require those fields, verify them against the controller's TLS-protected challenge, and echo them in the authenticated hello. The controller admits each worker through the fence and only transitions to READY after the exact four-worker set has been admitted. Mux OPEN handlers are bound to the captured generation/epoch and reject stale-generation stream opens.

This is the first live integration step: **generation identity and stale stream fencing are now on the live initial-formation path.** It does not yet supervise a READY generation, tear down all sessions after a fault, or automatically reconnect workers. The deliberate disconnect → generation increment → fresh rendezvous → reconnect → second 12-transfer cycle remains the next acceptance milestone. Do not call automatic recovery complete until that hosted test passes.

### Established-session failure detection (in progress)

`MuxTunnel` now accepts an optional one-shot `on_failure` callback. Unexpected read EOF/protocol failure and heartbeat send failure notify it; an orderly SHUTDOWN/ACK does not. The secure overlay binds each controller-side mux callback to the worker identity and the generation/epoch captured at admission. The controller then transitions the matching READY generation to DEGRADED, records the failed worker and reason, and emits `OVERLAY_GENERATION_DEGRADED`. A stale callback cannot degrade a later generation because the fence checks both generation and epoch.

The mux unit test now checks that an abrupt socket close triggers exactly one failure callback and that graceful shutdown triggers none. This is **failure detection and fencing only**. The controller does not yet drain/recreate its router and mux set, increment the generation, republish rendezvous, or keep worker processes looping for a new session. The hosted fault-injection test and second 12-transfer recovery cycle remain outstanding.
