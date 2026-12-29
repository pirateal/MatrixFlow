# MatrixFlow adaptive transport design

**Status:** state-machine prototype implemented and hosted-tested; live overlay integration is not yet enabled.  
**Branch:** `matrixflow-internal-network-secure-v1`  
**Qualification:** [GitHub Actions run 52474093652](https://github.com/pirateal/MatrixFlow/actions/runs/52474093652)

## Objective

Keep the existing authenticated TLS 1.3 WebSocket/MuxTunnel relay as the dependable control and data path, while allowing a peer pair to qualify a direct QUIC path and select it for explicitly opted-in new streams. A failed direct path must return selection to the relay without tearing down the relay session.

## State machine

```text
                 authenticated QUIC ready
RELAY_ONLY -> DIRECT_PROBING -----------------> DIRECT_ACTIVE
    ^              |                                  |
    |              | probe/auth/handshake failure     | direct socket/session failure
    |              v                                  v
    +-------- RELAY_FALLBACK <-------------------------+
                     |
                     | relay lost
                     v
                 RECOVERING
                     |
                     | relay restored
                     v
                 RELAY_ONLY
```

The selector exposes a snapshot containing session ID, overlay generation, selected path, relay health, direct authentication state, and the last failure. It rejects events whose session ID or generation does not match the active session. Generation changes reset selection to relay-only and fence all callbacks from the old generation.

## Direct-path admission conditions

A direct path is not selected merely because STUN returned an endpoint or a UDP probe succeeded. The caller must establish all of the following before calling `mark_direct_ready`:

1. The peer identity matches the current session and generation.
2. The pairwise run/session authentication check succeeds.
3. The QUIC TLS 1.3 handshake completes with the expected pinned trust anchor and peer name.
4. The QUIC application stream authentication succeeds.
5. The existing relay remains healthy.

The current QUIC experiment already demonstrates TLS 1.3, a run-scoped private CA, and HMAC-authenticated streams for one x64/ARM64 hosted pair. It does not yet provide a reusable long-lived transport manager.

## Fallback and delivery semantics

- The relay is not closed when a direct probe starts or when direct QUIC becomes selected.
- Direct QUIC failure selects the relay immediately if the relay is healthy.
- If both paths are down, the selector enters `RECOVERING`; it does not claim that traffic can continue.
- Relay restoration resets selection to `RELAY_ONLY`.
- Old-generation callbacks are rejected after generation advancement.
- This state machine does **not** replay in-flight streams, deduplicate tasks, or guarantee exactly-once execution. Callers must use task IDs, idempotency/deduplication, acknowledgements, and durable result commits before claiming task continuity.
- It does not migrate an existing byte stream between transports. A safe first integration should select the path only when opening a new explicitly opted-in service stream.

## Implementation

- `experiments/network_node/adaptive_transport.py`: thread-safe relay/direct path state machine.
- `experiments/network_node/adaptive_transport_test.py`: deterministic transition and fencing tests.
- `.github/workflows/matrixflow-adaptive-transport.yml`: x64 and ARM64 compile/test qualification.

## Hosted test result

Run [52474093652](https://github.com/pirateal/MatrixFlow/actions/runs/52474093652) passed on both `ubuntu-latest` x64 and `ubuntu-24.04-arm` ARM64. Both jobs compiled the module and completed the state-machine test suite successfully.

## Next integration gates

1. Add a small two-peer service-stream manager that owns both relay and direct QUIC connections and uses this selector.
2. Keep relay open while direct QUIC qualifies; route only new test streams over direct.
3. Inject direct socket close, QUIC timeout, bad peer authentication, and relay loss. Verify correct path selection and no stale-generation acceptance.
4. Add task-level acknowledgements and idempotent retry before testing in-flight workload recovery.
5. Only after two-peer failover passes, extend to four peers and 12 directed links.
6. Do not route the full TUN interface or Slurm traffic over direct QUIC until MTU, flow control, congestion, NAT rebinding, reconnect, and recovery tests pass.

## Non-goals of this prototype

This is not a complete ICE agent, TURN implementation, production VPN, transparent QUIC migration, or a proof of seamless exactly-once workload execution. The known-good relay remains the required default.
