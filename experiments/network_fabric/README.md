# MatrixFlow Network Fabric — first executable transport proof

This experiment implements the first narrow slice of MFNF: four worker processes keep independent TCP sessions open to a coordinator relay. Worker 0 sends a 2 MiB binary payload to worker 1; the relay forwards it; worker 1 verifies SHA-256 and returns an acknowledgement.

## Run locally

```bash
python3 experiments/network_fabric/mfnf_loopback.py
```

No third-party Python packages are required. The transport uses Python asyncio TCP streams; `write()` is paired with `drain()` for backpressure.

## Bounded binary protocol primitive

`mfnf_protocol.py` provides a versioned 16-byte fixed header, an 8 MiB
payload ceiling, exact record-length checks, and HMAC-SHA256 frame integrity.
Its asyncio `read_frame` reads and validates the fixed header before reading
the advertised body; `write_frame` drains the stream to apply backpressure.
The stream helpers are transport-neutral and do not configure TLS.

Worker tickets are HMAC-authenticated, bound to a workflow run and allowlisted
worker ID, and limited to a maximum 15-minute lifetime.

A `SequenceGuard` can be attached to each authenticated session to reject
repeated or decreasing 32-bit sequence numbers. It is a session-local replay
check only: reconnect-safe replay prevention still requires coordinator-owned
session identity, ticket consumption state, and durable or explicitly bounded
reconnect semantics. Ticket issuance and
verification are currently primitives, not yet wired into the loopback relay's
registration state machine. HMAC provides authenticity/integrity, not
confidentiality; use TLS with certificate and hostname verification for
network transport.

## What a PASS proves

- Four distinct worker client sessions can register concurrently.
- The coordinator can route a worker-to-worker message while sessions remain live.
- A binary payload survives the relay byte-for-byte, verified by SHA-256.
- An acknowledgement returns over the existing worker session.
- Relay byte count and end-to-end round-trip time are measured.

## What it does not prove

The four-worker relay is still a loopback protocol test on one machine. The binary stream helper tests use ephemeral loopback TCP sockets only. It does not prove Internet routing, NAT traversal, firewall penetration, TLS identity, QUIC, direct peer connectivity, or NVLink-class performance. The GitHub Actions job runs the same test on one hosted VM; it is a CI repeatability check, not a multi-VM network test.

## Next deployment step

Run this relay on a publicly reachable host with TLS and short-lived per-run worker credentials. Each GitHub-hosted worker initiates an outbound connection to that endpoint; no inbound port on the workers is required. Then run the same four clients as separate GitHub jobs. Only after relay operation is measured should direct QUIC peer paths and path-upgrade logic be added.

Never expose this unauthenticated loopback server to the public Internet.
