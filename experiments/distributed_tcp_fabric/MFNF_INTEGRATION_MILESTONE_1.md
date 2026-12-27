# MFNF integration milestone 1 — tile envelope over MF4

## Reconciliation of existing work

The repository contains three distinct, complementary layers:

1. MFNF loopback relay (mf-network-fabric-research): asyncio coordinator, persistent worker sessions, coordinator-routed binary data, application SHA-256, and ACK. Its four-worker Actions run is a single-host loopback proof, not a multi-VM network test.
2. MF4 transport (matrixflow-two-runner-fabric-v2): bounded binary frames, sequence numbers, SHA-256 validation, FP4 nibble packing, optional native-C fast path, and peer/task message types. The eight-peer all-to-all workflow uses a temporary reverse TCP tunnel; it is not a direct peer path and must not be started without explicit approval to expose a temporary endpoint.
3. Two-CPU messaging lab (matrixflow-cpu-tcp-transport-v1): three independent runner jobs passed the artifact A→B→A handoff. Its local ZeroMQ/NATS/MPI/Dask/Ray probes and local coordinator do not demonstrate live cross-runner sockets.

The correct integration is to keep MF4 as the transport framing layer and make MFNF the topology/session/scheduling layer. Tile semantics belong in an application envelope carried by MF4 PEER_DATA; do not create a competing TCP wire format.

## Implemented

mfnf_tile_envelope.py defines a versioned, bounded envelope with run/session and task identifiers; source and destination worker identifiers; monotonic 32-bit message sequence; tensor identifier, tile coordinates, dtype, and up to six shape dimensions; exact payload byte count and SHA-256; strict metadata, size, identifier, dtype, dimension, frame-type, peer-identity, and sequence validation.

The adapter wraps the envelope in the existing MF4 PEER_DATA frame. MF4 continues to provide its own frame header and payload checksum. Envelope validation confirms tile semantics; MF4 confirms the transmitted frame payload.

## Safety / scope

The new CI test is loopback-only (socketpair) and does not open a listener, contact a broker, start a tunnel, or alter desktop workflows. No public endpoint, cloud resource, paid service, long-lived credential, or secret is used.

## What this milestone proves

- tile metadata and binary payload survive encode/decode;
- MFNF tile messages fit the existing MF4 frame protocol;
- peer ID and sequence are cross-checked at the adapter boundary;
- malformed, tampered, oversized, or semantically invalid messages are rejected.

It does not prove WAN connectivity, NAT traversal, direct peer communication, TLS authentication, QUIC, or throughput gains.

## Next milestone

Integrate the envelope into the existing two-runner coordinator/worker task path while retaining artifact handoff as the safe baseline. In parallel, prepare a TLS-authenticated relay deployment profile, but do not start a public listener or reverse tunnel until the owner explicitly approves the endpoint and exposure window.


## Validation result (2026-12-27)

GitHub Actions run 1 passed on Python 3.12.16:
- 14 MFNF tile-envelope tests passed.
- 11 existing MF4 transport/FP4 protocol tests passed.
- Total: 25 tests, 0 failures, completed in approximately 0.007 seconds.
- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52065856809

The tests use in-process/socketpair transport only. No external endpoint was contacted.
