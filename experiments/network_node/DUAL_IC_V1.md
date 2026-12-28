# MatrixFlow Dual-IC v1

Status: software prototype committed; remote two-host execution is not yet validated.

## Goal

Prototype two independent MatrixFlow logical circuits on separate CPU hosts:

- Circuit A (initiator): sends FP4 tiles, requests transforms, checks returned data.
- Circuit B (worker): receives/stores tiles, executes deterministic transforms, returns results.
- MF-ICP/1: length-bounded binary framing with JSON metadata and a byte payload.

This is a classical software prototype of a proposed integrated-circuit architecture. It is not quantum hardware and does not yet implement a physical ASIC/FPGA.

## Protocol operations

| Operation | Behaviour |
|---|---|
| HELLO | Protocol handshake |
| CAPS | Report supported operations and measured Linux cache topology |
| TILE | Store an FP4 tile (one value per byte; each value must be 0..15) |
| EXEC | Execute identity, XOR-5, add-3 modulo 16, or a nonlinear nibble transform |
| RESULT | Return transformed tile and SHA-256 |
| FEEDBACK | Execute a transform and return the result in one round trip |

Frames use two network-order uint32 lengths followed by UTF-8 JSON metadata and an optional binary payload. Header and payload sizes are bounded. The prototype currently assumes a trusted network path; do not expose its TCP listener to the public Internet. Use the existing authenticated MatrixFlow reverse-link/TUN overlay for remote hosts.

## Quick start

On host B:

```bash
python experiments/network_node/dual_ic.py serve --host 0.0.0.0 --port 19091
```

On host A, after the two hosts can reach each other through the private MatrixFlow overlay:

```bash
python experiments/network_node/dual_ic.py bench --host <HOST_B_OVERLAY_IP> --port 19091 --elements 4096 --iterations 100 --operation nonlinear
```

The output includes remote capabilities, tile checksum, result checksum, round trips/s, elements/s, and local/remote cache inventory.

## Tests

```bash
python -m py_compile experiments/network_node/dual_ic.py experiments/network_node/dual_ic_test.py
python experiments/network_node/dual_ic_test.py
```

The test covers handshake, capability exchange, FP4 validation, tile storage, all four transforms, feedback, SHA-256 integrity, and four concurrent clients.

## Measurement rules

1. Record cache sizes from Linux sysfs; do not infer cache from CPU model names.
2. Record CPU model, logical CPU count, cache-sharing topology, and runner identity for each acquisition.
3. Benchmark one-host baseline and two-host operation with identical inputs and verify checksums.
4. Include network round-trip latency and bytes transferred; do not call two hosts faster unless end-to-end wall time beats the single-host baseline on equivalent work.
5. GitHub-hosted jobs are ephemeral. Separate jobs acquire independent runner instances but are not automatically network-connected. Actual cross-host testing requires the existing MatrixFlow overlay to be established for both jobs and to remain alive for the complete benchmark.

## Current limitations / next engineering steps

- MF-ICP/1 currently uses one byte per FP4 value on the wire, not packed nibbles.
- The server is threaded and handles independent TCP clients; no persistent distributed tile cache or scheduler exists yet.
- The first CI workflow acquires two independent Ubuntu runner instances and tests the protocol independently on each. This is a hardware/protocol preflight, not proof of inter-runner communication.
- Next: attach the two jobs to the already-tested four-worker IPv4 TUN overlay, run Circuit B on worker B, and run Circuit A on worker A. Preserve the overlay controller lifecycle until the client reports benchmark completion.
- Add packed-nibble payloads, operation IDs, request correlation, reconnect semantics, authentication binding, and a proper cache-resident workload sweep after the initial end-to-end test passes.
