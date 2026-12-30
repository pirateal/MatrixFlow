# MatrixFlow distributed lattice pair-cube RPC — Stage 1

## Purpose

This stage turns the 2×2 pair-cube lattice into a bounded worker RPC contract suitable for the existing authenticated four-worker MuxTunnel overlay. It is a transport/service component; it does not yet claim that the overlay workflow has executed it across four hosted runners.

## Data model

- Eight deterministic 64-bit basis masks are derived from a versioned SHA-256 label.
- Four pair-cubes each own two basis masks.
- The selector is exactly one byte (0–255).
- A pair-cube XORs the basis masks selected by its two selector bits and returns one 64-bit partial.
- Worker-01 computes pair 0 locally. Workers 02–04 own pair-cubes 1–3.
- XOR of the four partials must equal the local reference output. The 256 selectors produce 256 unique outputs for this fixed basis family.

## RPC contract

The newline-delimited JSON request has exactly four fields: `op=lattice_pair`, bounded `task_id`, byte `selector`, and authorized `pair_index`. The server binds its pair index to its fixed worker identity and rejects a request routed to the wrong worker. Responses include the task ID, pair index, eight-byte value in hex, and SHA-256. Frames are capped at 4 KiB; arbitrary code, formulas, imports, and dynamic execution are not accepted.

The coordinator opens one authenticated Mux stream per remote worker and reuses it for all 256 selectors (768 RPCs over three streams). The report records request/response bytes, per-worker wire accounting, elapsed time, exactness, and output uniqueness.

## Validation

Run:

```bash
python -m py_compile experiments/network_node/lattice_distributed_overlay.py experiments/network_node/test_lattice_distributed_overlay.py
python experiments/network_node/test_lattice_distributed_overlay.py
```

The tests exercise all 256 selector outputs, persistent framed RPC over a local TCP service, and rejection of a wrong pair index.

## Scope boundary and next gate

The current commit qualifies the deterministic pair-cube service and its persistent RPC framing locally. The next gate is wiring its local TCP service into `tun_mux_overlay.py`'s exact OPEN allowlist and controller proxy, then running the real four-worker secure overlay. Until that run passes, do not call this distributed execution or claim network latency/performance. The 64-byte basis is a shared model description for this generated output family, not a lossless code for arbitrary 64-bit values.
