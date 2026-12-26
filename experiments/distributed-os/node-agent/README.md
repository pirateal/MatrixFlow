# MatrixFlow Distributed Operating Environment — Node Agent v0.1

The Rust coordinator accepts outbound TCP connections from persistent node agents. Agents register machine capabilities, send heartbeats every three seconds, and pull typed work. The coordinator maintains live membership, task leases and a read-only HTTP JSON status endpoint.

## Build and run

```sh
cargo build --release
./target/release/mf-node coordinator 0.0.0.0:47831 0.0.0.0:47832
```

On each worker host:
```sh
./target/release/mf-node agent COORDINATOR_HOST:47831 node-a
```

Submit a safe built-in task:
```sh
./target/release/mf-node submit COORDINATOR_HOST:47831 task-001 fp4_add 7 12
./target/release/mf-node submit COORDINATOR_HOST:47831 task-002 fp4_xor 13 6
```

Allowed operations are `fp4_add` (addition modulo 16), `fp4_xor` (bitwise XOR), and `fp4_mul` (multiplication modulo 16); operands must be 0..15. Workers receive work on heartbeat, compute it locally, and return the result. The coordinator independently recomputes and verifies every result. Leases expire after 15 seconds and are retried up to three total attempts.

Upload a small object and split it across connected worker agents:
```sh
./target/release/mf-node store COORDINATOR_HOST:47831 weights.layer0 "example tensor bytes" 4
./target/release/mf-node fetch COORDINATOR_HOST:47831 weights.layer0
```
The coordinator divides the payload into fixed-size shards, dispatches them on worker heartbeats, and records each worker's acknowledgement only after checksum verification. Inspect node membership, queue depth and shard ownership:
```sh
curl http://127.0.0.1:47832/status
```
The status response includes `queued_shards`, `stored_shards`, `objects` and `shard_placements`.

The JSON response includes online/total nodes and queued, leased and completed task counts. Nodes are marked offline after 10 seconds without a heartbeat.

## Safety and limitations

- No arbitrary shell or command execution exists; only the built-in typed operations are accepted.
- Current task queue, leases and results are in-memory and are lost when the coordinator restarts.
- A task is assigned to one worker; independent verification detects incorrect results but is not redundant multi-worker execution.
- **Development prototype only:** control-plane TCP and the read-only status endpoint are unauthenticated and unencrypted. Use only on localhost or a trusted isolated LAN. Do not expose either port to the public internet. TLS, node credentials, durable queue storage and richer task types are future work.
- RAM reporting currently reads Linux `/proc/meminfo`; unsupported platforms report zero.

## Distributed memory foundation (Stage 4)

`src/memory.rs` now provides:
- Deterministic fixed-size object sharding with object ID, index, total count, byte offset and FNV-1a checksum.
- Order-independent shard reassembly with checks for missing, duplicate, mixed, corrupt and non-contiguous shards.
- A bounded in-process LRU cache for immutable shards.

These are tested memory primitives, not yet a networked distributed object store. The next memory milestone wires shard placement and fetch into the node protocol, records ownership/replicas in the coordinator, and tests recovery after a node disconnects. The current LRU cache is per-process and volatile.
