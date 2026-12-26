# MatrixFlow VIC: multi-tile remote circuit fabric

The VIC now has a coordinator capable of managing multiple persistent remote
tiles. Each tile receives independent circuit-branch work over its own TCP
connection. The coordinator dispatches branches concurrently and combines
verified packed results locally.

## Current parallel circuit

The first multi-tile circuit sends the same packed FP4 input to two remote
tiles. Each tile executes the deterministic `fp4_transform` operation with
its own worker ID and branch sequence. The coordinator checks the result
frames and byte lengths, then combines the packed branch outputs using XOR.

`RemoteTile` performs the HELLO handshake once and keeps its TCP connection
open for subsequent tasks. `execute_parallel_xor` uses a bounded thread pool
with one active task per supplied tile. The result includes basic placement
and sequence metrics.

## Run tests

```bash
cc -O3 -Wall -Wextra -fPIC -shared experiments/distributed_tcp_fabric/mf_tcp_native.c -o experiments/distributed_tcp_fabric/libmf_tcp_native.so -lcrypto
PYTHONPATH=experiments/distributed_tcp_fabric python3 -m unittest discover -s experiments/distributed_tcp_fabric -p 'test_mf_vic*.py' -v
```

The multi-tile test starts two independent localhost TCP listeners and checks
the parallel XOR result against an independent nibble-level reference. This
validates real TCP framing and concurrent tile sessions, but does not yet
measure WAN performance.

## Current boundary

This is a coordinator-managed two-or-more-tile execution prototype. It is not
yet peer-to-peer routing, automatic graph partitioning, a distributed shared
memory system, or fault-tolerant runner replacement. The coordinator still
chooses which branches go to which tiles and initiates every task. Next work
is task-window credits, backpressure, tile health monitoring, and recovery
when an ephemeral runner disappears.
