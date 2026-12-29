# MatrixFlow Packet Controller: CPU Reference and Hardware Path

Status: design proposal; not implemented or benchmarked.

## 1. Purpose

Reduce host-side packet scheduling, framing, queueing and copy overhead in the MatrixFlow runner overlay. This controller does not replace QUIC/TLS, cryptographic authentication, congestion control, or the physical network. The initial target is the application data path between authenticated QUIC streams; the existing TLS/WebSocket relay remains the control-plane and fallback path.

The measured four-runner Mandelbrot baseline showed 31.19 s distributed versus 7.04 s serial. Instrumentation attributed most distributed wall time to receiving tile data (about 23.79–25.17 s), while worker compute was about 0.47–2.65 s. The first objective is therefore to reduce transfer latency and CPU overhead, not accelerate the Mandelbrot arithmetic.

## 2. Placement in the stack

```text
Application task / tile RPC
        |
MatrixFlow packet controller (descriptor + route + credits + queues)
        |
Transport adapter: QUIC streams (preferred data path)
        |                 |
Direct peer link       Secure relay fallback
        |                 |
       Internet / NAT traversal
```

The controller owns packet admission, route selection, bounded buffering, scheduling, sequence tracking and backpressure. QUIC remains responsible for authenticated encrypted transport, congestion control, loss recovery and stream ordering. The controller must not bypass or reimplement those security properties.

## 3. Fixed-width packet descriptor

The software reference model uses this logical descriptor. Hardware encoding is deliberately fixed-width and versioned.

| Field | Width | Meaning |
|---|---:|---|
| version | 4 bits | Descriptor format version |
| traffic_class | 4 bits | control, interactive, bulk, telemetry |
| source_node | 8 bits | Run-local node index |
| destination_node | 8 bits | Run-local node index |
| stream_id | 32 bits | Transport/application stream identifier |
| generation | 32 bits | Fencing generation |
| epoch | 32 bits | Current overlay epoch |
| sequence | 32 bits | Per-stream packet sequence |
| payload_length | 16 bits | Payload bytes, bounded by negotiated MTU/chunk policy |
| flags | 8 bits | FIRST, LAST, RETRY, ACK_REQUIRED |
| integrity_tag | 32 bits | CRC32C for accidental corruption detection only |

Authentication is not provided by CRC32C. End-to-end authenticity and integrity remain the responsibility of QUIC/TLS and application-level digests where required.

## 4. MatrixFlow route and scheduler model

For N run-local nodes, maintain an N×N directed adjacency/permission matrix A. A route is eligible only when A[src,dst] is enabled and the authenticated generation/epoch matches the active run fence.

Maintain per-destination credits C[d], measured in bounded queue slots or bytes. A packet is admitted only if:
1. source and destination are in the current run's node table;
2. A[src,dst] permits the directed route;
3. descriptor generation and epoch match the active fence;
4. payload length is within the negotiated bound;
5. destination has sufficient credits.

Use deterministic deficit round robin across traffic classes and destinations. Control traffic receives a reserved queue/credit pool so bulk tile traffic cannot starve health, fencing, ACK, or recovery messages. Bulk queues are bounded; when full, admission returns backpressure rather than allocating unbounded memory.

## 5. CPU reference model requirements

The first implementation should be a pure Python reference model with:
- immutable packet descriptors and explicit range checks;
- directed adjacency matrix and generation/epoch fencing;
- bounded per-destination/per-class queues;
- deterministic scheduler output for identical input traces;
- credit accounting with no underflow or overcommit;
- stale packet rejection and explicit drop reasons;
- counters for admitted, scheduled, blocked, stale, invalid and queue high-water marks;
- property-style tests for fairness, no starvation of control traffic, bounds and deterministic replay.

The reference model must be tested independently of network transport before integration. A later C++ implementation may be used for a low-overhead host path, but it must pass the same golden traces as Python.

## 6. FPGA / SoC implementation boundary

A practical first hardware block is an AXI-Stream packet scheduler:
- descriptor parser and range/fence checker;
- small route-table BRAM;
- per-class/per-destination FIFO banks;
- credit counters;
- deterministic deficit-round-robin arbiter;
- AXI-Stream output with ready/valid backpressure;
- performance counters readable over AXI-Lite.

Keep TLS/QUIC in the host CPU initially. Moving cryptographic transport into programmable logic is a separate project with a substantially larger verification and key-management burden. The hardware block should receive already-authenticated plaintext records from a trusted host boundary and return scheduled records to the QUIC adapter.

## 7. Qualification plan

1. Establish a new baseline using the same four-runner workload and record bytes, compression ratio, per-tile send/receive times, CPU time, connection count, retransmission/RTT metrics where available, and serial reference hash.
2. Benchmark current mux relay against direct two-peer QUIC using identical payload sizes and concurrency.
3. Extend direct QUIC from the existing two-peer experiment to a four-worker topology. Test all six peer pairs or a hub topology; do not infer full-mesh success from a two-peer test.
4. Integrate the CPU scheduler behind a feature flag. Compare packet ordering, correctness hashes, queue latency and CPU utilization against the unmodified adapter.
5. Only after measurable host-side benefit, synthesize the RTL and compare resource use, clock frequency, queue latency and end-to-end task time.

Acceptance requires exact application output hashes, authenticated peer identity, generation/epoch rejection, bounded memory under backpressure, deterministic scheduler traces, and no regression in relay fallback.

## 8. Key engineering distinction

A hardware scheduler can reduce local software overhead, wakeups, copies and queue contention. It cannot remove geographic RTT, NAT constraints, Internet congestion, or TCP head-of-line blocking. The highest-leverage network change remains using direct QUIC streams for bulk data where reachable, with the secure relay as fallback.