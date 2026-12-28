# MatrixFlow Cache-Resident Network Interface Prototype

**Status:** first software-defined datapath prototype committed; CI benchmark pending.
**Branch:** \`matrixflow-cache-hunter-v1\`
**Source:** \`experiments/cache_nic/matrixflow_cache_nic.cpp\`
**Workflow:** \`.github/workflows/matrixflow-cache-nic.yml\`

## 1. Objective

Prototype a MatrixFlow network-interface datapath whose packet descriptors, packet buffers, and intermediate state are arranged for cache-local processing. The first experiment compares a scalar packet-at-a-time reference against a 64-lane bit-sliced FP4 transformation.

The target is to reduce per-packet processing overhead and increase packet-processing throughput by batching, reusing cache-resident state, avoiding dynamic allocation in the hot path, and evaluating 64 symbols in parallel through bit-plane operations.

This is a software-defined NIC datapath running on a conventional CPU. It is not a physical NIC, FPGA, ASIC, or clockless processor. The CPU and cache still use hardware clocks. This experiment tests whether a MatrixFlow representation can reduce software work and memory movement before RTL synthesis.

## 2. Initial datapath

\`\`\`text
Ingress packet ring
      |
      v
64-byte packet + 64-byte descriptor
      |
      v
Length / integrity validation
      |
      v
16 FP4 symbols per packet
      |
      +---- scalar reference path
      |
      +---- MatrixFlow 64-lane bit-sliced path
                   |
                   v
            nonlinear FP4 LUT
                   |
                   v
          reconstruct 64 results
                   |
                   v
             checksum update
                   |
                   v
              egress ring
\`\`\`

Packet and descriptor structures are each aligned to 64 bytes. The prototype processes 64 packets per bit-sliced batch. Each packet contains 16 FP4-domain symbols stored as byte values 0..15 for clarity in the first prototype. The nonlinear transform is \`(x*x + 3*x + 5) mod 16\`.

The bit-sliced engine forms four 64-bit input planes per symbol, evaluates the 16-entry truth table through minterm masks, and reconstructs the output symbols. It validates each output against a scalar reference before timing results are accepted.

## 3. Initial test matrix

The workflow compiles with GCC \`-O3 -march=native\` and tests 1,024, 4,096, and 32,768 packets. These correspond to progressively larger packet/descriptor working sets. It records median scalar and bit-sliced processing times, packets/second, working-set size, and a deterministic digest.

The benchmark is intentionally short and staged. It does not launch a large runner cohort or long sweep.

## 4. Interpretation limits

- The current prototype is an in-memory packet-processing datapath, not live Ethernet or TCP/UDP transport.
- Packet buffers are ordinary CPU memory. The requested working set is not proof of cache residency.
- 64-bit bit-slicing is a software representation of 64 parallel logical lanes, not 64 physical FPGA lanes.
- CPU timing remains clocked. The architectural hypothesis is about dataflow and reduced per-packet control overhead, not literal elimination of CPU clock cycles.
- The first transform is an FP4-domain nonlinear symbol map, not a complete Ethernet/IP/TCP protocol stack.
- The benchmark must report exactness and scalar comparison even if bit-slicing is slower. No speedup is assumed.

## 5. Next engineering stages

1. **Measure this datapath:** compile, run three working-set sizes, verify exact output, and capture throughput.
2. **Add a real local transport boundary:** connect a UDP loopback ingress/egress adapter to the cache-resident ring. Measure end-to-end latency separately from in-memory processing.
3. **Add packet batching and persistent rings:** test batch sizes 1, 8, 16, 32, 64, and 128 with queue occupancy and tail-latency reporting.
4. **Add a controller circuit:** descriptor classification, destination selection, backpressure, drop/ retry counters, and independent control/data planes.
5. **Lower the proven datapath to RTL:** implement the descriptor controller and FP4 transform in SystemVerilog, then run Icarus/Verilator correctness tests and synthesis resource estimates.
6. **Compare transports:** TCP and UDP loopback first; then multi-runner MFC1 TCP with compact batched payloads. Network time and CPU datapath time must remain separate.

The key hardware question is whether MatrixFlow can make packet handling a batch-oriented, cache-local dataflow circuit with less per-packet instruction and memory overhead, then map the same exact logic into FPGA fabric.


## 6. Initial software benchmark results

The first benchmark completed successfully in run [52207793490](https://github.com/pirateal/MatrixFlow/actions/runs/52207793490). It used an AMD EPYC 9V74 runner with 32 MiB reported L3. All 3 sizes passed exact scalar/bit-sliced output comparison.

| Packets | Working set (input + output) | Scalar packets/s | Initial 16-minterm bit-sliced packets/s | Ratio |
|---:|---:|---:|---:|---:|
| 1,024 | 0.125 MiB | 67.72 M | 18.02 M | 0.266× |
| 4,096 | 0.5 MiB | 62.90 M | 18.20 M | 0.289× |
| 32,768 | 4 MiB | 44.94 M | 10.05 M | 0.224× |

The first bit-sliced kernel was slower because it formed 16 minterm masks per symbol and then reconstructed every packet lane.

A second implementation replaced the minterm decoder with a minimized Boolean network for the same nonlinear function. Run [52207878130](https://github.com/pirateal/MatrixFlow/actions/runs/52207878130) passed all exactness checks on an Intel Xeon Platinum 8370C runner with 48 MiB reported L3:

| Packets | Working set | Scalar packets/s | Minimized Boolean bit-sliced packets/s | Ratio |
|---:|---:|---:|---:|---:|
| 1,024 | 0.125 MiB | 56.05 M | 16.22 M | 0.289× |
| 4,096 | 0.5 MiB | 48.70 M | 16.34 M | 0.335× |
| 32,768 | 4 MiB | 44.03 M | 15.51 M | 0.352× |

The second runner is a different CPU allocation, so the two runs are not a controlled before/after speed comparison. Within the second run, the bit-sliced software implementation still trails the scalar reference by about 2.8–3.5×. This is the main engineering finding: converting array-of-structures packets into bit planes and back costs more than this small scalar transform. The next software design should keep packet payloads in plane form across multiple operations, so transposition is amortized instead of repeated for every operation.

## 7. Clock-free combinational RTL prototype

A separate synthesizable SystemVerilog module now implements the same 4-bit nonlinear FP4 transform over a 64-bit packet payload containing 16 symbols. It also calculates ingress and egress XOR checksums, preserves the destination field, and exposes valid/ready backpressure and an invalid-packet drop indication.

The RTL has **no clock input and no state registers**. It is a combinational logic block. This is a genuine clock-free combinational circuit description, but not a complete asynchronous NIC: when integrated into a conventional FPGA system, surrounding interfaces and timing constraints still matter. The absence of a clock port does not mean zero propagation delay or unlimited throughput. Synthesis and timing analysis are needed to estimate achievable frequency/handshake rate when connected to registered interfaces.

RTL files:
- `experiments/cache_nic/rtl/matrixflow_cache_nic_core.sv`
- `experiments/cache_nic/rtl/tb_matrixflow_cache_nic_core.sv`

The testbench checks every FP4 symbol at every payload position, 512 deterministic multi-symbol packets, checksum rejection, and downstream backpressure. The workflow now includes Icarus Verilog simulation and Yosys synthesis/statistics. The RTL verification result is pending its own workflow completion and must not be treated as passed until then.


## 8. RTL simulation and synthesis result — 2026-12-28

Workflow run [52207974900](https://github.com/pirateal/MatrixFlow/actions/runs/52207974900) completed successfully.

- Icarus Verilog exhaustive symbol/position test: 256 cases passed.
- Deterministic multi-symbol packets: 512 passed.
- Corrupt ingress checksum: correctly consumed and dropped.
- Valid packet under downstream backpressure: ready/valid behavior passed.
- Yosys elaboration and generic logic synthesis completed.

Yosys generic post-techmap statistics for `matrixflow_cache_nic_core`:

| Generic logic cell | Count |
|---|---:|
| AND | 227 |
| NOT | 66 |
| OR | 101 |
| XOR | 94 |
| **Total generic cells** | **488** |

This is a generic Boolean cell count after Yosys `techmap`, not an FPGA LUT count, ASIC gate-equivalent count, or timing result. No target FPGA family was selected and no place-and-route or static timing analysis has been performed.

The same run's software benchmark also passed all three working-set sizes on the workflow runner:

| Packets | Scalar packets/s | Minimized bit-sliced packets/s | Ratio |
|---:|---:|---:|---:|
| 1,024 | 64.35 M | 21.30 M | 0.331× |
| 4,096 | 59.38 M | 21.39 M | 0.360× |
| 32,768 | 60.72 M | 20.58 M | 0.339× |

The software bit-sliced implementation is still slower, despite the minimized Boolean equations. This reinforces the need to retain the plane-native representation across multiple pipeline stages rather than repeatedly gather and scatter packet symbols. The RTL result is encouraging as a real synthesizable combinational datapath, but its physical timing and area are not yet known.

## 9. Next experiment: live loopback NIC boundary

The next prototype should connect the software cache-resident ring to a real local UDP socket boundary. It should measure separately:
- UDP send/receive round-trip latency (median, p95, p99).
- Packet throughput and loss at increasing batch sizes.
- Cache-resident transform-only time.
- Full receive → ring → transform → send time.
- Scalar and MatrixFlow bit-plane data layouts.

This separates the physical/network-stack boundary from the MatrixFlow datapath. After local loopback is stable, the same compact packet format can be used between the existing MFC1/Pinggy workers. The first target should be lower CPU cost and better throughput under batching, not an unsupported promise of zero network latency.


## 10. UDP loopback experiment — first verified result

Workflow run [52208211303](https://github.com/pirateal/MatrixFlow/actions/runs/52208211303) completed successfully on a hosted runner with AMD EPYC 9V74 and reported 32 MiB L3 cache.

The Python UDP echo server received 10,000 packets and returned all 10,000. Each 64-byte packet carried 16 FP4-domain symbols; the echo path applied the nonlinear transform `(x*x + 3*x + 5) mod 16`. All returned payloads were checked against the expected transformed packet. No loss, malformed packets, or send errors were reported.

| Batch/window | Median RTT | p95 RTT | p99 RTT | Throughput |
|---:|---:|---:|---:|---:|
| 1 | 35.1 µs | 39.2 µs | 51.8 µs | 22,753 packets/s |
| 8 | 154.6 µs | 219.3 µs | 238.3 µs | 25,749 packets/s |
| 16 | 255.9 µs | 322.3 µs | 340.2 µs | 29,359 packets/s |
| 32 | 640.8 µs | 724.2 µs | 766.7 µs | 23,331 packets/s |
| 64 | 1,273.1 µs | 1,560.0 µs | 1,595.3 µs | 22,273 packets/s |

Interpretation:
- On this Python/socket prototype, a window of 16 gave the highest observed throughput, approximately 29.4k packets/s.
- Larger windows increased per-packet RTT substantially and did not improve throughput. This is a useful indication that batching must be tuned rather than maximized.
- These figures are a single hosted-runner loopback sample, not a hardware NIC benchmark or a controlled comparison with a conventional NIC driver.
- The timing includes Python, socket system calls, thread scheduling and loopback networking. It does not isolate cache-resident datapath latency.
- No CPU hardware performance counters were collected; cache residency is not proven.

Next iteration: replace the Python echo hot path with a C++ UDP ring implementation, retain the same packet format and correctness checks, and compare batch sizes with CPU affinity and repeated trials. Add a separate in-memory-only datapath timing so socket overhead and MatrixFlow processing cost can be distinguished.


## 11. Native C++ UDP loopback benchmark — verified

Workflow run [52208311501](https://github.com/pirateal/MatrixFlow/actions/runs/52208311501) added a native C++ UDP echo path alongside the Python reference. The C++ path uses a dedicated server thread, fixed 64-byte frames, a nonlinear FP4 transform and batched send/receive windows. The workflow compiled it with GCC `-O3 -march=native` and all tests passed.

The hosted runner reported 32 MiB L3. C++ results for 2,000 packets per window:

| Window | Median RTT | p95 RTT | p99 RTT | Throughput |
|---:|---:|---:|---:|---:|
| 1 | 26.24 µs | 29.60 µs | 42.89 µs | 36,977 packets/s |
| 8 | 34.21 µs | 47.67 µs | 54.34 µs | 95,461 packets/s |
| 16 | 53.19 µs | 76.74 µs | 79.67 µs | 118,997 packets/s |
| 32 | 85.41 µs | 116.56 µs | 126.94 µs | 147,922 packets/s |
| 64 | 162.08 µs | 225.19 µs | 241.83 µs | 154,658 packets/s |

The server echoed 10,000/10,000 frames with zero malformed frames. Every response was checked against the expected transformed payload. In this single run, window 64 achieved the highest throughput, while window 1 had the lowest RTT. This is the expected throughput/latency trade-off: batching amortizes syscall and scheduling overhead, but packets wait longer for the rest of the window.

The C++ path substantially outperformed the Python reference in this runner run, but this is not a controlled language-only comparison: implementations, scheduling, and execution timing differ. These are loopback socket measurements, not physical NIC throughput. They do not prove cache residency or remove kernel/network-stack overhead. Repeat trials and hardware counters are needed before drawing performance conclusions.

**Next:** add repeated trials, warm-up, CPU affinity, and per-stage timestamps; then replace the socket echo thread with a persistent cache-aligned ring and compare copy-based versus zero-copy-style ownership transfer. Keep network RTT and in-memory processing measurements separate.


## 12. Cache-resident controller integration — next validation pass

The cache NIC prototype and the four-node asynchronous FP4 RTL fabric are now two views of the same design direction:

- **CPU/cache view:** packet descriptors and FP4 payloads are held in aligned memory and processed as batches. This is a clocked software implementation; cache locality and measured CPU throughput are the relevant metrics.
- **RTL view:** four independent combinational FP4 nodes process permuted views of the same request and combine grant/drop/hold, route, priority, and signature outputs. This is a clock-free combinational logic network; FPGA placement/routing estimates and a safe asynchronous completion protocol are the relevant metrics.

The next validation pass reruns the compact 1,024 / 4,096 / 32,768 packet working sets, then maps the four-node RTL fabric to iCE40 HX8K. These measurements must remain separate: CPU packets/s cannot be compared directly with FPGA path delay, and neither proves cache residency or board-level timing by itself.

The longer-term cache-native design should keep data in a plane-native representation across multiple operations. The previous scalar-versus-bit-sliced measurements show that repeatedly packing and unpacking bit planes is currently a bottleneck. The experiment therefore needs to test a multi-stage pipeline that performs several FP4 operations before reconstructing packet bytes, while preserving a scalar reference for exactness.
