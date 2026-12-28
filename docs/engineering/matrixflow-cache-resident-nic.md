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
