# MatrixFlow Five-Node Cache-Logic Fabric — Experiment Record

Date: 2026-12-28  
Branch: `matrixflow-cache-hunter-v1`

## Objective

Test a five-machine MatrixFlow processing fabric in which each worker runs a bounded, cache-oriented local logic workload and communicates computed data to its peers over a live TCP path. In parallel, test a synthesizable SystemVerilog MatrixFlow node on five independent runners.

## Experiment A — five independent RTL nodes

Workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52205484146

- Five GitHub-hosted runners independently compiled the SystemVerilog node with Icarus Verilog.
- Each simulated modulo-16 addition, XOR, nonlinear mixing and rotate/XOR test vectors.
- Each node emitted a 32-bit hardware-formatted packet.
- All five nodes waited for the full packet set, then each receiver validated all five packets.
- Result: all five node jobs and the summary job passed; 25 receiver-to-packet validations succeeded.

Transport boundary: this RTL-to-RTL experiment used run-scoped GitHub Actions artifacts as store-and-forward transport. It was not a live socket or an Ethernet implementation.

## Experiment B — cache-oriented MatrixFlow logic plus live TCP mesh

Workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52205484131

- Five independent runners compiled and executed `cache_virtual_logic_node.cpp`.
- The engine packs two four-bit MatrixFlow symbols per byte and evaluates a fused transform using Z16 addition, XOR, nonlinear mixing and nibble rotation.
- An exhaustive 16×16 nibble truth-table check passed on every node (256 input pairs).
- Each worker ran 128 passes over three working-set configurations:
  - 4,096 bytes per plane; 12,288 bytes total across three live arrays.
  - 32,768 bytes per plane; 98,304 bytes total.
  - 262,144 bytes per plane; 786,432 bytes total.
- Each worker produced a 16 KiB output payload from its computed largest working set.
- The payload was sent over MFC1 frames through temporary Pinggy TCP tunnels to each of the other four nodes.
- Each peer verified the SHA-256 digest and returned an acknowledgement.

Verified result:

- 5/5 workers completed successfully.
- 20/20 directed peer links passed.
- 80 data frames were acknowledged.
- 1,310,720 bytes (1.25 MiB) of computed payload were transferred.
- Each worker reported 4/4 outbound peer links passing.

The reported software-loop throughput across the five workers was approximately 1.80–2.82 billion counted MatrixFlow primitive operations per second for these short runs. This is an algorithmic operation count from the C++ loop, not a measured FPGA clock rate, silicon gate throughput, or cache bandwidth.

## What this proves

1. A local MatrixFlow logic engine can operate on compact, cache-oriented working sets on each independent CPU.
2. Its computed output can be transported between five geographically independent runner instances through a live TCP tunnel fabric.
3. MFC1 framing, peer identity fields, payload length and SHA-256 integrity checking work in this five-node test.
4. A separate synthesizable RTL node can be compiled, simulated and verified on all five runners.

## What it does not prove

- CPU cache is not physically reconfigurable FPGA fabric. This is a software-defined logic engine using CPU instructions and cache-resident data.
- The working sets are candidate cache sizes only. The operating system and CPU control cache residency and eviction; this experiment did not lock data in cache or collect hardware cache hit/miss counters.
- Cache capacities from different hosts are not pooled into one coherent cache.
- The live TCP test transported output from the native C++ cache-oriented engine. It did not yet send the SystemVerilog simulator's internal signals directly through MFC1.
- No physical FPGA, modem, network-controller silicon or ASIC was programmed or fabricated.

## Next engineering steps

1. Add per-runner cache topology and CPU inventory to the same result artifact, including L1/L2/L3 sizes and sharing groups.
2. Bridge the RTL packet interface to the MFC1 transport so a simulated hardware node's packet, not only the C++ engine output, crosses the live TCP mesh.
3. Implement a distributed MatrixFlow operation: assign matrix tiles to nodes, exchange operands or partial results, verify reconstruction and compare one-node versus five-node execution.
4. Add measured cache counters where runner permissions and hardware support permit; keep inferred cache capacity separate from measured hit/miss data.
5. Synthesize the RTL with an FPGA toolchain and, when physical hardware is available, compare simulated, software-emulated and FPGA implementations.

## Interpretation

The current result is a successful five-node software-defined compute-and-communication fabric plus a separately verified five-node RTL simulation. It is a useful foundation for a MatrixFlow hardware architecture, while preserving the distinction between cache-resident software logic, simulated circuits and physical reconfigurable hardware.
