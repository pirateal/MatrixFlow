# MatrixFlow CPU/NPU System Architecture

**Status:** a combined CPU/NPU shared-memory SoC RTL top is implemented as a proof-of-integration prototype; final reset/abort, contention, extended workload, target synthesis and hardware sign-off remain open.

This document records the implemented blocks, their real interfaces, the integration boundary, and the remaining sign-off gates. It deliberately separates verified RTL behavior from target-hardware claims.

## 1. System intent

MatrixFlow combines a deterministic stored-program CPU with a data-parallel FP4 processing fabric and a multidimensional symbolic control mesh.

The intended system is:

```text
                 CPU software / runtime
                          |
                  CPU command + status
                          |
       +------------------+-------------------+
       |                                      |
+------v-------+                       +------v-------+
| 16-bit CPU   |                       | NPU control  |
| fetch/execute|                       | + scheduler  |
+------+-------+                       +------+-------+
       |                                      |
       |                         +------------v-----------+
       |                         | activation/weight load |
       |                         | 64-bit read interface  |
       |                         +------------+-----------+
       |                                      |
       |                         +------------v-----------+
       |                         | FP4 vector staging     |
       |                         | one vector pair per PE |
       |                         +------------+-----------+
       |                                      |
       |                 +--------------------v------------------+
       |                 | rectangular FP4 processing array     |
       |                 | 16-lane E2M1 dot product per PE       |
       |                 +--------------------+------------------+
       |                                      |
       |                         +------------v-----------+
       |                         | numerical result path  |
       |                         +------------------------+
       |
       |                         +------------------------+
       +------------------------>| symbolic lattice mesh  |
                                 | nonlinear event/control |
                                 +------------------------+
```

The diagram shows the implemented matrixflow_cpu_npu_soc RTL composition. It is a simulation-verified integration prototype, not a hardened SoC or physical chip.

## 2. CPU subsystem

The CPU core was developed on `mf-von-neumann-architecture`; this integration branch instantiates it in external-memory mode and connects it to the shared-memory arbiter, common RAM and NPU MMIO interface.

Implemented CPU characteristics:
- 16-bit stored-program instruction and data words.
- Single-issue fetch/execute controller.
- Eight 16-bit architectural registers.
- 256 × 16-bit unified RAM in the combined SoC; the standalone CPU top retains its internal-memory option.
- One physical memory request path shared by instruction fetch and data access.
- Ready/valid request behavior, with tests for stalled requests, reset abort/recovery, stack bounds, CALL/RET, loads/stores, and fetch fusion.
- Configurable register-file and ALU structural layouts for controlled comparison.

The CPU retains an optional internal-RAM configuration. In the combined SoC it exposes an 8-bit word-address/16-bit data request interface to the system arbiter. CPU data accesses in MMIO range 0xE0..0xE6 configure and control the NPU and read PE results, accumulators and lattice events.

## 3. NPU numerical datapath

The NPU numerical path currently consists of:

1. **E2M1 FP4 format.** Four-bit finite floating-point encoding with one sign bit, two exponent bits, one fraction bit and exponent bias 1. All 16 encodings are finite.
2. **16-lane dot unit.** Exact integer products are accumulated before one final FP4 rounding step. The unit exports the integer accumulator and overflow/inexact/underflow flags.
3. **Rectangular PE array.** Independent dot-product PEs with per-PE result valid/ready handshakes.
4. **Batch controller.** Launches a complete rectangular batch, tracks completion dispatch, and waits for numerical results and control-mesh work to drain.
5. **Stream adapter.** Stages one activation/weight vector pair per PE and launches when the whole configured batch is present.
6. **Memory front end.** Loads those vectors through an explicit read request/response interface.

The current integration tests cover 2×2 and 4×3 configurations. The v1 lattice/controller/memory interfaces limit the fine mesh to at most 15 PEs plus one parent node. A 4×3 fabric therefore contains 12 numerical PEs and one symbolic parent node.

## 4. Symbolic lattice/control path

The symbolic mesh is a separate control plane. Its four-bit node state is a bit-set/control value; it is not the FP4 floating-point representation.

PE completion is translated into a symbolic token containing the completion marker and arithmetic status flags. A PE's numeric result remains on the numerical output path. The mesh handles propagation, neighbour interaction, coarse/fine feedback and notifications with back-pressure.

This separation is intentional: numerical values are not silently reinterpreted as symbolic lattice state.

## 5. Memory front-end contract (v1)

The new `matrixflow_fp4_lattice_memory` module uses a simple, CPU-testable protocol:

- 32-bit **byte** addresses.
- One 64-bit read response per request.
- At most one read outstanding.
- An activation region and a weight region, each contiguous by PE.
- One 16-lane vector occupies 8 bytes.
- For PE index `p`, addresses are `activation_base + 8*p` and `weight_base + 8*p`.
- Request valid/address remain stable until request ready.
- Response valid/data/error are accepted only in the matching response-wait state.
- On a memory error, the operation reports an error and flushes the partially staged fabric before a subsequent job can begin.
- Successful completion is reported only after the compute fabric drains.

This is a portable handshake contract, not a DMA engine. The `matrixflow_memory16_to_npu64_bridge` and `matrixflow_fp4_lattice_memory16` now adapt this path to the CPU's 16-bit, 256-word RAM interface. A 64-bit vector is reconstructed from four sequential 16-bit words in little-endian order. The bridge rejects unaligned addresses and any 64-bit block outside the 512-byte RAM range. Version 1 still does not provide bursts, multiple outstanding reads, cache coherency, address translation, interrupts, or a system-wide memory arbiter.

## 6. CPU-to-NPU integration boundary

The first synchronous shared-memory CPU/NPU integration top is now in the branch. The CPU's internal fetch/data controller still serializes CPU requests; the system-level arbiter then arbitrates that single CPU stream against NPU 16-bit word reads. CPU MMIO accesses are decoded before the shared RAM.

- CPU memory is 256 × 16 bits with an 8-bit word address.
- The NPU loader uses 32-bit byte addresses and 64-bit vectors; the new width bridge converts each vector into four 16-bit word requests.
- The `matrixflow_fp4_lattice_memory16` wrapper exposes a standard 16-bit RAM request port, ready signal and read data input, making it suitable as a second memory client.
- The CPU now has an `EXTERNAL_MEMORY=1` option that exposes the original 16-bit request/response channel while preserving its default internal-RAM mode.
- A CPU/NPU round-robin shared-RAM arbiter and a first combined `matrixflow_cpu_npu_soc` top are now implemented. The SoC exposes CPU data-side MMIO for programming activation/weight bases, launching the NPU, polling completion, and reading a selected FP4 result and accumulator. It currently has no interrupt controller, cache, burst DMA or full system bus fabric.

The next integration layer must choose and verify one of these topologies:

### A. Shared-memory SoC

Refactor the CPU top level to expose its memory request channel, add the existing NPU 16-bit memory client, and arbitrate CPU fetch/data traffic with NPU vector loads. The width bridge is now implemented; the remaining work is the shared arbitration, external-memory CPU core and MMIO/command interface.

### B. Separate NPU memory with explicit host loading

Keep the CPU's internal memory intact initially. Add a host-visible command and status block plus a deterministic loader path into NPU-local SRAM/BRAM. This is easier to validate as a first combined top level, but requires an explicit host transport.

### MMIO register map in the first SoC prototype

| Address | Access | Meaning |
|---|---|---|
| `0xE0` | write bit 0 / read status | Start command; status exposes start-ready, busy, done, results-valid and error |
| `0xE1` | read/write | Activation base, 16-bit byte address |
| `0xE2` | read/write | Weight base, 16-bit byte address |
| `0xE3` | read/write | Selected PE index |
| `0xE4` | read | Selected FP4 result, valid bit and arithmetic flags |
| `0xE5` | read | Selected PE exact integer accumulator |
| `0xE6` | read | Last symbolic lattice event |

The integrated top defaults to a 4×3 (12-PE) fabric. CPU-driven 2×2 bring-up and 4×3 scaling tests use activation byte base `0x40`, weight byte base `0xA0`, the default 256×16 RAM, and a CPU software loop that waits for the NPU done bit before reading the selected FP4 result, accumulator and last lattice event. For 12 PEs, the activation words occupy RAM words 32–79 and weight words 80–127, leaving the CPU program, stack and MMIO address window separate. The MMIO and memory mapping are an initial integration contract; software ABI and interrupt behavior are not finalized.

The first top-level implementation is still subject to CPU-only end-to-end simulation and Yosys hierarchy/synthesis checks. The new combined 2×2 and 4×3 testbenches explicitly insert shared-RAM wait states and verify CPU/NPU contention and readback. It is not yet a signed-off SoC. The first implementation should favor deterministic handshakes and data-integrity tests over speculative throughput optimization.

## 7. Required CPU/NPU sign-off gates

The complete architecture is not sign-off complete until all of these are done:

1. **Memory front-end CI:** compile, simulate the RAM protocol, verify errors/retry and synthesize the wrapper.
2. **Arbitration sign-off:** verify sustained CPU/NPU contention, stalled grants, reset and no lost/duplicated transactions in the combined top.
3. **Command/status hardening:** finalize software-visible status bits, clear-on-write behavior, error/recovery semantics, PE selection and optional interrupts.
4. **Top-level sign-off:** verify all CPU, NPU loader, FP4 array, symbolic mesh and MMIO paths in the combined SoC without bypassing ready/valid contracts.
5. **Contention and abort tests:** test CPU fetch/data and NPU memory traffic concurrently; verify fairness, no duplicate writes, no dropped responses, reset during every protocol phase, and recovery after faults.
6. **Numerical acceptance:** compare real model-layer workloads against an independent reference, including accumulation precision and conversion boundaries.
7. **Scaling:** test larger PE counts, partial batches, tiling, and weight/activation reuse.
8. **Implementation evidence:** run target FPGA synthesis/place-and-route or ASIC library mapping/timing/power analysis. Generic Yosys cell counts alone are not PPA.
9. **Hardware validation:** demonstrate the design on a specified FPGA or silicon platform before claiming real hardware speed, energy, or throughput.

## 8. Clocking and physical interpretation

All RTL described here is synchronous and clocked. The lattice topology is a structural computation/control organization, but the present RTL is not a physical clockless implementation. Any asynchronous or event-driven circuit version requires a separate handshake, timing and metastability design, plus independent verification.

No performance, power, density or energy advantage is claimed from the current generic synthesis data. Those claims require measured comparisons on the same target, constraints and workload.

## 9. Current implementation map

| Block | Current implementation | State |
|---|---|---|
| 16-bit CPU | `von_neumann_cpu16`, CPU bus controller, shared 256×16 RAM | Independently validated on CPU branch |
| Symbolic tile/mesh | Four-bit tile and rectangular mesh RTL | Validated on CPU-only CI |
| FP4 arithmetic | E2M1 16-lane dot unit | RTL/Python differential validation passed |
| FP4 array | Parameterized rectangular array | 2×2 and 4×4 tests passed |
| FP4/lattice controller | Batch controller, PE event dispatch, result/control separation | 2×2 and 4×3 tests passed |
| Stream adapter | Per-PE activation/weight staging | 4×3 test committed; CI currently pending |
| Memory front end | 64-bit read protocol, error flush/retry | Added with testbench; CI validation pending |
| Width bridge | Four 16-bit RAM reads → one 64-bit NPU vector | Added with directed stall/alignment test; CI validation pending |
| NPU-on-CPU-width RAM wrapper | Loader + bridge + external 8-bit word-address RAM port | Added with 2×2 end-to-end RAM test; CI validation pending |
| External-memory CPU mode | Optional 16-bit CPU request port; internal RAM remains default | Added; standalone regression and SoC integration CI pending |
| CPU/NPU RAM arbiter | Fair round-robin CPU vs NPU 16-bit RAM request selection | Added; unit and integrated wait-state simulation CI pending |
| CPU/NPU SoC top | Shared 256×16 RAM, MMIO start/base/status/result/event registers, CPU polling/readback | Added with 2×2 and 4×3 integration benches; complete CI pending |
