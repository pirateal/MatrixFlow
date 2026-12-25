# MatrixFlow Von Neumann Architecture

A hardware-engineering research branch exploring whether the functional components of a conventional stored-program computer can be represented and executed using MatrixFlow multidimensional structures.

**Branch:** `mf-von-neumann-architecture`  
**Baseline:** `mf-npu/olmoe-expert-v1`

## Objective

Build a complete, testable classical reference computer first, then replace or augment each component with MatrixFlow representations while preserving exact architectural behaviour.

This is not a claim that clockless operation or energy savings have already been achieved. The project separates:
1. **Functional equivalence** — exact instruction, state and memory behaviour.
2. **MatrixFlow representation** — multidimensional state, logic and dataflow encodings.
3. **Execution implementation** — CPU reference, optimized CPU kernels, FPGA/RTL and eventually physical circuits.
4. **Measured benefit** — latency, throughput, energy, area, memory traffic and correctness against the baseline.

## Hardware blocks to reproduce

- Main memory and address/data/control paths
- Program counter, instruction register and decoder
- Register file and status flags
- ALU: add, subtract, Boolean operations, shifts, compare
- Control unit and sequencing
- Load/store and bus interface
- Stack, branches, interrupts and I/O
- Clocked baseline, then event-driven/local-handshake alternative
- Cache and memory hierarchy
- Optional DMA and peripheral controllers

## Current implementation status

The branch now contains an 8-bit reference CPU and a substantially expanded synchronous 16-bit stored-program CPU. The 16-bit design integrates the execution unit, selectable register-file layouts, ALU, unified 256 × 16-bit memory, arbiter and fetch/execute controller. It supports direct and register-indirect memory operations, branches, extended arithmetic, a memory-backed CALL/RET stack with configurable bounds, illegal-instruction trapping and optional fetch fusion.

The CPU is functional RTL under simulation and synthesis. An independent instruction-level 16-bit Python reference model and focused unit tests have now been added. Instruction-by-instruction RTL differential testing and final v1 sign-off remain open. The design is synchronous and is not yet a physical FPGA/ASIC implementation.

See:
- [Architecture and component mapping](ARCHITECTURE.md)
- [Research roadmap and acceptance tests](ROADMAP.md)
- [16-bit ISA](CPU16_ISA.md)
- [Integrated CPU specification](UNIFIED_CPU16.md)
- [v1 release checklist](CPU_V1_RELEASE_CHECKLIST.md)
- [Golden-model simulator](reference/)

## Engineering rule

Never call a representation “faster”, “clockless”, “lossless” or “lower power” without a reproducible measurement and a clearly defined comparison. Keep conventional behaviour as the correctness oracle throughout.

## Register-file experiment

The original 8 × 8-bit register-file experiment established the first word-major versus bit-plane comparison. The later 16-bit CPU now has four explicit register-file representations plus an AUTO policy selected from the measured fetch mode.

- Design and semantics: [REGISTER_FILE.md](REGISTER_FILE.md)
- Python golden and bit-plane models: [reference/register_file.py](reference/register_file.py)
- RTL implementations: [rtl/conventional_regfile8x8.v](rtl/conventional_regfile8x8.v) and [rtl/matrixflow_regfile8x8.v](rtl/matrixflow_regfile8x8.v)
- Equivalence testbench: [rtl/tb_matrixflow_regfile8x8.v](rtl/tb_matrixflow_regfile8x8.v)

The comparison deliberately keeps the state capacity equal (56 writable bits). The question is whether the transposed layout changes muxing, fan-out, or routing after synthesis.


## Program-counter experiment

The 8-bit PC now has conventional and MatrixFlow bit-plane RTL implementations, with matching Python state models and directed/randomized equivalence tests. See [PROGRAM_COUNTER.md](PROGRAM_COUNTER.md), [Python model](reference/program_counter.py), and [RTL testbench](rtl/tb_program_counter8.v). The control priority is reset, load, increment, hold.


## Integrated CPU core

A first 8-bit stored-program CPU now connects the PC, register file, instruction decoder/control, and ALU. Set `LAYOUT=0` for conventional register/PC storage or `LAYOUT=1` for MatrixFlow bit-plane storage. See [CPU8.md](CPU8.md), [RTL core](rtl/matrixflow_cpu8.v), and [integration testbench](rtl/tb_matrixflow_cpu8.v). The instruction ROM remains external. The CPU now has a 16 x 8-bit data RAM and LOAD/STORE instructions; see [CPU8.md](CPU8.md) and [LOAD/STORE testbench](rtl/tb_matrixflow_cpu8_memory.v).


## Data-memory layout experiment

A matching 16 x 8-bit RAM pair now compares conventional word storage with eight MatrixFlow bit planes. Both expose asynchronous read and synchronous write semantics and are checked against a common expected-memory model. See [data RAM specification and results](DATA_RAM.md), [conventional RTL](rtl/conventional_data_ram16x8.v), [MatrixFlow RTL](rtl/matrixflow_data_ram16x8.v), and [testbench](rtl/tb_data_ram16x8.v). CI also gathers generic Yosys statistics for both implementations.


## Four-bank memory bus experiment

A new six-bit memory address selects one of four 16 x 8-bit banks (64 bytes total). The explicit request interface has `valid`, `write_enable`, `address`, `write_data`, `read_data`, and a zero-wait `ready` signal. Both conventional word storage and MatrixFlow bit-plane storage are tested with the same traffic. See [BANKED_MEMORY_BUS.md](BANKED_MEMORY_BUS.md), [bus RTL](rtl/matrixflow_banked_memory4x16x8.v), and [testbench](rtl/tb_banked_memory_bus4x16x8.v).

This is one single-request channel, not four parallel memory ports: bank selection organizes address space but does not increase bandwidth by itself.


The CPU can optionally use the four-bank memory bus with register-indirect LOADR/STORER operations to address all 64 bytes. See [CPU8.md](CPU8.md) and [banked CPU testbench](rtl/tb_matrixflow_cpu8_banked.v).


## Shared von Neumann memory

The shared 256 x 16-bit memory exposes one request channel for instruction fetch and data accesses. Both use the same address and data path; instruction-fetch writes are blocked. A two-client round-robin arbiter now selects fetch or data requests and exposes separate ready handshakes, with bounded waiting under sustained contention. See [SHARED_MEMORY.md](SHARED_MEMORY.md), [memory RTL](rtl/von_neumann_shared_memory256x16.v), [arbiter RTL](rtl/von_neumann_memory_arbiter.v), [memory testbench](rtl/tb_von_neumann_shared_memory256x16.v), and [arbiter testbench](rtl/tb_von_neumann_memory_arbiter.v). A fetch/execute bus controller now sequences instruction fetch, execution-unit data requests, branch PC updates and HALT over the same shared port. See [controller RTL](rtl/von_neumann_cpu_bus_controller.v), [controller testbench](rtl/tb_von_neumann_cpu_bus_controller.v), and [shared-memory specification](SHARED_MEMORY.md). The controller is a sequencing shell with an external execution-unit interface; full integration of the earlier 8-bit register-file/ALU datapath remains future work.


## Integrated 16-bit shared-memory CPU

The integrated 16-bit CPU now supports ADD/XOR/AND/OR, LDI, direct LOAD/STORE, register-indirect LOADR/STORER, JMP, JZ and HALT. Instruction fetch and data operations use the same single-port 256 × 16 memory. Both conventional word-major and MatrixFlow bit-plane register files are supported, with five selectable ALU carry layouts. An optional execute-cycle successor-fetch mode is available while the original fetch-then-execute controller remains the default. The RTL tests cover memory back-pressure, generated instruction streams, indirect addressing through R0/R1/R7, and self-modifying code. See [UNIFIED_CPU16.md](UNIFIED_CPU16.md), [16-bit ISA](CPU16_ISA.md), [fetch fusion](CPU16_FETCH_FUSION.md), [CPU top](rtl/von_neumann_cpu16.v), [execution unit](rtl/von_neumann_cpu16_execution_unit.v), and the CPU testbenches.


## 16-bit CPU register-file layout experiment

A dedicated two-read/one-write 8 x 16-bit register file now compares conventional word-major storage with a MatrixFlow bit-plane transpose (16 planes x 7 writable registers). Both preserve the same 112 writable state bits and hardwired-zero R0 semantics. The test checks all 64 read-port address pairs after directed walking patterns and 3,000 deterministic randomized writes. CI also gathers generic Yosys statistics for both layouts. See [specification](CPU16_REGISTER_FILE.md), [RTL](rtl/von_neumann_cpu16_register_file.v), and [testbench](rtl/tb_von_neumann_cpu16_register_file.v).


## 16-bit 4x4 carry-lattice ALU

A second ALU implementation is now available as a selectable CPU parameter. The reference uses native RTL arithmetic; the MatrixFlow candidate divides the 16-bit adder into four 4-bit groups, computes local generate/propagate terms and combines group carries with explicit lookahead equations. The standalone test checks directed carry boundaries and 50,000 deterministic randomized operations. The integrated CPU test compares all four combinations of conventional/bit-plane register files and reference/lattice ALUs cycle by cycle. See [ALU experiment](CPU16_MATRIXFLOW_ALU.md), [RTL](rtl/von_neumann_cpu16_alu.v), and [testbench](rtl/tb_von_neumann_cpu16_alu.v).


## 16-bit CPU instruction set and register-indirect memory

The 16-bit CPU now has a documented compact ISA with NOP, LDI, ADD/XOR/AND/OR, direct LOAD/STORE, JMP/JZ, register-indirect LOADR/STORER and HALT. LOADR uses the register named by `ra` as its effective address; STORER uses the two register-file read ports in parallel for source data (`rd`) and base address (`ra`). Both operations use the existing shared-memory arbiter and wait/ready handshake.

- [16-bit ISA and instruction formats](CPU16_ISA.md)
- [Execution-unit RTL](rtl/von_neumann_cpu16_execution_unit.v)
- [Indirect-memory CPU testbench](rtl/tb_von_neumann_cpu16_indirect_memory.v)

The indirect test compares a conventional baseline with fused-fetch CPUs using both register-file layouts and both native/hybrid ALU layouts. It also exercises deterministic memory wait states.

## Single-port execute/fetch fusion

The CPU can set `PIPELINED_FETCH=1` to use the shared memory port during a completed non-memory instruction to fetch its successor. Branch targets are fetched directly; a stalled successor request holds the PC and current instruction and suppresses repeated execution. LOAD/STORE/LOADR/STORER remain serialized with instruction fetch because the design retains one physical memory port. The default remains `PIPELINED_FETCH=0` so the original fetch-then-execute behavior remains available as a baseline.

- [Fetch-fusion design, workload and latency results](CPU16_FETCH_FUSION.md)
- [Fused-fetch controller test](rtl/tb_von_neumann_cpu_bus_controller_fetch_fusion.v)
- [Full-CPU baseline/fused comparison](rtl/tb_von_neumann_cpu16_fetch_fusion.v)
- [Instruction-mix workload sweep](rtl/tb_von_neumann_cpu16_fusion_workload_sweep.v)
- [Deterministic generated-program differential test](rtl/tb_von_neumann_cpu16_fetch_fusion_random.v)

The measured short-program sweeps show fewer cycles for ALU-heavy, taken-branch-heavy, mixed-branch and LOAD/STORE-heavy programs, including tests with 0, 1 and 3 configured memory wait cycles. These are RTL cycle-count comparisons, not physical clock-frequency or silicon-speed measurements.

## 16-bit memory-backed CALL/RET stack and bounds

The 16-bit CPU uses a descending stack in unified memory. The default legal range is `0xE0..0xFF` (32 words). CALL pushes the zero-extended `PC+1`; RET reads the saved return address. Both operations use the shared-memory handshake and serialize with instruction fetch.

The execution unit tracks stack depth and traps an empty-stack RET or a CALL beyond the configured capacity before issuing a memory transaction. The sticky `debug_stack_fault` output reports a stack-bound fault.

- [ISA and stack semantics](CPU16_ISA.md)
- [Integrated CPU specification](UNIFIED_CPU16.md)
- [CALL/RET design](CPU16_CALL_RETURN.md)
- [Nested-call testbench](rtl/tb_von_neumann_cpu16_call_return.v)
- [Stack-bound testbench](rtl/tb_von_neumann_cpu16_stack_bounds.v)

The tests compare conventional, bit-plane and one-hot register-file configurations and check that a fault does not corrupt memory.