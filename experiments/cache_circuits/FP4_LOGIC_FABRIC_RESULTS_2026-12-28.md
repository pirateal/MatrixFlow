# MatrixFlow FP4 logic fabric — first GitHub runner results

Date: 2026-12-28  
Branch: \`matrixflow-three-architecture-lab\`  
Test commit: \`ecc1001a7786011ad0c392de59200afb2e23a2cf\`  
Workflow: [MatrixFlow FP4 Logic Fabric, run 52275845488](https://github.com/pirateal/MatrixFlow/actions/runs/52275845488)  
Artifact: \`matrixflow-fp4-logic-fabric\` (artifact ID 18041822254)

## Result

<badge color="success">PASS</badge> The GitHub Actions job completed successfully. Compilation with \`-O3 -march=native -Wall -Wextra -Werror\`, gate and ALU validation, MF4-0 CPU comparison, all benchmark profiles, checksum pairing, and artifact upload passed.

Correctness coverage:
- All 16 two-input LUT2 truth-table descriptors.
- All 1,024 combinations of two 4-bit operands and four ALU operations.
- MF4-0 instruction flow including MOVI, ADD, XOR, AND, OR, JZ taken/not-taken, JMP and HALT.
- Exact byte-for-byte output equality and matching checksums for all six benchmark profiles.

## Runner

- Guest-visible CPU: AMD EPYC 9V74 80-Core Processor.
- Four logical CPUs exposed to the job.
- Hyper-V full virtualisation; Microsoft hypervisor vendor.
- Guest-reported cache: L1 data 64 KiB across 2 instances; L1 instruction 64 KiB across 2 instances; L2 2 MiB across 2 instances; L3 32 MiB in one shared instance.

This is a hosted virtual machine. The guest cache report does not establish exclusive access to the physical host cache or physical-core topology.

## Measurements

The benchmark executes the same logical four-bit ALU workload through a scalar reference and a 64-lane FP4 LUT2 bit-sliced implementation. Throughput is reported as completed four-bit lane results per second, not Boolean gate count or DRAM bandwidth.

| Logical input footprint | Lanes | Bit-sliced tile footprint | Scalar G lane-results/s | Bit-sliced G lane-results/s | Ratio |
|---:|---:|---:|---:|---:|---:|
| 4 KiB | 1,024 | 1,792 B | 0.878 | 15.134 | 17.2× |
| 16 KiB | 4,096 | 7,168 B | 0.797 | 15.460 | 19.4× |
| 64 KiB | 16,384 | 28,672 B | 0.795 | 15.500 | 19.5× |
| 256 KiB | 65,536 | 114,688 B | 0.205 | 15.090 | 73.6× |
| 1 MiB | 262,144 | 458,752 B | 0.187 | 15.130 | 80.9× |
| 4 MiB | 1,048,576 | 1,835,008 B | 0.185 | 15.031 | 81.1× |

The packed tile stores 64 independent lanes in 112 bytes. The scalar reference uses four byte arrays per lane (A, B, operation and result), or 256 bytes for 64 lanes. The bit-sliced representation therefore occupies 43.75% of that reference footprint for this workload. This is a data-layout comparison, not a claim of general-purpose compression.

Checksums by profile matched between both implementations:
- 4 KiB: \`849a6848dab6cfb1\`
- 16 KiB: \`6153e7a7b1dc5404\`
- 64 KiB: \`8b41890e4ebbf454\`
- 256 KiB: \`ea7459509914b950\`
- 1 MiB: \`1435eaa34c8406b5\`
- 4 MiB: \`e92963d144aa0a28\`

## Interpretation

The result is encouraging: the bit-sliced circuit path sustained approximately 15.0–15.5 billion logical four-bit lane results per second across the tested profiles, while the scalar C reference ranged from approximately 0.185 to 0.878 billion. The ratio is specific to this gate composition, compiler, runner and reference implementation. It is not a prediction that every MatrixFlow circuit, CPU or application will see the same gain.

The result demonstrates that:
1. A four-bit LUT2 descriptor can represent each of the 16 two-input Boolean functions.
2. Gate compositions can implement a four-bit ripple-carry ALU.
3. Sixty-four independent datapaths can be represented as bit planes and evaluated with ordinary 64-bit CPU instructions.
4. A small instruction-executing processor model can use that gate-evaluated ALU and match a conventional reference.
5. The packed representation reduces the stored working set for this specific benchmark.

It does **not** show that cache has become FPGA fabric, that the circuit executes without CPU instructions, or that the whole MF4-0 CPU is already expressed as a gate graph. Its instruction fetch, decode/control, program counter and register state remain host-C code. The cache footprint values also do not prove that a profile remained resident during execution.

## Next experiments

1. Build a generic gate-netlist graph: each node carries a four-bit LUT2 descriptor and references input wires. Compile the graph into topological order and then into bit-sliced tiles.
2. Rebuild the MF4-0 control plane in that graph: PC incrementer, instruction decoder, branch mux, register write enables, status flags and state feedback.
3. Expand the datapath with a shifter, comparator, multiply/accumulate and wider ALUs; compare gate-defined and native implementations.
4. Add cache-thrash and CPU-affinity tests, then multi-core partitioning. Collect PMU counters only where the runner allows access.

The next milestone is not a bigger arbitrary benchmark. It is proving that a reusable FP4 circuit graph can generate and execute multiple different digital blocks without hand-writing each datapath.
