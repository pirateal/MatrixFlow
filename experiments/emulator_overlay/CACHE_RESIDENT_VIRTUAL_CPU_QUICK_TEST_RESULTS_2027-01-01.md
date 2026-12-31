# Cache-Resident Virtual CPU Quick Test — Results

Date: 2027-01-01  
Workflow run: https://github.com/pirateal/MatrixFlow/actions/runs/52986914684  
Branch: `matrixflow-qemu-tcg-backend-exploration-v1`

## Question tested

Can MatrixFlow represent many independent logical CPU contexts as bit planes in a cache-resident data structure, execute a small common instruction sequence across them, and match a conventional scalar software-CPU reference?

This is a narrow computational experiment. It does not create physical CPUs in cache, remove host clock cycles, or bypass host scheduling. The host processor still executes every operation.

## Method

- One 64-bit host word represents the same bit position across 64 logical contexts.
- MatrixFlow bit-plane arithmetic and Boolean operations execute across each 64-context group.
- A scalar C reference executes the identical six-operation register program for every logical context.
- Four working-set sizes were tested: 64, 256, 1,024 and 4,096 contexts.
- Each profile checks a complete output checksum against the scalar reference.
- Ubuntu x86-64 and Ubuntu ARM64 GitHub runners were tested.

## Results

All eight profiles passed exact checksum comparison.

| Host | Contexts | MatrixFlow updates/s | Scalar updates/s | MatrixFlow / scalar |
|---|---:|---:|---:|---:|
| x86-64 | 64 | 341.6M | 1,061.3M | 0.322× |
| x86-64 | 256 | 318.4M | 1,065.1M | 0.299× |
| x86-64 | 1,024 | 328.9M | 930.6M | 0.353× |
| x86-64 | 4,096 | 297.4M | 905.0M | 0.329× |
| ARM64 | 64 | 318.3M | 1,477.8M | 0.215× |
| ARM64 | 256 | 317.0M | 1,471.5M | 0.215× |
| ARM64 | 1,024 | 316.5M | 1,443.3M | 0.219× |
| ARM64 | 4,096 | 301.0M | 1,324.6M | 0.227× |

Runner cache topology reported by `lscpu`:
- x86-64: 96 KiB L1d (2 instances), 64 KiB L1i (2 instances), 2.5 MiB L2 (2 instances), 48 MiB L3 (1 instance).
- ARM64: 256 KiB L1d (4 instances), 256 KiB L1i (4 instances), 4 MiB L2 (4 instances), 128 MiB L3 (1 instance).

The benchmark's MatrixFlow working set ranged from 4 KiB to 256 KiB. These are small cache-resident representations; the test does not yet establish performance when a complete emulator state, instruction stream, memory subsystem and device model are included.

## Interpretation

**Correctness: PASS.** MatrixFlow's bit-plane representation executed the test program for up to 4,096 logical contexts and produced exactly the same results as the scalar reference on both host architectures.

**Performance: NOT YET A WIN.** In this first implementation, MatrixFlow delivered approximately 0.30–0.35× scalar throughput on x86-64 and 0.21–0.23× on ARM64. The scalar implementation was about 2.8–4.7 times faster for this particular short integer program.

**Useful result:** representing thousands of logical contexts in a compact cache-resident structure is feasible and exact. The test also shows that context count is not the same as compute throughput. The current bit-serial carry loop and bit-plane bookkeeping cost more than the scalar compiler's native integer instructions.

## Next experiment

Do not scale this exact kernel into QEMU. First test a more favourable MatrixFlow architecture:
1. Keep values packed across a long sequence of guest operations; avoid reconstructing scalar values for each operation.
2. Compare Boolean-heavy and data-parallel guest blocks separately from carry-heavy arithmetic.
3. Use cache-size sweeps with measured working-set sizes and hardware counters where available.
4. Compare one host thread against multiple host threads, while respecting the runner's four-vCPU quota.
5. Only then evaluate a QEMU TCG integration for hot blocks where the whole block can stay in MatrixFlow representation.

## Claim boundary

This result supports a **cache-resident logical CPU-state / execution representation**, not a CPU operating inside cache SRAM. It does not show that frequency limits are bypassed or that a MatrixFlow virtual CPU is faster than a host CPU. The next research question is whether a persistent, fused MatrixFlow execution model can reduce total host work for selected workloads.
