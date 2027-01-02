# MatrixFlow FP4 SHA-256d bit-sliced prototype

This is the first CPU-only prototype of a Bitcoin-header SHA-256d datapath represented using MatrixFlow FP4 LUT2 logic.

**FP4 in this experiment means a four-bit truth-table descriptor for a two-input Boolean function. It does not mean IEEE FP4 floating point.** The 16 LUT2 descriptors cover all possible two-input Boolean functions.

## What is implemented

- 64-way portable bit-sliced execution using one 64-bit bit plane per Boolean signal.
- Optional 256-way AVX2 and 512-way AVX-512 bit planes using GCC vector types.
- FP4 LUT2-derived XOR, AND, OR, Choice and Majority operations.
- 32-bit modular adders made from FP4 logic, including carry-save reduction for four- and five-operand sums.
- SHA-256 message schedule and all 64 compression rounds.
- Bitcoin 80-byte header midstate preparation once per job, followed by the two nonce-dependent SHA-256 compression blocks per candidate.
- A scalar reference implementation for independent lane-by-lane comparison.

This is a specialised, fixed SHA-256d circuit implementation. It is not yet a generic FP4 netlist generated from an arbitrary circuit graph, and it does not yet include a Bitcoin target comparator, Stratum client, nonce scheduler or HyperCloud networking.

## Build and correctness test

Portable 64-lane build:

~~~bash
gcc -O3 -std=c11 -Wall -Wextra -Werror fp4_sha256d.c -o fp4_sha256d
./fp4_sha256d --self-test
~~~

Optional x86 vector builds, only on CPUs that support the selected ISA:

~~~bash
# 256 independent candidates per bit-sliced operation
gcc -O3 -mavx2 -DMF_USE_AVX2 -std=c11 -Wall -Wextra -Werror fp4_sha256d.c -o fp4_sha256d_avx2
./fp4_sha256d_avx2 --self-test

# 512 independent candidates per bit-sliced operation
gcc -O3 -mavx512f -DMF_USE_AVX512 -std=c11 -Wall -Wextra -Werror fp4_sha256d.c -o fp4_sha256d_avx512
./fp4_sha256d_avx512 --self-test
~~~

The self-test checks all 16 LUT2 descriptors, SHA-256("abc"), a deterministic arbitrary 80-byte header across every configured lane, all lanes against an independent scalar SHA-256d reference, and the known Bitcoin genesis-block header digest.

## Local throughput benchmark

On a machine you own or are explicitly authorised to use, run a fixed number of 64/256/512-candidate batches:

~~~bash
./fp4_sha256d --bench-batches 5000
~~~

This reports the FP4 bit-sliced SHA-256d candidate rate and a scalar C reference rate for the same nonce sequence. It checks matching aggregate output checksums. It measures SHA-256d candidate hashing, not accepted shares or completed Bitcoin blocks; the target comparison is not included.

Do not run the sustained benchmark on GitHub-hosted Actions runners. The Actions workflow in this directory performs correctness validation only, not mining or throughput benchmarking.

## Initial local measurements

Test environment: virtualised Intel Xeon Platinum 8370C, 3 guest-visible CPUs, KVM. Single-thread tests, GCC -O3. These are one-container observations, not eight-server measurements or stable hardware guarantees.

| Backend | Candidates processed per bit-sliced operation | FP4 SHA-256d rate | Scalar C reference rate |
|---|---:|---:|---:|
| Portable 64-bit planes | 64 | 1.04 MH/s | 1.81 MH/s |
| AVX2 bit planes | 256 | 1.34 MH/s | 1.70 MH/s |
| AVX-512 bit planes | 512 | 1.57 MH/s | 1.61 MH/s |

The results prove functional correctness and show that wider bit planes improve the FP4 implementation on this host. They do **not** show a speedup over the scalar reference yet. The AVX-512 implementation approaches the scalar reference on this test machine, but remains slightly slower. A SHA-NI/Bitcoin-miner baseline has not yet been benchmarked.

## Working-set sizes

The program reports the explicitly sized context and output buffers for each backend:

| Backend | 32-bit word plane | SHA context | Output buffer |
|---|---:|---:|---:|
| Portable 64-lane | 256 B | 8 KiB | 2 KiB |
| AVX2 256-lane | 1 KiB | 32 KiB | 8 KiB |
| AVX-512 512-lane | 2 KiB | 64 KiB | 16 KiB |

These figures exclude compiler-generated temporary stack frames, code, job metadata and the scalar reference. They are not claims of cache residency. The active structures are modest enough to investigate L1/L2-local execution, but actual residency and cache-miss behaviour must be measured on each worker.

## Architecture and limitations

- The code evaluates FP4-described Boolean operations using host integer/vector instructions. CPU cache stores the data and compiled instructions; cache is not an independently executing FPGA fabric.
- The 512-lane backend is x86 AVX-512-specific. The portable 64-lane implementation is the current cross-architecture baseline; ARM SVE/NEON-specific wider bit planes remain future work.
- The current bit-sliced adder uses a ripple carry-propagate final stage after carry-save compression. A Kogge-Stone carry-lookahead experiment was correct but slower in this software implementation on the test host, so it is not the default.
- No claim is made about physical FPGA timing, autonomous circuit execution, or profitability as a Bitcoin miner.
- The next optimisations are fused/unrolled round blocks, message-schedule specialisation, output/target comparison fusion, thread scaling, and architecture-specific x86/ARM code generation.
