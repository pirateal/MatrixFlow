# MatrixFlow FP4 SHA-256d research prototype

This directory contains two CPU-only implementations of Bitcoin-header double-SHA-256 (SHA-256d), both driven by MatrixFlow's FP4 LUT2 Boolean representation. They are experimental computational fabrics, not physical FPGA hardware.

**FP4 here means a four-bit truth-table descriptor for a two-input Boolean function. It does not mean IEEE FP4 floating point.** The 16 LUT2 descriptors cover all possible two-input Boolean functions.

## Implementations

### 1. Pure bit-sliced FP4 fabric — `fp4_sha256d.c`

- A bit position in a 64/256/512-bit plane represents one independent nonce candidate.
- XOR, AND, OR, Choice, Majority and the carry logic are constructed from LUT2 functions.
- 32-bit addition is built from FP4 Boolean gates with carry-save reduction for multi-operand sums.
- This is the closer match to a replicated gate-level FP4 logic network.
- It validates the full 64-round SHA-256 compression pipeline and Bitcoin's two nonce-dependent compression blocks.

### 2. Word-batched FP4 logic backend — `fp4_sha256d_wordvec.c`

- A SIMD lane represents one independent 32-bit SHA-256 word from a different nonce candidate.
- FP4 LUT2 descriptors implement the Boolean functions; the compiler lowers them to native vector Boolean operations.
- The 32-bit modular arithmetic is lowered to packed 32-bit vector additions rather than a software ripple-carry network.
- SHA rounds are fully unrolled for the 512-bit AVX-512 configuration, exposing round constants and schedule positions to the compiler.
- On the tested Intel host, GCC lowered the logic to AVX-512 instructions including `vpternlogd` for ternary Boolean logic, `vprold` for rotations and `vpaddd` for 32-bit modular additions.

This hybrid backend retains the FP4 Boolean-circuit description but uses the processor's native vector arithmetic for carry-propagating addition. It is not the same as executing a physical LUT fabric.

## Correctness

Both implementations have independent scalar references and finite tests. They check:

- All 16 LUT2 truth-table descriptors (bit-sliced implementation).
- SHA-256("abc") against the published known digest (bit-sliced implementation).
- A deterministic arbitrary 80-byte Bitcoin header across every configured vector lane.
- Each candidate's complete SHA-256d digest against the independent scalar reference.
- The known Bitcoin genesis-block header digest.

The word-batched backend prepares the Bitcoin header midstate once per job, then executes the second header block and the outer SHA-256 for every nonce. The nonce is serialized in Bitcoin's little-endian header format.

## Build and test

### Bit-sliced backend

~~~bash
gcc -O3 -std=c11 -Wall -Wextra -Werror fp4_sha256d.c -o fp4_sha256d
./fp4_sha256d --self-test
~~~

Optional bit-sliced wider-vector builds, only on CPUs supporting the selected ISA:

~~~bash
gcc -O3 -mavx2 -DMF_USE_AVX2 -std=c11 -Wall -Wextra -Werror fp4_sha256d.c -o fp4_sha256d_avx2
./fp4_sha256d_avx2 --self-test

gcc -O3 -mavx512f -DMF_USE_AVX512 -std=c11 -Wall -Wextra -Werror fp4_sha256d.c -o fp4_sha256d_avx512
./fp4_sha256d_avx512 --self-test
~~~

### Word-batched backend

Portable 128-bit vector (four nonce candidates per vector):

~~~bash
gcc -O3 -DMF_VECTOR_BYTES=16 -std=c11 -Wall -Wextra -Werror fp4_sha256d_wordvec.c -o wordvec128
./wordvec128 --self-test
~~~

AVX2 (eight candidates per vector):

~~~bash
gcc -O3 -mavx2 -DMF_VECTOR_BYTES=32 -std=c11 -Wall -Wextra -Werror fp4_sha256d_wordvec.c -o wordvec256
./wordvec256 --self-test
~~~

AVX-512 (sixteen candidates per vector):

~~~bash
gcc -O3 -mavx512f -DMF_VECTOR_BYTES=64 -std=c11 -Wall -Wextra -Werror fp4_sha256d_wordvec.c -o wordvec512
./wordvec512 --self-test
~~~

Run a finite local benchmark on a machine you own or are authorised to use:

~~~bash
./wordvec512 --bench-batches 31250
~~~

This processes 500,000 SHA-256d candidates with the 16-lane backend. The benchmark validates a matching aggregate digest checksum against the scalar reference. It is a hash-rate benchmark, not a pool miner: target comparison, Stratum communication and share submission are not yet implemented.

Do not run sustained mining or hash-rate workloads on GitHub-hosted Actions runners. The Actions workflow performs correctness validation only.

## Local benchmark results

Test environment: virtualised Intel Xeon Platinum 8370C, 3 guest-visible CPUs, KVM. Single-thread, CPU pinned to one guest CPU, GCC -O3. Each result below is the median of three trials, each processing 500,000 candidates. These are local observations, not eight-server results or guaranteed throughput on other runner allocations.

| Backend | Candidates per vector/operation | Median SHA-256d rate |
|---|---:|---:|
| Pure bit-sliced, 64-bit planes | 64 | 0.69 MH/s |
| Pure bit-sliced, AVX-512 planes | 512 | 1.58 MH/s |
| Word-batched, 128-bit vector | 4 | 3.50 MH/s |
| Word-batched, AVX2 | 8 | 5.46 MH/s |
| Word-batched, AVX-512 | 16 | **9.95 MH/s** |
| OpenSSL SHA-NI transform baseline | scalar worker | 6.16 MH/s |

The OpenSSL comparison used `SHA256_Transform` with a precomputed Bitcoin header midstate. The installed OpenSSL library's disassembly includes the SHA-NI `sha256rnds2` instruction. The AVX-512 word-batched backend measured about 1.61 times that baseline on this test host. This comparison is workload- and machine-specific, not a general claim that MatrixFlow beats SHA-NI everywhere.

The AVX-512 word-batched and OpenSSL SHA-NI paths produced the same FNV digest checksum (`45db4a63858b1e3e`) for the same 500,000 nonce candidates. The backend also passed lane-by-lane digest comparison against its scalar reference and the Bitcoin genesis-block test.

The result is encouraging: the specialised word-batched FP4 compiler path is substantially faster than the first pure bit-sliced prototype on this host. It also shows that simply maximising the bit-plane lane count is not the best strategy. A 16-candidate AVX-512 word-vector implementation outperformed a 512-candidate bit-sliced implementation because its Boolean logic maps efficiently to ternary vector instructions and its additions map to packed 32-bit arithmetic.

## Working-set and cache implications

For the AVX-512 word-batched backend:

- Eight SHA state vectors: 8 × 64 = 512 bytes.
- Sixteen rolling message-schedule vectors: 16 × 64 = 1,024 bytes.
- Combined state plus schedule: **1,536 bytes**.
- Output extraction buffer: 512 bytes.
- 16-candidate digest output buffer: 512 bytes.
- Compiler-reported stack frame for the batch wrapper: approximately 2.5 KiB on the tested GCC build.

The compiled executable's text segment was approximately 32 KiB on the tested build. The hot compression function itself is fully unrolled; the complete program also contains tests, scalar references and benchmark code.

These are measured object/stack sizes for this implementation, not guaranteed cache residency. Nevertheless, the active vector state is small enough to investigate L1-resident execution. The circuit code and intermediate state should be shared across batches rather than duplicating a megabyte-scale program for every candidate group.

## Architecture and limitations

- The CPU executes the vector instructions. Cache stores code and data; cache is not an independently executing FPGA fabric.
- The word-batched 512-bit backend processes 16 independent 32-bit candidates per vector. It is **not** 512 independent SHA-256 hashes per instruction.
- The pure bit-sliced backend remains available as the more literal FP4 gate-network experiment.
- The current word-batched backend is validated on this local x86 host. The 128-bit configuration is intended as the cross-architecture path; the GitHub Actions workflow tests x86-64 and ARM64 separately.
- No Bitcoin target comparator, Stratum client, pool integration, persistent mining-job manager or eight-server coordinator is included yet.
- No physical FPGA/ASIC timing, autonomous cache execution, profitable mining or eight-server aggregate rate is claimed.
- The next work is to add target comparison without serialising every digest, test the ARM64 backend, measure four-thread scaling per host, and then evaluate HyperCloud distribution with unique nonce ranges.
