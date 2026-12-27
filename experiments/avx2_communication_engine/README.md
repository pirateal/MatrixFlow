# MatrixFlow Communication Processing Unit (MFCU)

A small, bounded CPU prototype for the communication side of a distributed MatrixFlow system.

## First-stage scope

- Lossless signed INT4 nibble packing/unpacking with exact round-trip validation.
- Scalar reference implementations for bytewise XOR and four-shard XOR parity.
- AVX2 implementations of XOR and parity, with scalar tails for arbitrary lengths.
- Framed TCP loopback transport with sequence, length and payload checksum validation.
- Paired message-write experiment: one frame per send versus groups of 16 frames per send.
- Independent-process TCP benchmark: a forked receiver validates framed single writes, grouped writes, and a plain bulk buffer.
- Portable build remains available when AVX2 is not compiled.

## Build and run

```bash
g++ -O3 -std=c++17 -Wall -Wextra -pedantic mfcu_comm.cpp -o mfcu_portable
./mfcu_portable

g++ -O3 -std=c++17 -mavx2 -Wall -Wextra -pedantic mfcu_comm.cpp -o mfcu_avx2
./mfcu_avx2

g++ -O3 -std=c++17 -pthread -Wall -Wextra -pedantic loopback_message_bench.cpp -o mfcu_loopback
./mfcu_loopback
```

Only run the AVX2 binary on a CPU that reports AVX2 support. The CI workflow checks the runner feature flag before compiling/running it.

## Recorded CI results

Workflow run [#52048886240](https://github.com/pirateal/MatrixFlow/actions/runs/52048886240) passed both portable and AVX2 jobs.

- INT4 round-trip: exact for 8,388,608 values; packed payload 4,194,304 bytes.
- AVX2 XOR: 20,704 MB/s versus 19,008 MB/s scalar on the sampled runner (about 1.09x).
- AVX2 four-shard parity: 9,482 MB/s versus 9,527 MB/s scalar (no measured benefit in this run).
- TCP loopback, 256 x 32 KiB frames (8 MiB payload):
  - One frame per send: 707.0 MB/s, integrity PASS.
  - Groups of 16 frames per send: 772.9 MB/s, integrity PASS.
  - Grouping was about 1.09x faster in this single bounded run.

### Independent-process transport test

Workflow run [#52049128156](https://github.com/pirateal/MatrixFlow/actions/runs/52049128156) passed both CI jobs. The portable job ran a separate sender and receiver process over TCP loopback; the receiver checked every frame or the bulk payload checksum.

- Framed, one frame at a time: 625.3 MB/s, integrity PASS.
- Framed, groups of 16: 607.3 MB/s, integrity PASS.
- Plain bulk buffer: 348.8 MB/s, integrity PASS.

In this single run, grouping did not improve the two-process result; plain bulk was slower under this checksum/receive implementation. This is a useful warning against assuming batching or a simpler wire format is automatically faster. The threaded loopback and forked-process results differ, which is expected to be sensitive to host scheduling, buffering, and measurement overhead.

These are one-run measurements on hosted CI machines, not stable hardware-independent performance guarantees. Both tests use the local TCP stack, not a physical network or separate compute nodes. They do not yet measure CPU cycles, queueing, multi-host behavior, or network-interface effects.

## What this does not claim

INT4 packing halves representation size relative to one byte per value, but is not itself a compression algorithm. XOR/parity speedups do not increase physical network link speed. Reversible lattice transforms do not reduce transmitted bytes unless a separately measured representation or protocol change demonstrates that.

## Next engineering gate

The two-process gate now passes with exact integrity, but the performance comparison is inconclusive. Improve the benchmark methodology before adding more machinery: warm up, run a small fixed number of repetitions, report median and spread, count send calls and bytes, and separate checksum cost from transport cost. Then move to two independent runners to measure real inter-node communication. Keep tests short and deterministic; no endurance loops.
