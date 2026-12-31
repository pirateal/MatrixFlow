# MatrixFlow Cache-Resident SHA256d Pool Test

## Purpose

This experiment tests whether MatrixFlow SHA256d throughput changes as the nonce input matrix grows through CPU cache working-set sizes. It acquires four independent Ubuntu x86-64 workers and four independent Ubuntu ARM64 workers, records guest-visible cache topology, pins each benchmark to one allowed CPU, and compares the same MatrixFlow kernel with OpenSSL on each worker.

## Method

- Input is a contiguous array of 32-bit Bitcoin nonces; its byte size is the controlled working set.
- Working sets: 1 MiB, 16 MiB, 64 MiB and 128 MiB.
- MatrixFlow processes 64 nonce candidates per bit-plane batch using ripple carry, carry-save compression and cached SHA midstate.
- OpenSSL processes the identical nonce sequence and consumes all 32 output bytes.
- Every MatrixFlow digest is checked byte-for-byte against OpenSSL before timing.
- Each engine is timed three times; the median is reported.
- Each worker is pinned to one allowed logical CPU. CPU model, cache topology, cache sharing and instruction flags are recorded.
- Linux perf counter access is probed; hosted-runner permission restrictions may prevent access.

## Interpretation boundary

The nonce array is the controlled working set, not the entire live CPU footprint. MatrixFlow intermediate bit-plane state is generated per batch and is largely register/stack-resident. This experiment measures how a cache-sized input stream affects end-to-end hash throughput; it does not reserve or lock L1/L2/L3 cache lines, nor does aggregate guest-visible cache prove exclusive physical-host cache ownership.

A throughput increase at smaller working sets would support cache-locality benefits. Flat results would indicate that SHA arithmetic dominates this workload. A drop at larger sets would suggest memory/cache pressure. Results must be compared within each worker, not across different CPU models as if they were identical.

## Hardware acquisition

The workflow requests four ubuntu-24.04 x86-64 and four ubuntu-24.04-arm runners concurrently. GitHub assigns the actual machines; MatrixFlow records their real CPU/cache inventory rather than assuming identical hardware. This runner acquisition cohort does not claim that the existing SQLite active/standby manager dispatched the benchmark tasks.

## Correctness

The Bitcoin genesis block vector is checked. For every working-set size, every MatrixFlow result is compared with OpenSSL for the same nonce before timing. Any mismatch fails the job.
