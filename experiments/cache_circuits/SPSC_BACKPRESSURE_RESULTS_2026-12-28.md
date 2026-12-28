# MatrixFlow SPSC Backpressure Stress Results — 2026-12-28

## Scope

Extended the 640×360 single-producer/single-consumer media-buffer prototype with two consumer profiles:
- no artificial consumer delay;
- 2,000 µs consumer delay to force bounded-ring backpressure.

Both scalar and runtime-selected AVX-512 implementations were exercised. The ring has four slots and a nominal 4,608,000-byte (4.39 MiB) working set. Each offered frame contains four input planes and one output plane.

This remains a synthetic packed-nibble feature transform, not a video codec or a physical cache-resident circuit.

## GitHub Actions validation

- Run: https://github.com/pirateal/MatrixFlow/actions/runs/52255687295
- Commit: 20163790e8c264556d2f3f2a34013a6690a47e9e
- Result: **success**
- Compile: passed with `-O3 -std=c11 -Wall -Wextra -Werror -pthread`
- SIMD correctness: passed
- Accounting invariant: `processed_frames + dropped_frames == offered_frames` passed for all four runs.
- Scalar and AVX-512 checksums matched in the no-delay profile.

## Measurements

| Backend | Consumer delay | Offered | Processed | Dropped | FPS | p50 latency | p99 latency | Max queue depth | CPU/wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scalar | 0 µs | 1,000 | 1,000 | 0 | 541.67 | 0.052 ms | 0.085 ms | 2 | 1.9997 |
| AVX-512 | 0 µs | 1,000 | 1,000 | 0 | 540.81 | 0.048 ms | 0.063 ms | 2 | 1.9996 |
| Scalar | 2,000 µs | 1,000 | 12 | 988 | 380.89 | 2.518 ms | 5.306 ms | 4 | 0.9747 |
| AVX-512 | 2,000 µs | 1,000 | 13 | 987 | 382.21 | 1.825 ms | 4.893 ms | 4 | 0.9914 |

## Interpretation

1. **No silent losses in this run.** With no artificial delay, both backends processed all 1,000 frames and dropped none.
2. **Backpressure was exercised.** With a 2 ms consumer delay, the four-slot ring filled and the producer explicitly counted the remaining frames as dropped. The accounting totals still equal exactly 1,000.
3. **The bounded queue behaved as intended.** Maximum observed depth was two in the no-delay profile and four under overload.
4. **AVX-512 did not materially improve whole-pipeline throughput here.** The producer's input generation, synchronization, and shared runner scheduling are included in the end-to-end measurement. The small FPS difference is not evidence of a meaningful SIMD advantage.
5. **CPU/wall ratio is process CPU time divided by wall time.** A value near 2 indicates roughly two CPU-seconds per wall-second across the producer and consumer threads; it is not a percentage and can approach the number of active CPU cores.
6. **Overload profile is deliberately lossy.** The test validates explicit drop accounting, not lossless delivery under overload. To guarantee every frame is delivered, the producer must block/backpressure rather than drop, or the queue/consumer capacity must be increased.

## Next engineering step

Add a selectable producer policy:
- `drop_newest`: current behavior, bounded latency and explicit drops;
- `block`: producer waits for ring capacity, preserving all frames while reducing offered throughput;
- optionally `drop_oldest`: useful for live media where freshness matters more than completeness.

Then compare end-to-end throughput, queue wait time, latency percentiles, and CPU use under the same controlled load.
