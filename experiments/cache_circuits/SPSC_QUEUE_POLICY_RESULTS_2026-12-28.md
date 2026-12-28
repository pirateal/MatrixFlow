# MatrixFlow SPSC Queue Policy Comparison — 2026-12-28

## Validation

- GitHub Actions: https://github.com/pirateal/MatrixFlow/actions/runs/52255939140
- Commit under test: 74ebfe1d23654733a5476409128d16ee77a7d0ae
- Result: **success**
- Compiler: `cc -O3 -std=c11 -Wall -Wextra -Werror -pthread`
- SIMD kernel correctness: PASS
- All six policy/backend runs satisfied `processed + dropped = offered`.
- Blocking policy additionally passed the lossless assertion: 1,000 processed, zero dropped.
- Queue capacity: four slots; working set: 4,608,000 bytes (~4.39 MiB).

## Results

All runs offered 1,000 synthetic 640×360 frames with a 2,000 µs consumer delay.

| Policy | Backend | Processed | Dropped | End-to-end processed FPS | p50 queue-to-output latency | p99 |
|---|---|---:|---:|---:|---:|---:|
| drop_newest | Scalar | 4 | 996 | 234.72 | 6.810 ms | 7.574 ms |
| drop_newest | AVX-512 | 4 | 996 | 238.97 | 6.729 ms | 7.628 ms |
| block | Scalar | 1,000 | 0 | 420.22 | 8.071 ms | 8.293 ms |
| block | AVX-512 | 1,000 | 0 | 422.08 | 8.012 ms | 8.227 ms |
| drop_oldest | Scalar | 4 | 996 | 2.76 | 6.587 ms | 7.694 ms |
| drop_oldest | AVX-512 | 4 | 996 | 2.76 | 6.390 ms | 7.498 ms |

## Interpretation and caveats

- **Blocking is lossless in this test:** all 1,000 frames were processed, with zero drops. It naturally limits producer throughput to the consumer's sustainable rate.
- **Drop-newest preserves already queued frames:** new arrivals are discarded while the four-slot queue is full.
- **Drop-oldest prioritises freshness:** when full, the oldest waiting frame is evicted and the newest frame is admitted. In this deliberately severe producer/consumer imbalance, most frames are superseded before the consumer can process them.
- The unusually low drop-oldest end-to-end processed-FPS figure reflects only four frames completed over the whole producer run; it is not the consumer's isolated kernel rate.
- AVX-512 and scalar outputs match in the lossless blocking case. SIMD gives only a small whole-pipeline throughput difference here because generation, synchronization, and scheduling are included.
- This implementation uses a mutex and condition variables to make all queue policies safe, including drop-oldest. It is a correctness-first queue-policy prototype, not a lock-free SPSC implementation.
- Workload remains synthetic packed-nibble addition, not real codec processing or physical cache logic. CPU/wall ratio is aggregate process CPU seconds divided by elapsed wall seconds.

## Engineering conclusion

The queue policy determines the service contract:
- use **block** when every frame matters;
- use **drop_oldest** for live streams where the newest state is more valuable than stale queued frames;
- use **drop_newest** when preserving queued work is preferable.

Next, test with a paced producer at a realistic target frame rate and separate queue wait, kernel execution, and producer generation time. That will make latency and throughput comparisons more representative of a media pipeline.
