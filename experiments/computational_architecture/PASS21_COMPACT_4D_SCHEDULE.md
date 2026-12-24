# Pass 21 — Compact 16-bit 4D connection schedule

## Question

Can the Pass 20 speed benefit be retained with less schedule memory?

## Design

Pass 20 stores eight 32-bit neighbour indices and eight 8-bit coefficients per tile (40 bytes/tile after alignment). Pass 21 stores eight 16-bit neighbour indices and eight 8-bit coefficients (24 bytes/tile). The kernel otherwise performs the same weighted GF(16) bit-plane update and S-box as Pass 20.

The 16-bit index limit is explicit: at most 65,536 tiles. Larger grids fail clearly rather than silently truncating indices. The default 12^4 tile grid contains 20,736 tiles.

## Measurement

The same-process comparison checks exact final-state equality, warms through repeated median timings, and reports schedule construction time separately. It reports both schedule bytes and state bytes. The estimated reuse break-even is schedule_build_ms / (row_major_ms - compact_scheduled_ms), when the scheduled kernel is faster. This is a simple timing estimate, not an energy model.

## Results

GitHub Actions run [51554601116](https://github.com/pirateal/MatrixFlow/actions/runs/51554601116) passed the exactness tests and full benchmark.

- Grid: 12×12×12×12 tiles = 20,736 tiles = 1,327,104 logical nodes.
- Eight iterations; nine timed repeats; exact final-state match.
- Latest full CI run 51555656472: row-major median 9.104253 ms; compact scheduled median 7.963262 ms (1.143× faster in this run).
- Schedule construction: 0.344418 ms.
- Schedule-build break-even: 0.301859 executions by the benchmark's measured per-run saving.
- Schedule storage: 497,664 bytes (24 bytes/tile), versus 829,440 bytes for Pass 20.
- State storage: 663,552 bytes.
- Estimated build-cost break-even: 0.307 scheduled executions, meaning the measured per-run saving exceeds schedule construction cost in this benchmark.

The first benchmark emitted a zero aggregate checksum because identical output checksums from the two paths were XORed together. Exact output comparison was independent of that checksum. The aggregation has now been changed to addition so the diagnostic checksum cannot cancel merely because both implementations agree; CI will rerun this corrected version. Timings above are from the initial successful run and should not be conflated with the corrected rerun.
