# MatrixFlow cache-aware CPU experiments

This experiment suite uses the GitHub-hosted Linux runner as a bounded CPU laboratory.

## Questions being tested

1. Does cache blocking improve integer matrix multiplication while preserving exact results?
2. Which tile sizes work best for the runner's observed cache hierarchy?
3. What is the cost of reading FP4 values from packed nibbles versus an unpacked signed-byte reference?
4. Does the packed FP4 path reduce the matrix storage footprint by approximately 2x?

## Workloads

- INT8 matrix multiplication at 64, 128, and 256 square dimensions.
- Reference i-j-k loop compared with blocked i-k-j traversal using 8, 16, and 32 element tiles.
- Signed FP4 matrix-vector multiply, with two 4-bit values per byte, compared against an unpacked int8 reference.
- Three timing samples for matrix multiplication; five passes for matrix-vector multiply.
- Every optimized result is checked exactly against its reference.

## Interpretation

This is an initial microbenchmark, not a claim that FP4 nibble decoding is faster than native byte arithmetic. The packed path tests storage density and decode overhead. The blocked path tests data reuse. Timings are short and subject to virtualized-runner noise, so compare patterns across repeated runs rather than treating one result as a universal CPU specification.

The runner's CPU/cache topology is recorded on every run because GitHub-hosted runner hardware can vary. The workload is deliberately single-process and bounded to avoid exhausting shared CI resources.

## Next experiments

- Sweep tiles around measured L1/L2 boundaries.
- Add 1/2/4-thread scaling only after single-thread results are stable.
- Add a MatrixFlow lattice traversal with identical mathematical work and explicit bytes-read/bytes-written accounting.


## First GitHub CPU result

Run [#51788950191](https://github.com/pirateal/MatrixFlow/actions/runs/51788950191) completed successfully on a four-vCPU Intel Xeon Platinum 8573C guest. The reported cache topology was 96 KiB L1 data, 64 KiB L1 instruction, 4 MiB L2, and 260 MiB shared L3 (guest-visible).

All nine INT8 matrix multiplication cases matched exactly. In this first run, the blocked i-k-j traversal measured approximately:

| Matrix | Tile 8 | Tile 16 | Tile 32 |
|---|---:|---:|---:|
| 64×64 | 2.22× | 4.81× | 8.91× |
| 128×128 | 2.33× | 5.10× | 9.43× |
| 256×256 | 2.30× | 4.88× | 8.99× |

These are single-run microbenchmark results, not universal speedup claims. The improvement combines better locality and a more favorable loop order; it is not attributable to cache capacity alone. The 32×32 tile was best among the tested sizes.

All three FP4 matrix-vector correctness checks also passed. However, the initial timing indicates a substantial cost for scalar nibble extraction compared with the compiler-vectorized INT8 path. The smallest reference timings round to 0.000 ms, so the printed FP4 speedup ratios are not reliable precision measurements. Treat this as evidence that packing saves storage, not evidence that the current scalar decoder accelerates compute.

## Engineering decision

The next FP4 test should decode a small packed tile into an L1-sized scratch buffer once, then reuse that decoded tile for multiple operations. Compare:
- direct scalar nibble reads;
- decode-once into a contiguous signed-byte tile;
- a lookup-table-assisted decode path.

Measure total bytes read/written, decode cost, and repeated-use count. The aim is to find the reuse threshold where the packed representation's lower memory traffic repays its decode overhead.
