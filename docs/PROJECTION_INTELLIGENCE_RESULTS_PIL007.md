# MatrixFlow Projection Intelligence — PIL-007 OpenMP Scaling Results

**Corrected successful Hypercluster run:** [GitHub Actions #53260016081](https://github.com/pirateal/MatrixFlow/actions/runs/53260016081)  
**Initial run:** [GitHub Actions #53259865174](https://github.com/pirateal/MatrixFlow/actions/runs/53259865174)

The corrected run passed all four CPU workers and the aggregator. It reports local-update speedup and end-to-end speedup separately.

## Workload

- Field sizes: 16,384 and 65,536 complex64 samples.
- Layouts: 2D and 4D at equal sample count.
- Tile sizes: 128, 512 and 2,048.
- OpenMP thread counts: 1, 2 and 4.
- Native implementation: C11/OpenMP local neighbour update compiled on each runner with -O3 -march=native.
- Phase-manifold projection: NumPy FFT after each local pass.
- Baseline: vectorised NumPy full-mask local feedback plus the same phase projection.

Four independent CPU workers ran (two x86-64, two ARM64). Cross-architecture output parity was below 3.3×10⁻⁷ relative error for every reported configuration.

## Local update stage (FFT excluded)

Selected examples illustrate that parallel local updates can help, but the response depends on tile size and runner load:

| Samples | Layout | Tile | Threads | Local pass median | Speedup vs one thread |
|---:|---|---:|---:|---:|---:|
| 16,384 | 2D | 512 | 1 | 0.288 ms | 1.00× |
| 16,384 | 2D | 512 | 2 | 0.217 ms | 1.49× |
| 16,384 | 2D | 512 | 4 | 0.126 ms | 2.52× |
| 65,536 | 2D | 512 | 1 | 0.986 ms | 1.00× |
| 65,536 | 2D | 512 | 2 | 0.768 ms | 1.45× |
| 65,536 | 4D | 128 | 1 | 1.471 ms | 1.00× |
| 65,536 | 4D | 128 | 2 | 1.144 ms | 1.46× |
| 65,536 | 4D | 128 | 4 | 0.604 ms | 2.71× |

Some other tile/thread combinations were slower with more threads. The hosted-runner timings show noticeable scheduling variability; these figures should be treated as observations, not stable performance guarantees.

## End-to-end local update plus FFT

The key result is that local-stage scaling does not translate directly into end-to-end scaling.

| Samples | Layout | Tile | Threads | End-to-end median | Speed vs NumPy reference |
|---:|---|---:|---:|---:|---:|
| 16,384 | 2D | 128 | 1 | 3.236 ms | 1.00× |
| 16,384 | 2D | 128 | 2 | 4.918 ms | 0.66× |
| 16,384 | 2D | 128 | 4 | 5.844 ms | 0.55× |
| 16,384 | 4D | 512 | 1 | 3.626 ms | 1.24× |
| 16,384 | 4D | 512 | 2 | 4.278 ms | 1.05× |
| 16,384 | 4D | 512 | 4 | 4.529 ms | 0.99× |
| 65,536 | 2D | 512 | 1 | 14.071 ms | 0.91× |
| 65,536 | 2D | 512 | 2 | 14.607 ms | 0.88× |
| 65,536 | 2D | 512 | 4 | 12.968 ms | 0.99× |
| 65,536 | 4D | 512 | 1 | 16.434 ms | 1.07× |
| 65,536 | 4D | 512 | 2 | 17.260 ms | 1.02× |
| 65,536 | 4D | 512 | 4 | 15.941 ms | 1.10× |

For 65,536 samples, 4D native-plus-FFT was around 1.02–1.10× the NumPy baseline. 2D remained around 0.88–0.99×. The smaller 16K 2D workload was hurt by adding threads, while the 16K 4D case was best with one thread.

## Interpretation

1. OpenMP can accelerate the local C update stage; selected settings reached 1.5–2.7× over one thread.
2. That local-stage gain is not consistently visible end-to-end.
3. The global FFT and thread-launch/synchronisation overhead remain important costs.
4. The OpenMP kernel still avoids full neighbour-mask arrays and per-element index/neighbour arrays.
5. The benchmark supports keeping the native local update as a memory-conscious option, but it does not justify enabling four threads everywhere.
6. At this point, the next meaningful algorithmic experiment is to replace the global phase projection with independent block-local phase projections and measure the accuracy/performance trade-off. This is a different operator, not a drop-in equivalent.

## Next gate: PIL-008 block-local phase projection

Compare the existing global Fourier phase projection with independent transforms on small 2D/4D blocks. Measure relation retrieval, unknown/contradiction rejection, numerical stability and throughput. The aim is to learn whether the information field can remain useful while becoming genuinely tile-local, rather than optimising the local update while retaining a global transform.

## Artifacts

- [PIL-007 corrected Hypercluster report](https://github.com/pirateal/MatrixFlow/actions/runs/53260016081)
- [PIL-007 workflow](../../.github/workflows/matrixflow-projection-parallel.yml)
